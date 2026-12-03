"""API-tester med falske nrk/transcribe/matcher-moduler (ingen nettverk, ingen Whisper).

`stream` er ekte: strømmen er en liten syntetisk HLS-strøm (fixture `hls`) som den falske
`fetch_manifest` peker på med en `file://`-URL. Dermed testes HLS-rutene ende til ende."""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.main import cleanup, create_app
from hls_util import N_SEGMENTS, SR, TS_CLOCK, audio_pts, decode_audio, mag_at, peak_freq, video_ts

PID = "MUHH69000118"


# --------------------------------------------------------------- falske moduler
class NrkError(RuntimeError):
    pass


def make_fakes(hls_url: str):
    calls = {"manifest": 0, "download": 0, "transcribe": 0, "trim": 0, "download_args": []}

    def resolve_program_id(url: str) -> str:
        m = re.search(r"([A-Z]{4}\d{8})", url)
        if not m:
            raise NrkError("Fant ikke noe program-ID i lenken.")
        return m.group(1)

    def fetch_manifest(pid: str) -> dict:
        calls["manifest"] += 1
        if pid.startswith("DRMX"):
            raise NrkError("Programmet er DRM-beskyttet og kan ikke behandles.")
        return {"id": pid, "title": f"Program {pid}", "duration_s": 14.0, "hls_url": hls_url}

    def download_audio16k(url, out_wav: Path, duration_s=None, progress_cb=None) -> None:
        calls["download"] += 1
        calls["download_args"].append((url, duration_s))
        if progress_cb:
            progress_cb(0.5)
            progress_cb(1.0)
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)

    def transcribe(wav: Path, progress_cb=None) -> dict:
        calls["transcribe"] += 1
        assert Path(wav).exists()
        if progress_cb:
            progress_cb(0.3)
            progress_cb(1.0)
        words = [("Faen", 1.0), ("det", 1.5), ("var", 2.0), ("helvetes", 3.0), ("bra", 3.5),
                 ("dritt", 5.0), ("faen", 7.0)]
        return {"duration": 14.0, "segments": [{
            "start": 0.0, "end": 8.0, "text": " ".join(w for w, _ in words),
            "words": [{"w": w, "start": s, "end": s + 0.4, "p": 0.9} for w, s in words]}]}

    def find_hits(transcript: dict, wordlist: list[dict]) -> list[dict]:
        hits = []
        for si, seg in enumerate(transcript["segments"]):
            for w in seg["words"]:
                norm = w["w"].lower()
                for rule in wordlist:
                    r = rule["word"].lower()
                    if rule["match"] == "allow":
                        continue
                    ok = norm == r if rule["match"] == "exact" else norm.startswith(r)
                    if ok:
                        hits.append({"word": w["w"], "norm": norm, "rule": rule["word"],
                                     "start": w["start"], "end": w["end"], "p": w["p"],
                                     "segment": si, "context": seg["text"]})
                        break
        return hits

    def trim_recording(src: Path, out_wav: Path) -> float:
        calls["trim"] += 1
        data = Path(src).read_bytes()
        if data == b"bad":
            raise RuntimeError("ugyldig lyd")
        Path(out_wav).write_bytes(b"RIFF" + data)
        return 1.25

    modules = {
        "nrk": SimpleNamespace(NrkError=NrkError, resolve_program_id=resolve_program_id,
                               fetch_manifest=fetch_manifest, download_audio16k=download_audio16k),
        "transcribe": SimpleNamespace(transcribe=transcribe),
        "matcher": SimpleNamespace(DEFAULT_WORDLIST=[{"word": "faen", "match": "stem"},
                                                     {"word": "helvete", "match": "stem"},
                                                     {"word": "helvetes", "match": "stem"}],
                                   find_hits=find_hits),
        "audio": SimpleNamespace(trim_recording=trim_recording),
    }
    return modules, calls


@pytest.fixture
def env(tmp_path, hls):
    modules, calls = make_fakes(hls.url)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, calls=calls, app=app, data=tmp_path, modules=modules,
                              hls=hls)


def wait(env):
    assert env.app.state.runner.wait_idle(15)


def add_program(env, pid=PID):
    r = env.client.post("/api/programs", json={"url": f"https://tv.nrk.no/program/{pid}"})
    assert r.status_code == 200, r.text
    wait(env)
    return env.client.get(f"/api/programs/{pid}").json()


def pdir(env, pid=PID) -> Path:
    return env.data / "programs" / pid


def plan_hits(env, pid=PID) -> list[dict]:
    return json.loads((pdir(env, pid) / "censor.json").read_text())["hits"]


# --------------------------------------------------------------------- pipeline
def test_full_pipeline_and_cache(env):
    p = add_program(env)
    assert p["status"] == "ready", p
    assert p["progress"] == 1.0
    assert p["title"] == f"Program {PID}"
    assert p["hits_total"] == 3 and p["hits_enabled"] == 3
    assert p["dirty"] is False
    assert re.fullmatch(rf"/hls/{PID}/master\.m3u8\?v=\d+", p["video_url"]), p["video_url"]
    assert env.calls["transcribe"] == 1
    # Lyden hentes fra strømmen (HLS-adressen fra manifestet), kun én gang
    assert env.calls["download_args"] == [(env.hls.url, 14.0)]
    # Ordene som traff: Faen (1.0), helvetes (3.0), faen (7.0); «dritt» er ikke i lista.
    hits = env.client.get(f"/api/programs/{PID}/hits").json()
    assert [(h["word"], h["start"], h["rule"]) for h in hits] == [
        ("Faen", 1.0, "faen"), ("helvetes", 3.0, "helvete"), ("faen", 7.0, "faen")]
    assert all(h["replacement"] == "beep" and h["enabled"] for h in hits)
    assert {"id", "program_id", "context", "recording_id", "end"} <= set(hits[0])
    # Ingen video og ingen lyd blir liggende; kun sensurplanen
    d = pdir(env)
    assert sorted(f.name for f in d.iterdir()) == ["censor.json"]
    assert plan_hits(env) == [
        {"start": 1.0, "end": 1.4, "word": "Faen", "replacement": "beep", "recording_path": None},
        {"start": 3.0, "end": 3.4, "word": "helvetes", "replacement": "beep", "recording_path": None},
        {"start": 7.0, "end": 7.4, "word": "faen", "replacement": "beep", "recording_path": None},
    ]
    # Cache: samme lenke gir samme program uten nytt arbeid
    r = env.client.post("/api/programs", json={"url": f"https://tv.nrk.no/se?v={PID}"})
    assert r.json()["status"] == "ready"
    wait(env)
    assert env.calls["transcribe"] == 1 and env.calls["download"] == 1
    assert [x["id"] for x in env.client.get("/api/programs").json()] == [PID]


def test_drm_error_is_reported_in_norwegian(env):
    p = add_program(env, "DRMX12345678")
    assert p["status"] == "error"
    assert "DRM" in p["error"]
    assert p["video_url"] is None
    assert env.calls["download"] == 0


def test_invalid_url(env):
    r = env.client.post("/api/programs", json={"url": "https://example.com/"})
    assert r.status_code == 400
    assert r.json()["detail"] == "Fant ikke noe program-ID i lenken."


def test_unknown_program_404(env):
    r = env.client.get("/api/programs/NOPE00000000")
    assert r.status_code == 404 and "detail" in r.json()


def test_toggle_hit_and_rebuild_preserves_choices(env):
    add_program(env)
    hits = env.client.get(f"/api/programs/{PID}/hits").json()
    first = hits[0]
    r = env.client.patch(f"/api/hits/{first['id']}", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False
    p = env.client.get(f"/api/programs/{PID}").json()
    assert p["dirty"] is True and p["hits_enabled"] == 2
    assert len(plan_hits(env)) == 3                      # planen endres først ved ombygging

    plan_file = pdir(env) / "censor.json"
    old = plan_file.open("rb")                           # «avspilling» av gammel versjon pågår
    old_bytes = old.read()
    old.seek(0)
    old_v = p["video_url"]
    time.sleep(0.02)

    r = env.client.post(f"/api/programs/{PID}/rebuild")
    assert r.status_code == 200
    wait(env)
    p = env.client.get(f"/api/programs/{PID}").json()
    assert p["status"] == "ready" and p["dirty"] is False
    assert env.calls["transcribe"] == 1                  # ingen ny transkribering
    assert env.calls["download"] == 1                    # og ingen ny nedlasting
    assert p["video_url"] != old_v                       # ny versjon av planen
    hits2 = env.client.get(f"/api/programs/{PID}/hits").json()
    assert [(h["id"], h["enabled"]) for h in hits2] == [(h["id"], h["id"] != first["id"]) for h in hits]
    # Sensurplanen fikk kun påslåtte treff
    assert [h["start"] for h in plan_hits(env)] == [3.0, 7.0]
    # Gammel filhandle kan fortsatt leses (atomisk bytte), ny fil har nytt innhold
    assert old.read() == old_bytes
    old.close()
    assert plan_file.read_bytes() != old_bytes
    assert not list(pdir(env).glob("*.part*"))

    assert env.client.patch("/api/hits/99999", json={"enabled": True}).status_code == 404


def test_wordlist_crud_marks_dirty_and_rebuild_uses_it(env):
    words = env.client.get("/api/wordlist").json()
    assert {w["word"] for w in words} == {"faen", "helvete", "helvetes"}
    assert all(w["replacement"] == "beep" and w["enabled"] for w in words)
    add_program(env)

    r = env.client.post("/api/wordlist", json={"word": "dritt", "match": "exact", "replacement": "silence"})
    assert r.status_code == 200, r.text
    dritt = r.json()
    assert dritt["match"] == "exact" and dritt["recording_id"] is None
    assert env.client.post("/api/wordlist", json={"word": "Dritt"}).status_code == 409
    assert env.client.post("/api/wordlist", json={"word": "x", "match": "nope"}).status_code == 422
    assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is True

    env.client.post(f"/api/programs/{PID}/rebuild")
    wait(env)
    hits = env.client.get(f"/api/programs/{PID}/hits").json()
    assert [(h["word"], h["replacement"]) for h in hits] == [
        ("Faen", "beep"), ("helvetes", "beep"), ("dritt", "silence"), ("faen", "beep")]
    assert [(h["word"], h["replacement"]) for h in plan_hits(env)] == [
        ("Faen", "beep"), ("helvetes", "beep"), ("dritt", "silence"), ("faen", "beep")]

    # Delvis PATCH og deaktivering
    faen = next(w for w in env.client.get("/api/wordlist").json() if w["word"] == "faen")
    r = env.client.patch(f"/api/wordlist/{faen['id']}", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False and r.json()["match"] == "stem"
    env.client.post(f"/api/programs/{PID}/rebuild")
    wait(env)
    assert [h["word"] for h in env.client.get(f"/api/programs/{PID}/hits").json()] == ["helvetes", "dritt"]
    assert [h["word"] for h in plan_hits(env)] == ["helvetes", "dritt"]

    assert env.client.delete(f"/api/wordlist/{dritt['id']}").status_code == 200
    assert env.client.delete(f"/api/wordlist/{dritt['id']}").status_code == 404
    assert env.client.patch("/api/wordlist/99999", json={"enabled": True}).status_code == 404
    assert env.calls["transcribe"] == 1 and env.calls["download"] == 1


def test_recordings_and_recording_replacement(env):
    r = env.client.post("/api/recordings", data={"name": "Pip-meg"},
                        files={"file": ("opptak.webm", b"lyd", "audio/webm")})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec == {"id": rec["id"], "name": "Pip-meg", "duration_s": 1.25,
                   "category": None, "url": f"/media/recordings/{rec['id']}.wav"}
    wav = env.client.get(rec["url"])
    assert wav.status_code == 200 and wav.content == b"RIFFlyd"
    assert not list((env.data / "recordings").glob("*.upload*"))

    bad = env.client.post("/api/recordings", data={"name": "x"},
                          files={"file": ("a.webm", b"bad", "audio/webm")})
    assert bad.status_code == 400
    assert len(env.client.get("/api/recordings").json()) == 1

    words = env.client.get("/api/wordlist").json()
    faen = next(w for w in words if w["word"] == "faen")
    assert env.client.patch(f"/api/wordlist/{faen['id']}", json={"replacement": "recording"}).status_code == 400
    r = env.client.patch(f"/api/wordlist/{faen['id']}",
                         json={"replacement": "recording", "recording_id": rec["id"]})
    assert r.status_code == 200 and r.json()["recording_id"] == rec["id"]

    add_program(env)
    hits = env.client.get(f"/api/programs/{PID}/hits").json()
    assert hits[0]["replacement"] == "recording" and hits[0]["recording_id"] == rec["id"]
    # Sensurplanen (censor.json) peker på opptaket for «faen»-treffene, pip for «helvetes»
    plan = plan_hits(env)
    assert [h["replacement"] for h in plan] == ["recording", "beep", "recording"]
    assert Path(plan[0]["recording_path"]).name == f"{rec['id']}.wav"
    assert Path(plan[0]["recording_path"]).exists()
    assert plan[1]["recording_path"] is None

    # Sletting av opptaket gjør at ordet faller tilbake til pip
    assert env.client.delete(f"/api/recordings/{rec['id']}").status_code == 200
    faen = next(w for w in env.client.get("/api/wordlist").json() if w["word"] == "faen")
    assert faen["replacement"] == "beep" and faen["recording_id"] is None
    assert env.client.get(rec["url"]).status_code == 404
    assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is True
    env.client.post(f"/api/programs/{PID}/rebuild")
    wait(env)
    assert [h["replacement"] for h in plan_hits(env)] == ["beep"] * 3
    assert all(h["recording_path"] is None for h in plan_hits(env))


def test_delete_program(env):
    add_program(env)
    assert env.client.delete(f"/api/programs/{PID}").status_code == 200
    assert not pdir(env).exists()
    assert env.client.get("/api/programs").json() == []
    assert env.client.delete(f"/api/programs/{PID}").status_code == 404
    # Strømmen er borte sammen med programmet
    assert env.client.get(f"/hls/{PID}/master.m3u8").status_code in (404, 409)
    assert env.client.get(f"/hls/{PID}/v0.m3u8").status_code == 404


@pytest.mark.parametrize("have_audio", [True, False], ids=["lyd-finnes", "lyd-mangler"])
def test_resume_after_restart(tmp_path, hls, have_audio):
    """Et program som sto midt i transkriberingen ved omstart legges i kø igjen. Ferdig
    nedlastet lyd gjenbrukes; mangler den, hentes den på nytt fra strømmen."""
    db = Database(tmp_path / "bannefilter.db")
    db.add_program(PID, f"https://tv.nrk.no/program/{PID}")
    db.update_program(PID, status="transcribing", progress=0.4, title="Gammel tittel")
    db.close()
    d = tmp_path / "programs" / PID
    d.mkdir(parents=True)
    if have_audio:
        with wave.open(str(d / "audio16k.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 160)
    (d / "audio16k.part.wav").write_bytes(b"halv")       # rester fra avbrutt nedlasting
    (d / "source.mp4").write_bytes(b"gammel video")      # legacy fra «last ned video»-versjonen

    modules, calls = make_fakes(hls.url)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        assert app.state.runner.wait_idle(15)
        p = client.get(f"/api/programs/{PID}").json()
        assert p["status"] == "ready", p
        assert calls["download"] == (0 if have_audio else 1)
        assert calls["transcribe"] == 1
        assert sorted(f.name for f in d.iterdir()) == ["censor.json"]
        assert client.get(p["video_url"]).status_code == 200

    # Ny omstart: ingenting å gjøre, ordlisten seedes ikke på nytt
    modules, calls = make_fakes(hls.url)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        client.delete(f"/api/wordlist/{client.get('/api/wordlist').json()[0]['id']}")
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        assert app.state.runner.wait_idle(15)
        assert len(client.get("/api/wordlist").json()) == 2
        assert calls["transcribe"] == 0 and calls["download"] == 0


def test_retry_after_error_reuses_work(env):
    real = env.modules["matcher"].find_hits

    def broken(*a, **k):
        raise RuntimeError("matcheren krasjet")

    env.modules["matcher"].find_hits = broken
    p = add_program(env)
    assert p["status"] == "error" and "matcheren krasjet" in p["error"]
    assert p["video_url"] is None
    assert (pdir(env) / "audio16k.wav").exists()          # lyden beholdes så forsøk nummer to slipper å laste
    env.modules["matcher"].find_hits = real
    p = add_program(env)  # ny innliming = nytt forsøk
    assert p["status"] == "ready"
    assert not (pdir(env) / "audio16k.wav").exists()      # og ryddes bort når bygget er ferdig
    assert env.calls["transcribe"] == 1 and env.calls["download"] == 1


def test_retry_after_download_error_downloads_again(env):
    real = env.modules["nrk"].download_audio16k

    def broken(*a, **k):
        raise NrkError("Kunne ikke lese strømmen fra NRK: nede")

    env.modules["nrk"].download_audio16k = broken
    p = add_program(env)
    assert p["status"] == "error" and p["error"] == "Kunne ikke lese strømmen fra NRK: nede"
    assert not list(pdir(env).glob("*.part*"))
    env.modules["nrk"].download_audio16k = real
    assert add_program(env)["status"] == "ready"
    assert env.calls["download"] == 1 and env.calls["transcribe"] == 1


def test_index_served(env):
    r = env.client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


# --------------------------------------------------------------------- HLS
def hls_path(path: str) -> str:
    return f"/hls/{PID}/{path}"


def get_ok(env, path):
    r = env.client.get(path)
    assert r.status_code == 200, (path, r.status_code, r.text[:200])
    return r


def seg_uris(playlist: str) -> list[str]:
    return [l for l in playlist.splitlines() if l and not l.startswith("#")]


def fetch_segment(env, n: int, i: int) -> bytes:
    """Henter bit i fra variant n via URI-ene i spillelistene, slik en spiller gjør."""
    master_url = f"http://testserver/hls/{PID}/master.m3u8"
    media_url = urljoin(master_url, f"v{n}.m3u8")
    uri = seg_uris(get_ok(env, media_url).text)[i]
    return get_ok(env, urljoin(media_url, uri)).content


def test_video_url_serves_master(env):
    p = add_program(env)
    r = get_ok(env, p["video_url"])
    assert r.headers["content-type"].startswith("application/vnd.apple.mpegurl")
    assert r.headers["cache-control"] == "no-cache"
    assert r.text.startswith("#EXTM3U")


def test_hls_master_lists_variants_with_relative_uris(env):
    add_program(env)
    r = get_ok(env, hls_path("master.m3u8"))
    lines = r.text.splitlines()
    assert lines[0] == "#EXTM3U"
    inf = [l for l in lines if l.startswith("#EXT-X-STREAM-INF")]
    assert len(inf) == 2
    # høyeste kvalitet først; indeksene følger kilden (v1 = hi, v0 = lo)
    assert "BANDWIDTH=900000" in inf[0] and "RESOLUTION=320x180" in inf[0]
    assert "BANDWIDTH=300000" in inf[1] and "RESOLUTION=160x90" in inf[1]
    assert all('CODECS="' in l for l in inf)
    assert seg_uris(r.text) == ["v1.m3u8", "v0.m3u8"]
    assert "SUBTITLES" not in r.text and "EXT-X-MEDIA" not in r.text    # teksting (banneord) skal ikke videre
    assert "file:" not in r.text and "http" not in r.text               # ingen lekkasje av NRK-adresser


@pytest.mark.parametrize("n", [0, 1])
def test_hls_media_playlist_matches_source(env, n):
    add_program(env)
    r = get_ok(env, hls_path(f"v{n}.m3u8"))
    assert r.headers["content-type"].startswith("application/vnd.apple.mpegurl")
    lines = r.text.splitlines()
    assert lines[0] == "#EXTM3U" and lines[-1] == "#EXT-X-ENDLIST"
    assert len(seg_uris(r.text)) == len(env.hls.segs[n]) == N_SEGMENTS
    assert seg_uris(r.text) == [f"v{n}/{i}.ts" for i in range(N_SEGMENTS)]
    assert sum(l.startswith("#EXTINF:") for l in lines) == N_SEGMENTS
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in lines and "#EXT-X-MEDIA-SEQUENCE:0" in lines
    assert any(l.startswith("#EXT-X-TARGETDURATION:") for l in lines)
    total = sum(float(l.split(":")[1].rstrip(",")) for l in lines if l.startswith("#EXTINF:"))
    assert total == pytest.approx(14.0, abs=0.05)


def test_hls_unknown_variant_and_segment(env):
    add_program(env)
    assert env.client.get(hls_path("v9.m3u8")).status_code == 404
    assert env.client.get(hls_path("v1/99.ts")).status_code in (404, 502)
    assert env.client.get(hls_path("v7/0.ts")).status_code in (404, 502)


def test_untouched_segments_are_byte_identical_to_source(env):
    add_program(env)
    # treff ved 1,0 / 3,0 / 7,0 s ligger i bit 0, 1 og 3 (à 2 s)
    for n in (0, 1):
        for i in (2, 4, 5, 6):
            r = env.client.get(hls_path(f"v{n}/{i}.ts"))
            assert r.status_code == 200
            assert r.headers["content-type"] == "video/mp2t"
            assert r.content == env.hls.segs[n][i], (n, i)


@pytest.mark.parametrize("i, hit", [(0, 1.0), (1, 3.0), (3, 7.0)])
def test_censored_segment_same_timestamps_different_audio(env, i, hit):
    add_program(env)
    orig = env.hls.segs[1][i]
    new = fetch_segment(env, 1, i)
    assert new != orig
    assert audio_pts(new) == audio_pts(orig)             # samme lydpakke-PTS som kilden
    assert video_ts(new) == video_ts(orig)               # urørt video
    t0 = audio_pts(orig)[0] / TS_CLOCK - env.hls.base
    a, b = int(round((hit + 0.05 - t0) * SR)), int(round((hit + 0.35 - t0) * SR))
    x, y = decode_audio(new)[a:b, 0], decode_audio(orig)[a:b, 0]
    assert abs(peak_freq(x) - 1000) < 40                 # pip ved ~1 kHz der treffet er
    assert peak_freq(y) < 700
    assert mag_at(x, 1000) > 0.02 > 10 * mag_at(y, 1000)


def test_censored_segment_is_cached_between_requests(env, monkeypatch):
    from app import stream
    add_program(env)
    n = {"calls": 0}
    real = stream.censor_segment

    def counting(*a, **k):
        n["calls"] += 1
        return real(*a, **k)

    monkeypatch.setattr(stream, "censor_segment", counting)
    env.client.app.state.streamer.prefetch_s = 0          # forhåndslaging testes for seg
    first = fetch_segment(env, 1, 1)
    again = fetch_segment(env, 1, 1)
    assert first == again and n["calls"] == 1
    fetch_segment(env, 1, 2)                              # urørt bit: ingen sensurering
    assert n["calls"] == 1


def test_upcoming_censored_segments_are_prefetched(env, monkeypatch):
    """Etter en forespørsel lages kommende sensurerte biter i bakgrunnen, så de er
    klare (fra cache) når spilleren ber om dem."""
    from app import stream
    add_program(env)
    made = []
    real = stream.censor_segment

    def counting(segs, idx, *a, **k):
        made.append(idx)
        return real(segs, idx, *a, **k)

    monkeypatch.setattr(stream, "censor_segment", counting)
    fetch_segment(env, 1, 0)
    deadline = time.time() + 20
    while len(made) < 3 and time.time() < deadline:
        time.sleep(0.05)
    assert len(made) == 3                     # bit 0 + bit 1 og 3 i forkant
    before = len(made)
    for i in (1, 3):
        assert fetch_segment(env, 1, i) != env.hls.segs[1][i]
    assert len(made) == before                # hentet fra cache, ikke laget på nytt


def test_rebuild_updates_stream_plan(env):
    """Å slå av et treff og bygge på nytt gir en urørt bit 0 uten ny prosessering av resten."""
    add_program(env)
    assert fetch_segment(env, 1, 0) != env.hls.segs[1][0]
    first = env.client.get(f"/api/programs/{PID}/hits").json()[0]
    assert first["start"] == 1.0
    env.client.patch(f"/api/hits/{first['id']}", json={"enabled": False})
    time.sleep(0.02)
    env.client.post(f"/api/programs/{PID}/rebuild")
    wait(env)
    assert fetch_segment(env, 1, 0) == env.hls.segs[1][0]
    assert fetch_segment(env, 1, 1) != env.hls.segs[1][1]


def test_hls_returns_409_until_program_is_ready(env):
    release = threading.Event()
    real = env.modules["transcribe"].transcribe

    def slow(wav, progress_cb=None):
        assert release.wait(15)
        return real(wav, progress_cb)

    env.modules["transcribe"].transcribe = slow
    r = env.client.post("/api/programs", json={"url": f"https://tv.nrk.no/program/{PID}"})
    assert r.status_code == 200
    try:
        deadline = time.monotonic() + 10
        while env.client.get(f"/api/programs/{PID}").json()["status"] != "transcribing":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        p = env.client.get(f"/api/programs/{PID}").json()
        assert p["video_url"] is None
        for path in ("master.m3u8", "v1/0.ts"):
            r = env.client.get(hls_path(path))
            assert r.status_code == 409, path
            assert "ikke ferdig" in r.json()["detail"]
    finally:
        release.set()
    wait(env)
    assert env.client.get(hls_path("master.m3u8")).status_code == 200


def test_hls_for_errored_program_is_409(env):
    add_program(env, "DRMX12345678")
    assert env.client.get("/hls/DRMX12345678/master.m3u8").status_code == 409


def test_master_request_touches_viewed(env):
    p = add_program(env)
    viewed = pdir(env) / "viewed"
    assert not viewed.exists()
    get_ok(env, p["video_url"])
    assert viewed.exists()
    old = time.time() - 3 * 86400
    os.utime(viewed, (old, old))
    get_ok(env, hls_path("master.m3u8"))
    assert time.time() - viewed.stat().st_mtime < 30


def test_hls_recovers_from_stale_stream_url(env):
    add_program(env)
    env.app.state.streamer.forget(PID)
    env.app.state.db.update_program(PID, hls_url=(env.data / "finnes-ikke.m3u8").as_uri())
    manifests = env.calls["manifest"]
    get_ok(env, hls_path("master.m3u8"))
    assert env.calls["manifest"] == manifests + 1         # ny adresse hentet fra NRK
    assert env.app.state.db.get_program(PID)["hls_url"] == env.hls.url


def test_hls_502_when_stream_is_unavailable(env):
    add_program(env)
    bad = (env.data / "finnes-ikke.m3u8").as_uri()
    env.modules["nrk"].fetch_manifest = lambda pid: {"id": pid, "title": "t", "duration_s": 14.0,
                                                     "hls_url": bad}
    env.app.state.streamer.forget(PID)
    env.app.state.db.update_program(PID, hls_url=bad)
    for path in ("master.m3u8", "v1.m3u8", "v1/0.ts"):
        r = env.client.get(hls_path(path))
        assert r.status_code == 502, path


# --------------------------------------------------------------------- preview
def read_wav(content: bytes):
    with wave.open(io.BytesIO(content)) as w:
        raw = w.readframes(w.getnframes())
        pcm = np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768
        return pcm, w.getframerate()


def test_preview(env):
    add_program(env)
    hit = env.client.get(f"/api/programs/{PID}/hits").json()[1]     # helvetes, 3,0–3,4 s
    base = f"/api/programs/{PID}/hits/{hit['id']}/preview"
    r = env.client.get(f"{base}?censored=1")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["cache-control"] == "no-store"
    cens, sr = read_wav(r.content)
    r0 = env.client.get(f"{base}?censored=0")
    assert r0.status_code == 200 and r0.headers["content-type"] == "audio/wav"
    orig, sr0 = read_wav(r0.content)
    assert sr == sr0 == SR and cens.shape == orig.shape
    assert len(cens) / sr == pytest.approx(4.4, abs=0.05)           # treffet ± 2 s (starter ved 1,0)
    # treffet ligger ved 2,0–2,4 s i utdraget: pip bare i den sensurerte
    a, b = int(2.05 * sr), int(2.35 * sr)
    assert abs(peak_freq(cens[a:b, 0]) - 1000) < 40
    assert peak_freq(orig[a:b, 0]) < 700
    # utenfor treffet er de like
    c, d = int(0.2 * sr), int(1.5 * sr)
    assert np.max(np.abs(cens[c:d] - orig[c:d])) < 1e-3
    assert env.client.get(f"/api/programs/{PID}/hits/99999/preview").status_code == 404


def test_preview_of_hit_in_first_segment(env):
    add_program(env)
    hit = env.client.get(f"/api/programs/{PID}/hits").json()[0]     # 1,0–1,4 s: utdraget starter ved 0
    r = env.client.get(f"/api/programs/{PID}/hits/{hit['id']}/preview?censored=1")
    assert r.status_code == 200
    cens, sr = read_wav(r.content)
    assert len(cens) / sr == pytest.approx(3.4, abs=0.05)
    assert abs(peak_freq(cens[int(1.05 * sr):int(1.35 * sr), 0]) - 1000) < 40


def test_preview_502_when_stream_unavailable(env):
    add_program(env)
    hit = env.client.get(f"/api/programs/{PID}/hits").json()[0]
    bad = (env.data / "finnes-ikke.m3u8").as_uri()
    env.modules["nrk"].fetch_manifest = lambda pid: {"id": pid, "title": "t", "duration_s": 14.0,
                                                     "hls_url": bad}
    env.app.state.streamer.forget(PID)
    env.app.state.db.update_program(PID, hls_url=bad)
    r = env.client.get(f"/api/programs/{PID}/hits/{hit['id']}/preview")
    assert r.status_code == 502


# --------------------------------------------------------------------- opprydding
DAY = 86400


def make_old_program(env, pid, age_days, files=(), file_age_days=None, status="ready"):
    """Legger inn et program i db + datamappe med gitt alder (created_at og filenes mtime)."""
    db = env.app.state.db
    db.add_program(pid, f"https://tv.nrk.no/program/{pid}")
    db.update_program(pid, status=status, title=pid)
    past = time.time() - age_days * DAY
    db._exec("UPDATE programs SET created_at=? WHERE id=?", (past, pid))
    d = env.data / "programs" / pid
    d.mkdir(parents=True, exist_ok=True)
    fa = age_days if file_age_days is None else file_age_days
    for name in files:
        f = d / name
        f.write_bytes(b"x")
        t = time.time() - fa * DAY if fa is not None else time.time()
        os.utime(f, (t, t))
    return d


LEGACY = ["source.mp4", "video.mp4", "source.part.mp4", "video.part.mp4", "censored.part.m4a",
          "audio16k.part.wav", "audio16k.wav"]


def run_cleanup(env):
    cleanup(env.app.state.db, env.app.state.runner, env.data, env.app.state.streamer)


def test_cleanup_deletes_old_programs_and_legacy_files(env, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_KEEP_DAYS", "7")
    d_old = make_old_program(env, "OLDX00000001", 30, ["censor.json", "viewed", *LEGACY])
    d_viewed = make_old_program(env, "OLDX00000002", 30, LEGACY + ["censor.json"], file_age_days=30)
    os.utime(d_viewed / "censor.json", (time.time() - 30 * DAY,) * 2)
    (d_viewed / "viewed").write_bytes(b"")                  # sett nylig
    d_plan = make_old_program(env, "OLDX00000003", 30, LEGACY)
    (d_plan / "censor.json").write_text('{"hits": []}')     # bygget nylig
    d_new = make_old_program(env, "NEWX00000004", 0, LEGACY + ["censor.json"])
    d_active = make_old_program(env, "ACTX00000005", 30, LEGACY, status="transcribing")
    env.app.state.runner._pending["ACTX00000005"] = "process"   # jobb i kø/pågår
    try:
        run_cleanup(env)
    finally:
        env.app.state.runner._pending.pop("ACTX00000005", None)

    ids = {p["id"] for p in env.client.get("/api/programs").json()}
    assert ids == {"OLDX00000002", "OLDX00000003", "NEWX00000004", "ACTX00000005"}
    assert not d_old.exists()                                # gammelt program: borte helt
    for d in (d_viewed, d_plan, d_new):                      # i bruk: beholdt, men uten legacy-filer
        assert d.exists()
        assert sorted(f.name for f in d.iterdir() if f.name in LEGACY) == []
    assert (d_viewed / "viewed").exists() and (d_viewed / "censor.json").exists()
    assert (d_new / "censor.json").exists()
    assert {f.name for f in d_active.iterdir()} == set(LEGACY)   # aktive programmer røres ikke


def test_cleanup_keep_days_zero_never_deletes_programs(env, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_KEEP_DAYS", "0")
    d = make_old_program(env, "OLDX00000001", 400, ["censor.json", *LEGACY])
    run_cleanup(env)
    assert env.client.get("/api/programs/OLDX00000001").status_code == 200
    assert [f.name for f in d.iterdir()] == ["censor.json"]  # legacy-filer fjernes uansett


def test_cleanup_respects_threshold(env, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_KEEP_DAYS", "2")
    make_old_program(env, "AGEX00000001", 1.5, ["censor.json"])
    make_old_program(env, "AGEX00000002", 2.5, ["censor.json"])
    run_cleanup(env)
    assert [p["id"] for p in env.client.get("/api/programs").json()] == ["AGEX00000001"]


def test_cleanup_forgets_stream_state_of_deleted_programs(env, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_KEEP_DAYS", "7")
    add_program(env)
    get_ok(env, hls_path("master.m3u8"))
    assert env.app.state.streamer.plan(PID) is not None
    past = time.time() - 30 * DAY
    env.app.state.db._exec("UPDATE programs SET created_at=? WHERE id=?", (past, PID))
    for f in pdir(env).iterdir():
        os.utime(f, (past, past))
    run_cleanup(env)
    assert env.client.get(f"/api/programs/{PID}").status_code == 404
    assert env.app.state.streamer.plan(PID) is None
    assert not pdir(env).exists()


def test_cleanup_runs_at_startup(tmp_path, hls, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_KEEP_DAYS", "7")
    db = Database(tmp_path / "bannefilter.db")
    db.add_program("OLDX00000001", "https://tv.nrk.no/program/OLDX00000001")
    db.update_program("OLDX00000001", status="ready")
    db._exec("UPDATE programs SET created_at=? WHERE id=?", (time.time() - 30 * DAY, "OLDX00000001"))
    db.add_program("NEWX00000002", "https://tv.nrk.no/program/NEWX00000002")
    db.update_program("NEWX00000002", status="ready")
    db.close()
    for pid in ("OLDX00000001", "NEWX00000002"):
        d = tmp_path / "programs" / pid
        d.mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"gammel video")
    modules, _ = make_fakes(hls.url)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        assert [p["id"] for p in client.get("/api/programs").json()] == ["NEWX00000002"]
    assert not (tmp_path / "programs" / "OLDX00000001").exists()
    assert not (tmp_path / "programs" / "NEWX00000002" / "video.mp4").exists()
