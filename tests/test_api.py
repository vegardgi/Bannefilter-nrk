"""API-tester med falske nrk/transcribe/matcher/audio-moduler (ingen nettverk, ingen Whisper)."""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.main import create_app

VIDEO_SIZE = 50_000


# --------------------------------------------------------------- falske moduler
class NrkError(RuntimeError):
    pass


def make_fakes():
    calls = {"manifest": 0, "download": 0, "extract": 0, "transcribe": 0, "build": [], "mux": 0,
             "preview": [], "trim": 0}

    def resolve_program_id(url: str) -> str:
        m = re.search(r"([A-Z]{4}\d{8})", url)
        if not m:
            raise NrkError("Fant ikke noe program-ID i lenken.")
        return m.group(1)

    def fetch_manifest(pid: str) -> dict:
        calls["manifest"] += 1
        if pid.startswith("DRMX"):
            raise NrkError("Programmet er DRM-beskyttet og kan ikke behandles.")
        return {"id": pid, "title": f"Program {pid}", "duration_s": 60.0, "hls_url": f"https://x/{pid}.m3u8"}

    def download_media(hls_url, out_mp4: Path, progress_cb=None) -> None:
        calls["download"] += 1
        if progress_cb:
            progress_cb(0.5)
            progress_cb(1.0)
        Path(out_mp4).write_bytes(b"SOURCE" * 100)

    def extract_wav16k(src, out_wav: Path) -> None:
        calls["extract"] += 1
        Path(out_wav).write_bytes(b"RIFFfake")

    def transcribe(wav: Path, progress_cb=None) -> dict:
        calls["transcribe"] += 1
        assert Path(wav).exists()
        if progress_cb:
            progress_cb(0.3)
            progress_cb(1.0)
        words = [("Faen", 1.0), ("det", 1.5), ("var", 2.0), ("helvetes", 3.0), ("bra", 3.5),
                 ("dritt", 5.0), ("faen", 7.0)]
        return {"duration": 60.0, "segments": [{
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

    def build_censored_audio(src, out_audio: Path, hits, **kw) -> None:
        calls["build"].append(list(hits))
        Path(out_audio).write_bytes(b"AAC")

    def mux(src, audio, out_mp4: Path) -> None:
        calls["mux"] += 1
        data = bytes((i * 7 + calls["mux"]) % 256 for i in range(VIDEO_SIZE))
        Path(out_mp4).write_bytes(data)

    def trim_recording(src: Path, out_wav: Path) -> float:
        calls["trim"] += 1
        data = Path(src).read_bytes()
        if data == b"bad":
            raise RuntimeError("ugyldig lyd")
        Path(out_wav).write_bytes(b"RIFF" + data)
        return 1.25

    def render_preview(src, hit, out_wav: Path, *, censored: bool, pad_s=2.0) -> None:
        calls["preview"].append((dict(hit), censored))
        Path(out_wav).write_bytes(b"RIFFpreview" + (b"1" if censored else b"0"))

    modules = {
        "nrk": SimpleNamespace(NrkError=NrkError, resolve_program_id=resolve_program_id,
                               fetch_manifest=fetch_manifest, download_media=download_media,
                               extract_wav16k=extract_wav16k),
        "transcribe": SimpleNamespace(transcribe=transcribe),
        "matcher": SimpleNamespace(DEFAULT_WORDLIST=[{"word": "faen", "match": "stem"},
                                                     {"word": "helvete", "match": "stem"},
                                                     {"word": "helvetes", "match": "stem"}],
                                   find_hits=find_hits),
        "audio": SimpleNamespace(build_censored_audio=build_censored_audio, mux=mux,
                                 trim_recording=trim_recording, render_preview=render_preview),
    }
    return modules, calls


@pytest.fixture
def env(tmp_path):
    modules, calls = make_fakes()
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, calls=calls, app=app, data=tmp_path, modules=modules)


def wait(env):
    assert env.app.state.runner.wait_idle(10)


def add_program(env, pid="MUHH69000118"):
    r = env.client.post("/api/programs", json={"url": f"https://tv.nrk.no/program/{pid}"})
    assert r.status_code == 200, r.text
    wait(env)
    return env.client.get(f"/api/programs/{pid}").json()


# --------------------------------------------------------------------- tester
def test_full_pipeline_and_cache(env):
    p = add_program(env)
    assert p["status"] == "ready", p
    assert p["progress"] == 1.0
    assert p["title"] == "Program MUHH69000118"
    assert p["hits_total"] == 3 and p["hits_enabled"] == 3
    assert p["dirty"] is False
    assert p["video_url"].startswith("/media/MUHH69000118/video.mp4")
    assert env.calls["transcribe"] == 1
    # Ordene som traff: Faen (1.0), helvetes (3.0), faen (7.0); «dritt» er ikke i lista.
    hits = env.client.get("/api/programs/MUHH69000118/hits").json()
    assert [(h["word"], h["start"], h["rule"]) for h in hits] == [
        ("Faen", 1.0, "faen"), ("helvetes", 3.0, "helvete"), ("faen", 7.0, "faen")]
    assert all(h["replacement"] == "beep" and h["enabled"] for h in hits)
    assert {"id", "program_id", "context", "recording_id", "end"} <= set(hits[0])
    # kilde og video finnes; 16 kHz-filen beholdes til finjustering
    pdir = env.data / "programs" / "MUHH69000118"
    assert (pdir / "source.mp4").exists() and (pdir / "video.mp4").exists()
    assert (pdir / "audio16k.wav").exists()
    assert not list(pdir.glob("*.part*"))
    # Cache: samme lenke gir samme program uten nytt arbeid
    r = env.client.post("/api/programs", json={"url": "https://tv.nrk.no/se?v=MUHH69000118"})
    assert r.json()["status"] == "ready"
    wait(env)
    assert env.calls["transcribe"] == 1 and env.calls["download"] == 1
    assert [x["id"] for x in env.client.get("/api/programs").json()] == ["MUHH69000118"]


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


def test_range_requests(env):
    add_program(env)
    url = "/media/MUHH69000118/video.mp4"
    full = env.client.get(url)
    assert full.status_code == 200
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-type"] == "video/mp4"
    body = full.content
    assert len(body) == VIDEO_SIZE

    r = env.client.get(url, headers={"Range": "bytes=0-1"})  # Safari sin første probe
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes 0-1/{VIDEO_SIZE}"
    assert r.headers["content-length"] == "2"
    assert r.content == body[:2]

    r = env.client.get(url, headers={"Range": "bytes=1000-"})
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes 1000-{VIDEO_SIZE - 1}/{VIDEO_SIZE}"
    assert r.content == body[1000:]

    r = env.client.get(url, headers={"Range": "bytes=-500"})
    assert r.status_code == 206
    assert r.content == body[-500:]

    r = env.client.get(url, headers={"Range": f"bytes={VIDEO_SIZE + 10}-"})
    assert r.status_code == 416

    h = env.client.head(url)
    assert h.status_code == 200
    assert h.headers["content-length"] == str(VIDEO_SIZE)
    assert h.headers["accept-ranges"] == "bytes"

    assert env.client.get("/media/NOPE00000000/video.mp4").status_code == 404


def test_toggle_hit_and_rebuild_preserves_choices(env):
    add_program(env)
    pid = "MUHH69000118"
    hits = env.client.get(f"/api/programs/{pid}/hits").json()
    first = hits[0]
    r = env.client.patch(f"/api/hits/{first['id']}", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False
    p = env.client.get(f"/api/programs/{pid}").json()
    assert p["dirty"] is True and p["hits_enabled"] == 2

    video = env.data / "programs" / pid / "video.mp4"
    old = video.open("rb")  # «avspilling» av gammel versjon pågår
    old_bytes = old.read(10)
    old.seek(0)

    r = env.client.post(f"/api/programs/{pid}/rebuild")
    assert r.status_code == 200
    wait(env)
    p = env.client.get(f"/api/programs/{pid}").json()
    assert p["status"] == "ready" and p["dirty"] is False
    assert env.calls["transcribe"] == 1  # ingen ny transkribering
    assert env.calls["download"] == 1
    hits2 = env.client.get(f"/api/programs/{pid}/hits").json()
    assert [(h["id"], h["enabled"]) for h in hits2] == [(h["id"], h["id"] != first["id"]) for h in hits]
    # Lydbyggeren fikk kun påslåtte treff
    assert [h["start"] for h in env.calls["build"][-1]] == [3.0, 7.0]
    # Gammel filhandle kan fortsatt leses (atomisk bytte), ny fil har nytt innhold
    assert old.read(10) == old_bytes
    old.close()
    assert video.read_bytes()[:10] != old_bytes

    assert env.client.patch("/api/hits/99999", json={"enabled": True}).status_code == 404


def test_wordlist_crud_marks_dirty_and_rebuild_uses_it(env):
    words = env.client.get("/api/wordlist").json()
    assert {w["word"] for w in words} == {"faen", "helvete", "helvetes"}
    assert all(w["replacement"] == "beep" and w["enabled"] for w in words)
    add_program(env)
    pid = "MUHH69000118"

    r = env.client.post("/api/wordlist", json={"word": "dritt", "match": "exact", "replacement": "silence"})
    assert r.status_code == 200, r.text
    dritt = r.json()
    assert dritt["match"] == "exact" and dritt["recording_id"] is None
    assert env.client.post("/api/wordlist", json={"word": "Dritt"}).status_code == 409
    assert env.client.post("/api/wordlist", json={"word": "x", "match": "nope"}).status_code == 422
    assert env.client.get(f"/api/programs/{pid}").json()["dirty"] is True

    env.client.post(f"/api/programs/{pid}/rebuild")
    wait(env)
    hits = env.client.get(f"/api/programs/{pid}/hits").json()
    assert [(h["word"], h["replacement"]) for h in hits] == [
        ("Faen", "beep"), ("helvetes", "beep"), ("dritt", "silence"), ("faen", "beep")]
    assert env.calls["build"][-1][2]["replacement"] == "silence"

    # Delvis PATCH og deaktivering
    faen = next(w for w in env.client.get("/api/wordlist").json() if w["word"] == "faen")
    r = env.client.patch(f"/api/wordlist/{faen['id']}", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False and r.json()["match"] == "stem"
    env.client.post(f"/api/programs/{pid}/rebuild")
    wait(env)
    assert [h["word"] for h in env.client.get(f"/api/programs/{pid}/hits").json()] == ["helvetes", "dritt"]

    assert env.client.delete(f"/api/wordlist/{dritt['id']}").status_code == 200
    assert env.client.delete(f"/api/wordlist/{dritt['id']}").status_code == 404
    assert env.client.patch("/api/wordlist/99999", json={"enabled": True}).status_code == 404
    assert env.calls["transcribe"] == 1


def test_recordings_and_recording_replacement(env):
    r = env.client.post("/api/recordings", data={"name": "Pip-meg"},
                        files={"file": ("opptak.webm", b"lyd", "audio/webm")})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec == {"id": rec["id"], "name": "Pip-meg", "duration_s": 1.25,
                   "url": f"/media/recordings/{rec['id']}.wav"}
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
    hits = env.client.get("/api/programs/MUHH69000118/hits").json()
    assert hits[0]["replacement"] == "recording" and hits[0]["recording_id"] == rec["id"]
    built = env.calls["build"][-1]
    assert built[0]["replacement"] == "recording"
    assert Path(built[0]["recording_path"]).name == f"{rec['id']}.wav"
    assert built[1]["replacement"] == "beep" and built[1]["recording_path"] is None

    # Sletting av opptaket gjør at ordet faller tilbake til pip
    assert env.client.delete(f"/api/recordings/{rec['id']}").status_code == 200
    faen = next(w for w in env.client.get("/api/wordlist").json() if w["word"] == "faen")
    assert faen["replacement"] == "beep" and faen["recording_id"] is None
    assert env.client.get(rec["url"]).status_code == 404
    assert env.client.get("/api/programs/MUHH69000118").json()["dirty"] is True


def test_preview(env):
    add_program(env)
    hit = env.client.get("/api/programs/MUHH69000118/hits").json()[0]
    r = env.client.get(f"/api/programs/MUHH69000118/hits/{hit['id']}/preview?censored=1")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content == b"RIFFpreview1"
    r = env.client.get(f"/api/programs/MUHH69000118/hits/{hit['id']}/preview?censored=0")
    assert r.content == b"RIFFpreview0"
    sent, censored = env.calls["preview"][0]
    assert censored is True and sent["replacement"] == "beep" and sent["start"] == 1.0
    assert env.client.get("/api/programs/MUHH69000118/hits/99999/preview").status_code == 404


def test_delete_program(env):
    add_program(env)
    assert env.client.delete("/api/programs/MUHH69000118").status_code == 200
    assert not (env.data / "programs" / "MUHH69000118").exists()
    assert env.client.get("/api/programs").json() == []
    assert env.client.delete("/api/programs/MUHH69000118").status_code == 404


def test_resume_after_restart(tmp_path):
    """Et program som sto midt i transkriberingen ved omstart legges i kø igjen,
    og nedlastingen hoppes over fordi kilden allerede finnes."""
    db = Database(tmp_path / "bannefilter.db")
    db.add_program("MUHH69000118", "https://tv.nrk.no/program/MUHH69000118")
    db.update_program("MUHH69000118", status="transcribing", progress=0.4, title="Gammel tittel")
    db.close()
    pdir = tmp_path / "programs" / "MUHH69000118"
    pdir.mkdir(parents=True)
    (pdir / "source.mp4").write_bytes(b"SOURCE")
    (pdir / "source.part.mp4").write_bytes(b"halv")  # rester fra avbrutt nedlasting

    modules, calls = make_fakes()
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        assert app.state.runner.wait_idle(10)
        p = client.get("/api/programs/MUHH69000118").json()
        assert p["status"] == "ready", p
        assert calls["download"] == 0 and calls["manifest"] == 0
        assert calls["extract"] == 1 and calls["transcribe"] == 1

    # Ny omstart: ingenting å gjøre, ordlisten seedes ikke på nytt
    modules, calls = make_fakes()
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        client.delete(f"/api/wordlist/{client.get('/api/wordlist').json()[0]['id']}")
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        assert app.state.runner.wait_idle(10)
        assert len(client.get("/api/wordlist").json()) == 2
        assert calls["transcribe"] == 0 and calls["mux"] == 0


def test_retry_after_error_reuses_work(env):
    pid = "MUHH69000118"
    real_mux = env.modules["audio"].mux

    def broken_mux(*a, **k):
        raise RuntimeError("ffmpeg krasjet")

    env.modules["audio"].mux = broken_mux
    p = add_program(env, pid)
    assert p["status"] == "error" and "ffmpeg krasjet" in p["error"]
    env.modules["audio"].mux = real_mux
    p = add_program(env, pid)  # ny innliming = nytt forsøk
    assert p["status"] == "ready"
    assert env.calls["transcribe"] == 1 and env.calls["download"] == 1


def test_index_served(env):
    r = env.client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
