"""Fortløpende behandling (JobRunner._progressive): lyd lastes ned og transkriberes i vinduer,
og avspilling starter før programmet er ferdig behandlet.

nrk (med en styrbar falsk AudioDownload) og transcribe er falske; `stream` er ekte mot den
syntetiske HLS-strømmen (se conftest.py/hls_util.py)."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.jobs as jobs
import app.main as main
from app import stream
from app.db import Database
from app.jobs import JobRunner, Modules
from app.main import create_app
from hls_util import N_SEGMENTS
from test_api import PID, NrkError, make_fakes

SR = 16000
DURATION = 14.0


# ------------------------------------------------------------ manus og falske moduler
def seg(start, end, words):
    """words: [(tekst, start, slutt)] -> segment i transkripsjonsformat."""
    return {"start": start, "end": end, "text": " ".join(w for w, _, _ in words),
            "words": [{"w": w, "start": s, "end": e, "p": 0.9} for w, s, e in words]}


#  Treff (ordliste: faen/helvete-stammer): 1,0  3,0  7,0  8,0  10,0  12,0
SCRIPT = [
    seg(0.5, 2.0, [("Faen", 1.0, 1.4), ("det", 1.5, 2.0)]),
    seg(2.5, 3.9, [("helvetes", 3.0, 3.4), ("bra", 3.5, 3.9)]),
    seg(4.5, 5.8, [("tull", 5.0, 5.4), ("tøys", 5.4, 5.8)]),
    seg(6.0, 7.6, [("fy", 6.0, 6.4), ("faen", 7.0, 7.4), ("da", 7.4, 7.6)]),
    seg(7.7, 9.0, [("helvete", 8.0, 8.5), ("ja", 8.5, 9.0)]),
    seg(9.2, 10.5, [("ok", 9.2, 9.6), ("faen", 10.0, 10.4), ("så", 10.4, 10.5)]),
    seg(11.0, 13.5, [("slutt", 11.0, 11.5), ("helvetes", 12.0, 12.5), ("ferdig", 13.0, 13.5)]),
]
HIT_STARTS = [1.0, 3.0, 7.0, 8.0, 10.0, 12.0]
FIRST, CHUNK, MARGIN = 6.0, 4.0, 1.0       # små vinduer for fart (14 s program)

# Vinduene som følger av manuset ovenfor: (release_til, forventet safe_until = slutten på siste
# innlagte ord). Vindu 5 (fra 10,5) er det siste og lages når nedlastingen er ferdig.
#   v1: [0, 6]      beholder segmenter som slutter ≤ 5,0         -> S1, S2   -> 3,9
#   v2: [3,9, 7,9]  beholder ≤ 6,9                               -> S3       -> 5,8
#   v3: [5,8, 9,8]  beholder ≤ 8,8                               -> S4       -> 7,6
#   v4: [7,6, 11,6] beholder ≤ 10,6                              -> S5, S6   -> 10,5
STEPS = [(6.0, 3.9), (8.0, 5.8), (10.0, 7.6), (12.0, 10.5)]
EXPECTED_WINDOWS = [(0.0, 6.0), (3.9, 7.9), (5.8, 9.8), (7.6, 11.6), (10.5, 14.0)]


class DownloadCtl:
    """Styrer den falske nedlastingen fra testen: hvor mye lyd som er «lastet ned»."""

    def __init__(self, total=DURATION):
        self.total = total
        self.avail = 0.0
        self.finished = False
        self.error: str | None = None
        self.fail_on_wait: int | None = None     # kast NrkError ved n-te wait_for
        self.start_error: str | None = None
        self.waits = 0
        self.stops = 0
        self.starts: list[tuple] = []
        self.cond = threading.Condition()

    def release(self, s):
        with self.cond:
            self.avail = min(float(s), self.total)
            self.cond.notify_all()

    def finish(self):
        with self.cond:
            self.avail, self.finished = self.total, True
            self.cond.notify_all()

    def fail(self, msg):
        with self.cond:
            self.error = msg
            self.cond.notify_all()


def make_download_class(ctl: DownloadCtl):
    class FakeAudioDownload:
        def __init__(self, hls_url, out_wav, expected_s=None):
            self.hls_url, self.out_wav, self.expected_s = hls_url, Path(out_wav), expected_s

        def start(self):
            if ctl.start_error:
                raise NrkError(ctl.start_error)
            ctl.starts.append((self.hls_url, self.out_wav, self.expected_s))
            self.out_wav.parent.mkdir(parents=True, exist_ok=True)
            self.out_wav.write_bytes(b"RIFF")          # finnes (som ekte); innholdet leses ikke
            return self

        @property
        def available_s(self):
            with ctl.cond:
                return ctl.avail

        @property
        def done(self):
            with ctl.cond:
                return ctl.finished

        def wait_for(self, t, timeout=None):
            deadline = time.monotonic() + 30           # sikring mot hengende tester
            with ctl.cond:
                ctl.waits += 1
                if ctl.fail_on_wait is not None and ctl.waits >= ctl.fail_on_wait:
                    raise NrkError("Nedlasting av lyd feilet: nettet døde")
                while ctl.avail < t and not ctl.finished and not ctl.error:
                    assert time.monotonic() < deadline, "wait_for hang"
                    ctl.cond.wait(0.05)
                if ctl.error:
                    raise NrkError(ctl.error)
                return ctl.avail

        def stop(self):
            ctl.stops += 1

    return FakeAudioDownload


def make_transcribe(script, log):
    """transcribe_window som Whisper: returnerer segmentene som ligger helt innenfor vinduet
    (de som krysser slutten kuttes av, de som starter før vinduet er allerede lagt inn)."""
    def read_wav_window(wav, t0, t1):
        assert Path(wav).exists()
        log["windows"].append((round(t0, 3), round(t1, 3)))
        return np.zeros(int(round((t1 - t0) * SR)), dtype=np.float32)

    def transcribe_window(audio, offset_s):
        dur = len(audio) / SR
        log["offsets"].append(round(offset_s, 3))
        out = [s for s in script if s["start"] >= offset_s - 1e-6 and s["end"] <= offset_s + dur + 1e-6]
        if log.get("boom") is not None and len(log["offsets"]) >= log["boom"]:
            raise RuntimeError("modellen krasjet")
        return json.loads(json.dumps(out))

    def transcribe(*a, **k):
        raise AssertionError("transcribe() skal ikke brukes ved fortløpende behandling")

    return SimpleNamespace(read_wav_window=read_wav_window, transcribe_window=transcribe_window,
                           transcribe=transcribe)


def build_modules(hls_url, ctl, script=None):
    modules, calls = make_fakes(hls_url)
    log = {"windows": [], "offsets": [], "boom": None}
    modules["nrk"].AudioDownload = make_download_class(ctl)
    modules["transcribe"] = make_transcribe(SCRIPT if script is None else script, log)
    return modules, calls, log


@pytest.fixture(autouse=True)
def small_windows(monkeypatch):
    monkeypatch.setattr(JobRunner, "FIRST_CHUNK_S", FIRST)
    monkeypatch.setattr(JobRunner, "CHUNK_S", CHUNK)
    monkeypatch.setattr(JobRunner, "COMMIT_MARGIN_S", MARGIN)


class Clock:
    """Styrbar monotonic-klokke for jobs-modulen (kun der; time-modulen ellers urørt)."""

    def __init__(self):
        self.t = 100.0

    def install(self, monkeypatch):
        real = time

        class T:
            monotonic = staticmethod(lambda: self.t)

            def __getattr__(self, name):
                return getattr(real, name)

        monkeypatch.setattr(jobs, "time", T())


# --------------------------------------------------------------------- HTTP-miljø
@pytest.fixture
def penv(tmp_path, hls, monkeypatch):
    monkeypatch.setattr(main, "MIN_PLAYABLE_S", 4.0)       # 14 s-strøm; i prod. 20 s
    ctl = DownloadCtl()
    clock = Clock()
    clock.install(monkeypatch)
    modules, calls, log = build_modules(hls.url, ctl)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        env = SimpleNamespace(client=client, app=app, data=tmp_path, ctl=ctl, clock=clock, calls=calls,
                              log=log, modules=modules, hls=hls)
        env.app.state.streamer.prefetch_s = 0              # ingen bakgrunnsforhåndslaging i testene
        try:
            yield env
        finally:
            ctl.finish()                                   # slipp en eventuelt ventende arbeider
            env.app.state.runner.stop(5)


def pdir(env) -> Path:
    return env.data / "programs" / PID


def start_program(env):
    r = env.client.post("/api/programs", json={"url": f"https://tv.nrk.no/program/{PID}"})
    assert r.status_code == 200, r.text
    return r.json()


def poll(cond, what, timeout=15.0):
    end = time.monotonic() + timeout
    while True:
        v = cond()
        if v:
            return v
        assert time.monotonic() < end, f"timeout: {what}"
        time.sleep(0.01)


def censor(env) -> dict | None:
    try:
        return json.loads((pdir(env) / "censor.json").read_text())
    except (OSError, ValueError):
        return None


def wait_safe(env, value):
    """Vent til en delvis plan med safe_until == value er skrevet (vinduet er ferdig)."""
    def ok():
        d = censor(env)
        return d if d and d["safe_until"] is not None and abs(d["safe_until"] - value) < 1e-6 else None
    return poll(ok, f"safe_until={value}")


def wait_idle(env):
    poll(lambda: not env.app.state.runner.is_active(PID), "ferdig behandlet")


def program(env) -> dict:
    return env.client.get(f"/api/programs/{PID}").json()


def advance(env, k):
    """Kjør vindu k (0-basert) ferdig: slipp nok lyd og vent på den delvise planen."""
    release, safe = STEPS[k]
    env.clock.t = 100.0 + 2.0 * k
    env.ctl.release(release)
    return wait_safe(env, safe)


def source_segments(env, n=1):
    return stream.Source(env.hls.url).variant(n).segments


def media(env, n=1):
    return env.client.get(f"/hls/{PID}/v{n}.m3u8")


def seg_lines(text):
    return [l for l in text.splitlines() if l and not l.startswith("#")]


def seg_status(env, n, i):
    return env.client.get(f"/hls/{PID}/v{n}/{i}.ts")


def expected_ready_segments(env, safe):
    return sum(1 for _, start, dur in source_segments(env) if start + dur <= safe - stream.SAFE_MARGIN_S + 1e-9)


# =========================================================================== E2E
def test_video_url_appears_before_ready_and_stays_the_same(penv):
    p = start_program(penv)
    assert p["video_url"] is None
    urls = []

    d = advance(penv, 0)                       # safe_until 3,9 -> spillbart til 0,9 s (< 4 s)
    p = program(penv)
    assert p["status"] == "transcribing" and p["video_url"] is None
    assert p["playable_until"] == pytest.approx(0.9)
    assert d["rate"] is None and p["wait_s"] is None   # ingen fartsmåling etter første vindu

    d = advance(penv, 1)                       # safe 5,8 -> 2,8 s
    p = program(penv)
    assert p["status"] == "transcribing" and p["video_url"] is None
    assert p["playable_until"] == pytest.approx(2.8)

    d = advance(penv, 2)                       # safe 7,6 -> 4,6 s ≥ 4 s: kan spilles
    p = program(penv)
    assert p["status"] == "transcribing"       # ... mens behandlingen fortsetter
    assert re.fullmatch(rf"/hls/{PID}/master\.m3u8\?v=\d+", p["video_url"]), p["video_url"]
    assert p["playable_until"] == pytest.approx(4.6)
    urls.append(p["video_url"])
    assert d["build"] == int(p["video_url"].rsplit("=", 1)[1])

    advance(penv, 3)
    p = program(penv)
    assert p["status"] == "transcribing" and p["playable_until"] == pytest.approx(7.5)
    urls.append(p["video_url"])

    penv.ctl.finish()
    wait_idle(penv)
    p = program(penv)
    assert p["status"] == "ready" and p["progress"] == 1.0 and p["error"] is None
    assert p["playable_until"] == 14.0                      # hele programmet
    assert p["wait_s"] is None
    urls.append(p["video_url"])
    assert len(set(urls)) == 1, urls                        # samme URL hele veien (spilleren trenger ikke laste om)
    assert censor(penv)["safe_until"] is None

    assert penv.calls["transcribe"] == 0                    # fullstendig transkribering brukes ikke
    assert penv.calls["download"] == 0                      # ... og heller ikke den gamle nedlastingen
    assert penv.ctl.stops == 1
    assert not (pdir(penv) / "audio16k.wav").exists()       # lyden ryddes bort til slutt
    assert not list(pdir(penv).glob("*.part*"))


def test_playlist_grows_and_gets_endlist_only_when_done(penv):
    start_program(penv)
    advance(penv, 0)
    advance(penv, 1)
    counts = []
    for k, (_, safe) in enumerate(STEPS[2:], start=2):
        advance(penv, k)
        r = media(penv)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/vnd.apple.mpegurl")
        assert r.headers["cache-control"] == "no-cache"
        lines = r.text.splitlines()
        assert lines[0] == "#EXTM3U"
        assert "#EXT-X-PLAYLIST-TYPE:EVENT" in lines
        assert any(l.startswith("#EXT-X-START:TIME-OFFSET=0") for l in lines)
        assert "#EXT-X-MEDIA-SEQUENCE:0" in lines
        assert "#EXT-X-ENDLIST" not in lines                # ikke ferdig: spilleren henter lista på nytt
        uris = seg_lines(r.text)
        assert uris == [f"v1/{i}.ts" for i in range(len(uris))]
        assert len(uris) == expected_ready_segments(penv, safe)
        # alle biter i lista slutter minst SAFE_MARGIN_S før grensen
        segs = source_segments(penv)
        assert all(segs[i][1] + segs[i][2] <= safe - stream.SAFE_MARGIN_S + 1e-9 for i in range(len(uris)))
        counts.append(len(uris))
    assert counts == [2, 3] and counts == sorted(counts)

    penv.ctl.finish()
    wait_idle(penv)
    lines = media(penv).text.splitlines()
    assert lines[-1] == "#EXT-X-ENDLIST"
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in lines             # typen endres ikke (HLS tillater det ikke)
    assert any(l.startswith("#EXT-X-START:TIME-OFFSET=0") for l in lines)
    assert seg_lines("\n".join(lines)) == [f"v1/{i}.ts" for i in range(N_SEGMENTS)]
    # samme for den andre varianten
    assert len(seg_lines(media(penv, 0).text)) == N_SEGMENTS
    assert media(penv, 0).text.splitlines()[-1] == "#EXT-X-ENDLIST"


def test_segments_outside_ready_area_are_404_inside_are_200_with_censoring(penv):
    start_program(penv)
    for k in range(3):
        advance(penv, k)                                    # safe 7,6: bit 0 og 1 er ferdige (≤ 4,6 s)
    src = penv.hls.segs[1]
    for i in (0, 1):                                        # treff ved 1,0 og 3,0
        r = seg_status(penv, 1, i)
        assert r.status_code == 200 and r.headers["content-type"] == "video/mp2t"
        assert r.content != src[i], i                        # sensurert
    for i in (2, 3, 6):                                     # ikke ferdig (også ubehandlede biter uten treff)
        r = seg_status(penv, 1, i)
        assert r.status_code == 404, i
        assert "ikke ferdig" in r.json()["detail"]
    assert seg_status(penv, 1, 99).status_code == 404       # ukjent bit
    assert seg_status(penv, 0, 3).status_code == 404        # også i den andre varianten

    advance(penv, 3)                                        # safe 10,5: bit 2 (4–6 s) er klar og urørt
    r = seg_status(penv, 1, 2)
    assert r.status_code == 200 and r.content == src[2]
    assert seg_status(penv, 1, 3).status_code == 404        # 6–8 s har treff ved 7,0 men er ikke klar (8 > 7,5)

    penv.ctl.finish()
    wait_idle(penv)
    for i in range(N_SEGMENTS):
        assert seg_status(penv, 1, i).status_code == 200, i
    assert seg_status(penv, 1, 3).content != src[3]         # treffet ved 7,0 er nå sensurert


def test_hits_appear_along_the_way(penv):
    start_program(penv)
    seen = []
    for k in range(4):
        d = advance(penv, k)
        api = penv.client.get(f"/api/programs/{PID}/hits").json()
        assert [h["start"] for h in api] == [h["start"] for h in d["hits"]]     # plan og API stemmer
        seen.append([h["start"] for h in api])
        p = program(penv)
        assert p["hits_total"] == len(api) and p["status"] == "transcribing"
    assert seen == [[1.0, 3.0], [1.0, 3.0], [1.0, 3.0, 7.0], [1.0, 3.0, 7.0, 8.0, 10.0]]
    penv.ctl.finish()
    wait_idle(penv)
    final = penv.client.get(f"/api/programs/{PID}/hits").json()
    assert [h["start"] for h in final] == HIT_STARTS
    assert [h["word"] for h in final] == ["Faen", "helvetes", "faen", "helvete", "faen", "helvetes"]
    assert [h["start"] for h in censor(penv)["hits"]] == HIT_STARTS


def test_censored_segment_is_reused_when_plan_is_extended(penv, monkeypatch):
    """Cachenøkkelen er treffene rundt biten, ikke planversjonen: en ferdig bit lages ikke
    på nytt selv om planen oppdateres med nye treff lenger ut."""
    made = []
    real = stream.censor_segment

    def counting(segs, idx, *a, **k):
        made.append(idx)
        return real(segs, idx, *a, **k)

    monkeypatch.setattr(stream, "censor_segment", counting)
    start_program(penv)
    for k in range(3):
        advance(penv, k)
    first = seg_status(penv, 1, 0).content
    assert len(made) == 1
    v1 = penv.app.state.streamer.plan(PID).version
    advance(penv, 3)                                        # planen utvides med treff ved 8,0 og 10,0
    penv.ctl.finish()
    wait_idle(penv)
    assert seg_status(penv, 1, 0).content == first          # nytt plan-objekt, samme resultat ...
    assert penv.app.state.streamer.plan(PID).version != v1
    assert len(made) == 1                                   # ... uten ny sensurering
    assert seg_status(penv, 1, 1).content != penv.hls.segs[1][1]
    assert len(made) == 2
    assert seg_status(penv, 1, 3).content != penv.hls.segs[1][3]   # nytt treff lenger ut: sensureres når det trengs
    assert len(made) == 3


def test_windows_progress_and_rate(penv):
    start_program(penv)
    d = advance(penv, 0)
    lo, hi = 0.20, 0.90
    assert program(penv)["progress"] == pytest.approx(lo + (hi - lo) * 3.9 / DURATION, abs=1e-3)
    assert d["rate"] is None
    d = advance(penv, 1)                                    # klokka: 2 s etter første vindu
    # behandlet 3,9 → 5,8 (1,9 s lyd) på 2,0 s
    assert d["rate"] == pytest.approx(1.9 / 2.0)
    p = program(penv)
    assert p["progress"] == pytest.approx(lo + (hi - lo) * 5.8 / DURATION, abs=1e-3)
    # sikkerhetsslakk 30 s: (14 − 5,8) / 0,95 − 14 + 30
    assert p["wait_s"] == round(max(0.0, (14.0 - 5.8) / 0.95 - 14.0 + 30.0))
    assert p["wait_s"] >= 0 and isinstance(p["wait_s"], int)
    prog = []
    for k in (2, 3):
        penv.clock.t = 110 + 10 * k
        advance_release = STEPS[k]
        penv.ctl.release(advance_release[0])
        wait_safe(penv, advance_release[1])
        prog.append(program(penv)["progress"])
    assert prog == sorted(prog)                             # fremdriften går bare framover
    penv.ctl.finish()
    wait_idle(penv)
    assert program(penv)["progress"] == 1.0


def test_partial_transcript_is_saved_and_not_a_full_one(penv):
    start_program(penv)
    advance(penv, 0)
    db = penv.app.state.db
    t = db.get_transcript(PID)
    assert t["complete"] is False and t["transcribed_until"] == pytest.approx(3.9)
    assert t["segments"] == SCRIPT[:2]                      # S3 (slutter 5,8 > 5,0) er ikke med ennå
    assert db.has_transcript(PID) is False
    advance(penv, 1)
    t = db.get_transcript(PID)
    assert t["segments"] == SCRIPT[:3] and t["transcribed_until"] == pytest.approx(5.8)
    penv.ctl.finish()
    wait_idle(penv)
    t = db.get_transcript(PID)
    assert t["complete"] is True and db.has_transcript(PID) is True
    assert t["segments"] == SCRIPT                          # hvert segment nøyaktig én gang, ingen tapt
    assert t["duration"] == DURATION


# =================================================================== vindusskjøting
def run_sync(tmp_path, hls_url, script=None, ctl=None, margin=MARGIN, first=FIRST, chunk=CHUNK,
             monkeypatch=None, prepare=None):
    """Kjører hele jobben synkront (all lyd er «lastet ned» på forhånd)."""
    ctl = ctl or DownloadCtl()
    if not ctl.finished and ctl.avail == 0:
        ctl.finish()
    modules, calls, log = build_modules(hls_url, ctl, script)
    db = Database(tmp_path / "t.db")
    db.add_program(PID, f"https://tv.nrk.no/program/{PID}")
    db.seed_words(modules["matcher"].DEFAULT_WORDLIST)
    if prepare:
        prepare(db)
    runner = JobRunner(db, tmp_path, Modules(modules))
    runner.FIRST_CHUNK_S, runner.CHUNK_S, runner.COMMIT_MARGIN_S = first, chunk, margin
    runner.process(PID)
    return SimpleNamespace(db=db, runner=runner, ctl=ctl, log=log, calls=calls, modules=modules)


def all_words(transcript):
    return [(w["w"], w["start"]) for s in transcript["segments"] for w in s["words"]]


def test_windows_follow_commit_logic(tmp_path, hls):
    r = run_sync(tmp_path, hls.url)
    assert r.log["windows"] == EXPECTED_WINDOWS
    assert r.log["offsets"] == [w[0] for w in EXPECTED_WINDOWS]
    t = r.db.get_transcript(PID)
    assert t["segments"] == SCRIPT and t["complete"] is True
    assert r.db.get_program(PID)["status"] == "ready"
    assert r.ctl.stops == 1


@pytest.mark.parametrize("first, chunk, margin", [
    (6.0, 4.0, 0.0), (6.0, 4.0, 0.5), (6.0, 4.0, 1.0), (6.0, 4.0, 2.0),
    (5.0, 3.0, 0.0), (4.0, 7.0, 0.5), (4.0, 7.0, 1.0), (30.0, 120.0, 4.0), (30.0, 120.0, 0.0),
])
def test_no_duplicates_and_no_lost_words_for_window_setups(tmp_path, hls, first, chunk, margin):
    r = run_sync(tmp_path, hls.url, margin=margin, first=first, chunk=chunk)
    t = r.db.get_transcript(PID)
    expected = all_words({"segments": SCRIPT})
    assert all_words(t) == expected                           # hvert ord nøyaktig én gang, i rekkefølge
    # hvert vindu starter der forrige slapp, minst 1 s lenger fram, og slutter ikke etter lydens slutt
    windows = r.log["windows"]
    assert windows[0][0] == 0.0
    assert all(b[0] >= a[0] + 1.0 - 1e-9 for a, b in zip(windows, windows[1:]))
    assert all(w[1] <= DURATION + 1e-9 for w in windows)
    assert [h["start"] for h in json.loads((tmp_path / "programs" / PID / "censor.json").read_text())["hits"]] \
        == HIT_STARTS


def test_segment_near_window_end_is_redone_not_duplicated(tmp_path, hls):
    """Et segment som slutter innenfor COMMIT_MARGIN_S fra vindusslutten legges ikke inn, men
    transkriberes på nytt i neste vindu (som starter ved siste innlagte ord)."""
    script = [
        seg(0.5, 4.0, [("a", 0.5, 2.0), ("b", 2.0, 4.0)]),         # slutter ≤ 5,0 (= 6 − 1): beholdes
        seg(4.2, 5.01, [("c", 4.2, 5.01)]),                         # slutter 5,01 > 5,0: ikke i vindu 1
        seg(7.0, 7.9, [("d", 7.0, 7.9)]),
    ]
    r = run_sync(tmp_path, hls.url, script=script)
    assert r.log["windows"][0] == (0.0, 6.0)
    assert r.log["windows"][1][0] == pytest.approx(4.0)            # = slutten på siste innlagte ord (b)
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["a", "b", "c", "d"]


def test_segment_ending_exactly_at_margin_is_committed(tmp_path, hls):
    script = [seg(0.5, 5.0, [("a", 0.5, 5.0)]), seg(5.2, 8.0, [("b", 5.2, 8.0)])]
    r = run_sync(tmp_path, hls.url, script=script)
    assert r.log["windows"][1][0] == pytest.approx(5.0)            # a ≤ 6,0 − 1,0 beholdt
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["a", "b"]


def test_no_speech_window_ends_at_commit_boundary(tmp_path, hls):
    """Ingen tale i første vindu: neste vindu starter ved vindusslutt − margin."""
    r = run_sync(tmp_path, hls.url, script=[seg(8.0, 9.0, [("a", 8.0, 9.0)])])
    assert r.log["windows"][:2] == [(0.0, 6.0), (5.0, 9.0)]
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["a"]


def test_window_advances_at_least_one_second(tmp_path, hls):
    """Også når marginen er større enn det som blir igjen av vinduet: minst +1 s per vindu."""
    r = run_sync(tmp_path, hls.url, script=[], margin=4.5)
    starts = [w[0] for w in r.log["windows"]]
    assert starts[:4] == pytest.approx([0.0, 1.5, 2.5, 3.5])
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(starts, starts[1:]))
    assert r.db.get_program(PID)["status"] == "ready"          # og jobben blir ferdig


BUG = ("app/jobs.py _progressive: når ingen segmenter kan legges inn i et vindu (alle slutter innenfor "
       "COMMIT_MARGIN_S av vindusslutten) settes neste vindu til end − margin, selv om et av de "
       "forkastede segmentene starter før det punktet – ordene i det segmentet går tapt")


def test_long_segment_crossing_commit_boundary_loses_no_words(tmp_path, hls):
    script = [seg(0.5, 5.5, [("lang", 0.5, 2.0), ("setning", 2.0, 3.5), ("uten", 3.5, 5.0),
                             ("pause", 5.0, 5.5)])]
    r = run_sync(tmp_path, hls.url, script=script)
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["lang", "setning", "uten", "pause"]


def test_speech_starting_late_in_window_loses_no_words(tmp_path, hls):
    """Stillhet/musikk først, så tale som starter sent i vinduet og slutter i marginen."""
    script = [seg(3.0, 5.6, [("første", 3.0, 4.0), ("ord", 4.0, 5.6)]), seg(7.0, 7.9, [("neste", 7.0, 7.9)])]
    r = run_sync(tmp_path, hls.url, script=script)
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["første", "ord", "neste"]


def test_last_window_commits_everything(tmp_path, hls):
    """Det siste vinduet (nedlasting ferdig) beholder alle segmenter, også de nær slutten."""
    script = [seg(12.0, 13.99, [("sist", 12.0, 13.99)])]
    r = run_sync(tmp_path, hls.url, script=script)
    assert [w for w, _ in all_words(r.db.get_transcript(PID))] == ["sist"]
    assert r.db.get_transcript(PID)["transcribed_until"] == pytest.approx(DURATION)


def test_tiny_final_tail_is_not_transcribed(tmp_path, hls):
    """Mindre enn 0,3 s lyd igjen gir ikke et eget vindu."""
    ctl = DownloadCtl(total=6.2)
    ctl.finish()
    r = run_sync(tmp_path, hls.url, script=[seg(0.5, 3.0, [("a", 0.5, 3.0)])], ctl=ctl)
    # vindu 1: [0, 6,0] er ikke siste (6,0 < 6,2); beholder ≤ 5,0 -> pos = 3,0; vindu 2: [3,0, 6,2] siste
    assert r.log["windows"] == [(0.0, 6.0), (3.0, 6.2)]
    ctl2 = DownloadCtl(total=6.0 + 0.1)
    ctl2.finish()
    r = run_sync(tmp_path / "b", hls.url, script=[seg(0.5, 2.0, [("a", 0.5, 2.0)])], ctl=ctl2)
    assert r.db.get_program(PID)["status"] == "ready"


def test_progressive_not_used_without_window_support(tmp_path, hls):
    """Uten transcribe_window/AudioDownload brukes den vanlige pipelinen."""
    modules, calls = make_fakes(hls.url)                     # har verken transcribe_window eller AudioDownload
    db = Database(tmp_path / "t.db")
    db.add_program(PID, "x")
    runner = JobRunner(db, tmp_path, Modules(modules))
    assert runner._progressive_ok() is False
    runner.process(PID)
    assert calls["transcribe"] == 1 and calls["download"] == 1
    assert db.get_transcript(PID)["complete"] is True


# =========================================================== has_transcript / gjenopptak
def test_has_transcript_only_true_for_complete(tmp_path):
    db = Database(tmp_path / "t.db")
    db.add_program(PID, "x")
    assert db.has_transcript(PID) is False
    db.save_transcript(PID, {"segments": [], "complete": False, "transcribed_until": 3.0})
    assert db.has_transcript(PID) is False
    db.save_transcript(PID, {"segments": [], "complete": True})
    assert db.has_transcript(PID) is True
    db.save_transcript(PID, {"segments": []})                # eldre lagrede transkripsjoner har ikke feltet
    assert db.has_transcript(PID) is True


def partial_state(db, upto_windows=2):
    """Slik databasen ser ut etter at de første vinduene er ferdige."""
    db.update_program(PID, status="transcribing", progress=0.3, title="Gammel tittel")
    db.save_transcript(PID, {"segments": SCRIPT[:2], "complete": False, "transcribed_until": 3.9})


def test_resume_continues_from_transcribed_until(tmp_path, hls):
    r = run_sync(tmp_path, hls.url, prepare=partial_state)
    # første vindu starter ved 3,9 – ikke 0 – og lyden lastes ned på nytt fra begynnelsen
    assert r.log["windows"] == [(3.9, 9.9), (7.6, 11.6), (10.5, 14.0)]
    assert r.ctl.starts and r.ctl.starts[0][0] == hls.url
    t = r.db.get_transcript(PID)
    assert t["segments"] == SCRIPT and t["complete"] is True      # ingenting dobbelt eller tapt
    assert r.calls["manifest"] == 1                               # manifestet hentes på nytt
    assert r.db.get_program(PID)["status"] == "ready"
    assert r.calls["transcribe"] == 0


def test_resume_after_restart_through_app(tmp_path, hls, monkeypatch):
    monkeypatch.setattr(main, "MIN_PLAYABLE_S", 4.0)
    db = Database(tmp_path / "bannefilter.db")
    db.add_program(PID, f"https://tv.nrk.no/program/{PID}")
    partial_state(db)
    db.close()
    ctl = DownloadCtl()
    modules, calls, log = build_modules(hls.url, ctl)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        try:
            ctl.release(10.0)
            poll(lambda: log["windows"], "første vindu")
            assert log["windows"][0] == (3.9, 9.9)                # starter ved lagret transcribed_until
            ctl.finish()
            assert app.state.runner.wait_idle(15)
            p = client.get(f"/api/programs/{PID}").json()
            assert p["status"] == "ready" and p["video_url"]
            assert app.state.db.get_transcript(PID)["segments"] == SCRIPT
            assert calls["transcribe"] == 0
        finally:
            ctl.finish()


def test_complete_transcript_skips_download_and_windows(tmp_path, hls):
    def done(db):
        db.save_transcript(PID, {"segments": SCRIPT, "complete": True, "duration": DURATION})
        db.update_program(PID, title="T")
    r = run_sync(tmp_path, hls.url, prepare=done)
    assert r.log["windows"] == [] and r.ctl.starts == []
    assert r.db.get_program(PID)["status"] == "ready"
    assert [h["start"] for h in json.loads((tmp_path / "programs" / PID / "censor.json").read_text())["hits"]] == HIT_STARTS


def test_retry_after_download_error_resumes_from_saved_progress(penv):
    start_program(penv)
    advance(penv, 0)
    advance(penv, 1)                                          # transkribert til 5,8
    penv.ctl.fail("Nedlasting av lyd feilet: nettet døde")
    poll(lambda: program(penv)["status"] == "error", "feilstatus")
    p = program(penv)
    assert p["error"] == "Nedlasting av lyd feilet: nettet døde"   # norsk melding rett fra NrkError
    assert penv.ctl.stops == 1                                # nedlastingen stoppes
    assert penv.app.state.db.has_transcript(PID) is False
    assert penv.app.state.db.get_transcript(PID)["transcribed_until"] == pytest.approx(5.8)
    wait_idle(penv)

    # nytt forsøk (ny innliming) fortsetter ved 5,8
    penv.ctl.error = None
    penv.ctl.avail = 0.0
    penv.log["windows"].clear()
    start_program(penv)
    penv.ctl.finish()
    poll(lambda: program(penv)["status"] == "ready", "ferdig etter nytt forsøk")
    assert penv.log["windows"][0][0] == pytest.approx(5.8)
    assert penv.app.state.db.get_transcript(PID)["segments"] == SCRIPT
    assert len(penv.ctl.starts) == 2                          # ny nedlasting startet


# ================================================================== feilhåndtering
def test_download_error_midway_gives_error_status_with_norwegian_message(tmp_path, hls):
    ctl = DownloadCtl()
    ctl.finish()
    ctl.fail_on_wait = 3                                      # feiler i vindu 3
    r = run_sync(tmp_path, hls.url, ctl=ctl)
    p = r.db.get_program(PID)
    assert p["status"] == "error" and p["error"] == "Nedlasting av lyd feilet: nettet døde"
    assert ctl.stops == 1
    assert r.db.has_transcript(PID) is False
    assert r.db.get_transcript(PID)["transcribed_until"] == pytest.approx(5.8)   # to vinduer lagret
    assert (tmp_path / "programs" / PID / "censor.json").exists()                # delvis plan finnes


def test_download_start_error_reported(tmp_path, hls):
    ctl = DownloadCtl()
    ctl.start_error = "Kunne ikke lese strømmen fra NRK: nede"
    r = run_sync(tmp_path, hls.url, ctl=ctl)
    p = r.db.get_program(PID)
    assert p["status"] == "error" and p["error"] == "Kunne ikke lese strømmen fra NRK: nede"


def test_unexpected_error_in_transcription_is_reported_and_download_stopped(tmp_path, hls):
    ctl = DownloadCtl()
    ctl.finish()
    modules, calls, log = build_modules(hls.url, ctl)
    log["boom"] = 2
    db = Database(tmp_path / "t.db")
    db.add_program(PID, "x")
    runner = JobRunner(db, tmp_path, Modules(modules))
    runner.process(PID)
    p = db.get_program(PID)
    assert p["status"] == "error" and p["error"] == "Noe gikk galt under behandlingen: modellen krasjet"
    assert ctl.stops == 1


def test_program_deleted_midway_cancels_and_cleans_up(penv):
    start_program(penv)
    advance(penv, 0)
    assert pdir(penv).exists()
    assert penv.client.delete(f"/api/programs/{PID}").status_code == 200
    penv.ctl.release(8.0)                                     # arbeideren våkner og oppdager slettingen
    wait_idle(penv)
    assert not pdir(penv).exists()                            # ingenting blir liggende
    assert penv.ctl.stops == 1
    assert penv.client.get(f"/api/programs/{PID}").status_code == 404
    assert penv.app.state.db.get_transcript(PID) is None     # ingen foreldreløs delvis transkripsjon


# ====================================================== program_out: playable_until / wait_s
@pytest.fixture
def api(tmp_path, hls):
    modules, calls = make_fakes(hls.url)
    app = create_app(data_dir=tmp_path, modules=modules)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, app=app, data=tmp_path)


def put_plan(api, doc, duration=3600.0, status="transcribing", pid=PID):
    db = api.app.state.db
    if db.get_program(pid) is None:
        db.add_program(pid, "x")
    db.update_program(pid, status=status, duration_s=duration, title="T", hls_url="x")
    d = api.data / "programs" / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "censor.json").write_text(json.dumps({"hits": [], "build": 777, "updated": 0, **doc}))
    return api.client.get(f"/api/programs/{pid}").json()


def test_program_out_without_plan_has_no_playback(api):
    api.app.state.db.add_program(PID, "x")
    p = api.client.get(f"/api/programs/{PID}").json()
    assert p["video_url"] is None and p["playable_until"] is None and p["wait_s"] is None


@pytest.mark.parametrize("safe, playable, has_url", [
    (0.0, 0.0, False),
    (2.0, 0.0, False),            # safe < 3 s: aldri negativ
    (22.9, 19.9, False),          # like under MIN_PLAYABLE_S (20 s)
    (23.0, 20.0, True),           # akkurat 20 s: kan spilles
    (500.0, 497.0, True),
])
def test_program_out_playable_until_and_threshold(api, safe, playable, has_url):
    p = put_plan(api, {"safe_until": safe, "rate": None})
    assert p["playable_until"] == pytest.approx(playable)
    assert (p["video_url"] is not None) is has_url
    if has_url:
        assert p["video_url"] == f"/hls/{PID}/master.m3u8?v=777"
    assert p["wait_s"] is None


def test_program_out_complete_plan_is_playable_for_full_duration(api):
    p = put_plan(api, {"safe_until": None, "rate": None}, status="ready")
    assert p["video_url"] == f"/hls/{PID}/master.m3u8?v=777"
    assert p["playable_until"] == 3600.0 and p["wait_s"] is None
    p = put_plan(api, {"safe_until": None}, duration=None, status="ready")     # ukjent varighet
    assert p["video_url"] and p["playable_until"] is None
    p = put_plan(api, {"hits": [], "build": 0}, status="ready")                 # (eldre planfil uten felt)
    assert p["video_url"] == f"/hls/{PID}/master.m3u8?v=0"


@pytest.mark.parametrize("safe, rate, dur, wait", [
    # 1 s lyd per sekund, 600 s ferdig av 3600: ferdig om 3000 s, avspilling tar 3600 s -> ingen venting
    (600.0, 1.0, 3600.0, 0),
    # halv fart: ferdig om 6000 s -> må vente 6000 − 3600 + 30
    (600.0, 0.5, 3600.0, 2430),
    # rask transkribering (5x): ingen venting
    (600.0, 5.0, 3600.0, 0),
    # kort program: slakken på 30 s gjelder: (60 − 30)/0,5 − 60 + 30 = 30
    (30.0, 0.5, 60.0, 30),
])
def test_program_out_wait_s(api, safe, rate, dur, wait):
    p = put_plan(api, {"safe_until": safe, "rate": rate}, duration=dur)
    assert p["wait_s"] == wait
    assert isinstance(p["wait_s"], int) and p["wait_s"] >= 0


def test_program_out_wait_s_none_without_rate_or_duration(api):
    assert put_plan(api, {"safe_until": 100.0, "rate": None})["wait_s"] is None
    assert put_plan(api, {"safe_until": 100.0, "rate": 0})["wait_s"] is None
    assert put_plan(api, {"safe_until": 100.0, "rate": 2.0}, duration=None)["wait_s"] is None


# ============================================= stream: spilleliste / plan / NotReady (enhet)
def test_media_playlist_unit(hls):
    src = stream.Source(hls.url)
    full = src.media_playlist(1)
    assert full.endswith("#EXT-X-ENDLIST\n") and full.count("#EXTINF") == N_SEGMENTS
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in full and "#EXT-X-PLAYLIST-TYPE:VOD" not in full
    assert "#EXT-X-START:TIME-OFFSET=0" in full
    assert full.count("#EXT-X-PLAYLIST-TYPE") == 1 and full.count("#EXT-X-START") == 1
    segs = src.variant(1).segments
    for safe in (0.0, 4.9, 5.0, 7.0, 9.0, 13.9, 16.9, 17.0, 100.0):
        text = src.media_playlist(1, safe_until=safe)
        n = sum(1 for _, s, d in segs if s + d <= safe - stream.SAFE_MARGIN_S + 1e-9)
        assert text.count("#EXTINF") == n, safe
        assert "#EXT-X-PLAYLIST-TYPE:EVENT" in text and "#EXT-X-START:TIME-OFFSET=0" in text
        assert ("#EXT-X-ENDLIST" in text) is False            # med safe_until aldri ENDLIST
        assert seg_lines(text) == [f"v1/{i}.ts" for i in range(n)]
    assert src.media_playlist(1, safe_until=5.0).count("#EXTINF") == 1       # 2 s ≤ 5 − 3 (grensen er inkluderende)
    assert src.media_playlist(1, safe_until=4.99).count("#EXTINF") == 0
    assert src.media_playlist(1, safe_until=100.0).count("#EXTINF") == N_SEGMENTS   # alt klart, men fortsatt ikke ENDLIST


def test_censor_plan_ready_and_signature():
    hits = [{"start": 5.0, "end": 5.4, "replacement": "beep", "recording_path": None},
            {"start": 20.0, "end": 20.4, "replacement": "silence", "recording_path": None}]
    p = stream.CensorPlan(hits, "v", safe_until=10.0)
    assert p.ready(7.0) and not p.ready(7.01)                 # slutt ≤ safe − 3
    assert stream.CensorPlan(hits, "v").ready(1e9)            # None = alt er ferdig
    assert stream.CensorPlan(hits, "v", safe_until=0.0).ready(-3.0)

    full = stream.CensorPlan(hits, "annen-versjon")
    assert p.signature(4.0, 6.0) == full.signature(4.0, 6.0)  # uavhengig av versjon og safe_until
    assert p.signature(4.0, 6.0) != p.signature(10.0, 12.0)   # ulike treff rundt
    assert p.signature(10.0, 12.0) == ()                      # ingen treff nær
    moved = stream.CensorPlan([{**hits[0], "start": 5.2}], "v")
    assert moved.signature(4.0, 6.0) != p.signature(4.0, 6.0)  # endret tid -> ny nøkkel
    other = stream.CensorPlan([{**hits[0], "replacement": "silence"}], "v")
    assert other.signature(4.0, 6.0) != p.signature(4.0, 6.0)  # endret erstatning -> ny nøkkel
    # treff som kommer til nær biten endrer nøkkelen (biten må lages på nytt)
    extra = stream.CensorPlan(hits + [{"start": 5.9, "end": 6.3, "replacement": "beep",
                                       "recording_path": None}], "v")
    assert extra.signature(4.0, 6.0) != p.signature(4.0, 6.0)


def test_streamer_raises_not_ready_before_safe_area(hls):
    src = stream.Source(hls.url)
    st = stream.Streamer()
    plan = stream.CensorPlan([], "v", safe_until=7.6)         # bit 0, 1 klare (slutt ≤ 4,6)
    for i in (0, 1):
        assert st.segment(PID, src, 1, i, plan) == hls.segs[1][i]
    for i in (2, 6):
        with pytest.raises(stream.NotReady):
            st.segment(PID, src, 1, i, plan)
    with pytest.raises(stream.NotFound):                      # ukjent bit er fortsatt NotFound
        st.segment(PID, src, 1, 99, plan)
    assert issubclass(stream.NotReady, stream.StreamError) and not issubclass(stream.NotReady, stream.NotFound)
    done = stream.CensorPlan([], "v")                         # safe_until=None: alt kan hentes
    assert st.segment(PID, src, 1, 6, done) == hls.segs[1][6]


def test_group_chunks_limits_speech_per_group():
    from app.transcribe import group_chunks
    g = group_chunks([{"start": 0, "end": 100}, {"start": 150, "end": 300},
                      {"start": 400, "end": 1000}, {"start": 1100, "end": 1150}], 250)
    assert g == [[{"start": 0, "end": 100}, {"start": 150, "end": 300}],
                 [{"start": 400, "end": 650}], [{"start": 650, "end": 900}],
                 [{"start": 900, "end": 1000}, {"start": 1100, "end": 1150}]]
    assert group_chunks([], 250) == []


# --- Gruppevis oppdatering av avspillingsgrensen ------------------------------

class _GroupFake:
    """Falsk transcribe med transcribe_groups: grupper gitt som (start, slutt)."""
    def __init__(self, groups):
        self.groups = groups

    def transcribe_groups(self, audio, offset):
        for i, (a, b) in enumerate(self.groups):
            yield {"start": a, "end": b, "last": i == len(self.groups) - 1,
                   "segments": [{"start": a, "end": b, "text": "x",
                                 "words": [{"w": "x", "start": a, "end": b, "p": 1.0}]}]}


def _runner_with(groups):
    from app.jobs import JobRunner
    r = JobRunner.__new__(JobRunner)
    r.m = type("M", (), {"transcribe": _GroupFake(groups)})()
    r._check = lambda pid: None
    return r


def test_window_by_groups_moves_limit_after_each_group():
    r = _runner_with([(102, 110), (115, 125), (140, 150), (160, 170)])
    calls, tr = [], {"segments": []}
    new = r._window_by_groups("p", tr, None, 100.0, 220.0, False, calls.append)
    assert calls == [110, 125, 150, 220] and new == 220       # grensen flyttes underveis
    assert len(tr["segments"]) == 4


def test_window_by_groups_redoes_cut_last_group():
    r = _runner_with([(102, 110), (115, 125), (200, 219.9)])   # siste gruppe når vindusslutt
    calls, tr = [], {"segments": []}
    new = r._window_by_groups("p", tr, None, 100.0, 220.0, False, calls.append)
    assert new == 200 and calls[-1] == 200                    # tas på nytt fra 200 s
    assert [s["start"] for s in tr["segments"]] == [102, 115]


def test_window_by_groups_final_window_keeps_everything():
    r = _runner_with([(102, 110), (200, 219.9)])
    calls, tr = [], {"segments": []}
    assert r._window_by_groups("p", tr, None, 100.0, 220.0, True, calls.append) == 220
    assert len(tr["segments"]) == 2 and calls[-1] == 220


def test_window_by_groups_single_long_group_is_committed():
    r = _runner_with([(100.2, 219.95)])
    calls, tr = [], {"segments": []}
    assert r._window_by_groups("p", tr, None, 100.0, 220.0, False, calls.append) == 220


def test_window_by_groups_no_speech_moves_to_end():
    r = _runner_with([])
    calls, tr = [], {"segments": []}
    assert r._window_by_groups("p", tr, None, 0.0, 30.0, False, calls.append) == 30
    assert calls == [30]
