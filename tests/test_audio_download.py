"""Tester for nrk.AudioDownload / download_audio16k mot en liten syntetisk HLS-strøm (file://)."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from app import nrk, stream, transcribe
from hls_util import N_SEGMENTS, snr_db

SR = 16000
HEADER_BYTES = 44


# --------------------------------------------------------------------- hjelpere
def read_wav(path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def reference_audio(hls) -> np.ndarray:
    """Samme lyd rett fra spillelisten med ffmpeg (laveste variant = «lo»)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(hls.root / "lo" / "v.m3u8"),
                        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype="<i2").astype(np.float32) / 32768


def finish(dl: nrk.AudioDownload, timeout: float = 30) -> None:
    end = time.monotonic() + timeout
    while not dl.done:
        assert time.monotonic() < end, "nedlastingen ble ikke ferdig"
        dl.wait_for(dl.available_s + 100, timeout=0.5)


class Gate:
    """Styrer når de enkelte .ts-bitene «kommer» fra nettet (per bitnummer)."""

    def __init__(self, monkeypatch, delay=None):
        self.events = {i: threading.Event() for i in range(N_SEGMENTS)}
        self.fetched: list[int] = []
        self.delay = delay or (lambda i: 0.0)
        real = stream.fetch

        def gated(url, timeout=30):
            m = re.search(r"s(\d+)\.ts$", url)
            if m:
                i = int(m.group(1))
                assert self.events[i].wait(30), f"bit {i} ble aldri sluppet"
                time.sleep(self.delay(i))
                self.fetched.append(i)
            return real(url, timeout)

        monkeypatch.setattr(stream, "fetch", gated)

    def release(self, *idx):
        for i in idx:
            self.events[i].set()

    def release_all(self):
        self.release(*self.events)


@pytest.fixture
def no_retry_sleep(monkeypatch):
    """_fetch prøver 4 ganger med 1+2+3 s pause – hopp over ventingen i testene."""
    monkeypatch.setattr(nrk, "time", SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic))


# ------------------------------------------------------------------ vellykket
def test_full_download_length_header_and_content(hls, tmp_path):
    out = tmp_path / "ut" / "a.wav"           # mappen opprettes
    dl = nrk.AudioDownload(hls.url, out, 14.0).start()
    got = dl.wait_for(1e9)
    assert dl.done and dl.error is None
    assert got == dl.available_s
    assert got == pytest.approx(14.0, abs=0.1)

    raw = out.read_bytes()
    n = (len(raw) - HEADER_BYTES) // 2
    assert n / SR == pytest.approx(dl.available_s)
    # header rettet til faktisk lengde (var romslig forhåndsverdi)
    with wave.open(str(out)) as w:
        assert w.getnframes() == n
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR)
    assert raw[:4] == b"RIFF" and raw[8:16] == b"WAVEfmt "
    assert int.from_bytes(raw[4:8], "little") == 36 + n * 2
    assert int.from_bytes(raw[40:44], "little") == n * 2


def test_same_audio_as_ffmpeg_directly_from_playlist(hls, tmp_path):
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    dl.wait_for(1e9)
    got, ref = read_wav(tmp_path / "a.wav"), reference_audio(hls)
    assert abs(len(got) - len(ref)) <= 2048                 # samme lengde (ev. kodekforsinkelse)
    n = min(len(got), len(ref))
    assert snr_db(ref[:n], got[:n]) > 40
    assert np.abs(got).max() > 0.1                          # ikke stillhet


def test_downloaded_in_order_even_when_bits_arrive_out_of_order(hls, tmp_path, monkeypatch):
    """Parallell nedlasting: tidlige biter er tregest, men lyden skal fortsatt komme i rekkefølge."""
    gate = Gate(monkeypatch, delay=lambda i: (N_SEGMENTS - i) * 0.06)
    gate.release_all()
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    dl.wait_for(1e9)
    assert sorted(gate.fetched) == list(range(N_SEGMENTS))
    assert gate.fetched != sorted(gate.fetched)             # de kom faktisk i vilkårlig rekkefølge
    got, ref = read_wav(tmp_path / "a.wav"), reference_audio(hls)
    n = min(len(got), len(ref))
    assert snr_db(ref[:n], got[:n]) > 40


def test_expected_duration_defaults_when_unknown(hls, tmp_path):
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", None)
    assert dl.expected_s == 4 * 3600
    dl2 = nrk.AudioDownload(hls.url, tmp_path / "b.wav", 0)
    assert dl2.expected_s == 4 * 3600                       # 0 = ukjent


# ------------------------------------------------- lesbar mens den skrives
def test_readable_with_wave_while_being_written(hls, tmp_path, monkeypatch):
    out = tmp_path / "a.wav"
    gate = Gate(monkeypatch)
    gate.release(0, 1, 2, 3)                      # ffmpeg trenger litt data før første utdata
    dl = nrk.AudioDownload(hls.url, out, 14.0).start()
    try:
        # rett etter start: headeren finnes og er romslig (forventet lengde + 120 s)
        with wave.open(str(out)) as w:
            assert w.getnframes() == int((14.0 + 120) * SR)
        part = dl.wait_for(3.0, timeout=20)
        assert 3.0 <= part < 14.0 and not dl.done

        with wave.open(str(out)) as w:
            assert w.getnframes() > part * SR             # headeren lover mer enn som finnes
            raw = w.readframes(int(part * SR))
        assert len(raw) == int(part * SR) * 2
        audio = np.frombuffer(raw, dtype="<i2")
        assert np.abs(audio).max() > 1000                 # reell lyd, ikke tomme/ufullstendige data

        # appens egen vindusleser tåler en fil som fortsatt skrives
        win = transcribe.read_wav_window(out, 1.0, 3.0)
        assert win.dtype == np.float32 and len(win) == 2 * SR and np.abs(win).max() > 0.03
        past_end = transcribe.read_wav_window(out, part - 1.0, part + 5.0)
        assert 0.9 * SR <= len(past_end) <= 1.1 * SR      # bare det som finnes
        assert len(transcribe.read_wav_window(out, 20.0, 25.0)) == 0

        assert not dl.done
        gate.release_all()
        finish(dl)
    finally:
        gate.release_all()
    with wave.open(str(out)) as w:
        assert w.getnframes() == dl.available_s * SR     # nå rettet
    # innholdet lest underveis er det samme som i den ferdige fila
    assert np.array_equal(np.frombuffer(raw, "<i2")[:2 * SR], read_wav(out)[:2 * SR] * 32768)


def test_available_s_grows_monotonically_and_wait_for_times_out(hls, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    gate.release(0, 1, 2, 3)
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    try:
        first = dl.wait_for(3.0, timeout=20)
        t0 = time.monotonic()
        same = dl.wait_for(first + 100, timeout=0.3)        # mer kommer ikke før biter slippes
        assert time.monotonic() - t0 < 5
        assert same >= first and not dl.done
        gate.release(4, 5, 6)
        gate.release_all()
        end = dl.wait_for(1e9)
        assert end > same and end == dl.available_s and dl.done
    finally:
        gate.release_all()


def test_wait_for_blocks_until_enough_audio_is_available(hls, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    gate.release(0, 1, 2, 3)
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("v", dl.wait_for(9.0)), daemon=True)
    t.start()
    try:
        time.sleep(0.5)
        assert t.is_alive()                                 # 9 s er ikke lastet ned ennå
        gate.release_all()
        t.join(20)
        assert not t.is_alive() and result["v"] >= 9.0
    finally:
        gate.release_all()
        finish(dl)


# ----------------------------------------------------------------- feil
def test_missing_segment_gives_nrk_error_via_wait_for(hls, tmp_path, no_retry_sleep):
    root = tmp_path / "hls"
    shutil.copytree(hls.root, root)
    (root / "lo" / "s3.ts").unlink()
    dl = nrk.AudioDownload((root / "master.m3u8").as_uri(), tmp_path / "a.wav", 14.0).start()
    with pytest.raises(nrk.NrkError) as e:
        dl.wait_for(1e9)
    assert "Nedlasting av lyd feilet" in str(e.value)
    assert "s3.ts" in str(e.value)
    assert dl.done and dl.error == str(e.value)
    with pytest.raises(nrk.NrkError):                        # feilen «henger igjen»
        dl.wait_for(0)
    assert dl.available_s < 14.0 - 4                         # det som kom etter hullet ble ikke med


def test_missing_segment_is_retried_before_giving_up(hls, tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(nrk, "time", SimpleNamespace(sleep=sleeps.append, monotonic=time.monotonic))
    root = tmp_path / "hls"
    shutil.copytree(hls.root, root)
    (root / "lo" / "s2.ts").unlink()
    dl = nrk.AudioDownload((root / "master.m3u8").as_uri(), tmp_path / "a.wav", 14.0).start()
    with pytest.raises(nrk.NrkError):
        dl.wait_for(1e9)
    assert sleeps == [1.0, 2.0, 3.0]                         # 4 forsøk, økende pause


def test_transient_failure_is_retried_and_succeeds(hls, tmp_path, monkeypatch, no_retry_sleep):
    real = stream.fetch
    failed = []

    def flaky(url, timeout=30):
        if url.endswith("lo/s1.ts") and len(failed) < 2:
            failed.append(url)
            raise stream.StreamError("NRK svarte 503")
        return real(url, timeout)

    monkeypatch.setattr(stream, "fetch", flaky)
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    dl.wait_for(1e9)
    assert len(failed) == 2 and dl.error is None
    got, ref = read_wav(tmp_path / "a.wav"), reference_audio(hls)
    n = min(len(got), len(ref))
    assert snr_db(ref[:n], got[:n]) > 40


def test_start_fails_with_norwegian_error_for_unreachable_stream(tmp_path):
    with pytest.raises(nrk.NrkError, match="Kunne ikke lese strømmen fra NRK"):
        nrk.AudioDownload((tmp_path / "finnes-ikke.m3u8").as_uri(), tmp_path / "a.wav").start()
    assert not (tmp_path / "a.wav").exists()


def test_start_fails_for_empty_playlist(tmp_path):
    (tmp_path / "v.m3u8").write_text("#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-ENDLIST\n")
    with pytest.raises(nrk.NrkError, match="tom|Kunne ikke lese"):
        nrk.AudioDownload((tmp_path / "v.m3u8").as_uri(), tmp_path / "a.wav").start()


def test_garbage_segments_give_error(hls, tmp_path, monkeypatch):
    real = stream.fetch
    monkeypatch.setattr(stream, "fetch", lambda url, timeout=30: (
        b"dette er ikke video" * 50 if url.endswith(".ts") else real(url, timeout)))
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    with pytest.raises(nrk.NrkError, match="Nedlasting av lyd feilet"):
        dl.wait_for(1e9)
    assert dl.done


# ----------------------------------------------------------------- stop()
def test_stop_aborts_download(hls, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    gate.release(0, 1, 2, 3)
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    dl.wait_for(3.0, timeout=20)
    assert not dl.done
    dl.stop()
    # selv om resten av bitene nå blir tilgjengelige, skal nedlastingen være avbrutt
    gate.release_all()
    end = time.monotonic() + 20
    while not dl.done:
        assert time.monotonic() < end, "stop() avbrøt ikke nedlastingen"
        time.sleep(0.02)
    assert dl._proc.poll() is not None                        # ffmpeg er avsluttet
    assert dl.available_s < 14.0                              # ikke hele lyden
    with pytest.raises(nrk.NrkError):
        dl.wait_for(0)


def test_stop_before_any_data_does_not_hang(hls, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)                                  # ingenting slippes
    dl = nrk.AudioDownload(hls.url, tmp_path / "a.wav", 14.0).start()
    dl.stop()
    gate.release_all()
    end = time.monotonic() + 20
    while not dl.done:
        assert time.monotonic() < end
        time.sleep(0.02)
    assert dl.available_s < 14.0


def test_stop_after_completion_is_harmless(hls, tmp_path):
    out = tmp_path / "a.wav"
    dl = nrk.AudioDownload(hls.url, out, 14.0).start()
    dl.wait_for(1e9)
    before = out.read_bytes()
    dl.stop()
    dl.stop()
    assert dl.error is None and dl.done
    assert out.read_bytes() == before


# ------------------------------------------------------ download_audio16k
def test_download_audio16k_reports_progress_and_writes_wav(hls, tmp_path):
    seen = []
    out = tmp_path / "a.wav"
    nrk.download_audio16k(hls.url, out, duration_s=14.0, progress_cb=seen.append)
    assert seen and all(0.0 <= x <= 1.0 for x in seen)
    assert seen[-1] == 1.0 or seen[-1] > 0.9
    with wave.open(str(out)) as w:
        assert w.getnframes() / SR == pytest.approx(14.0, abs=0.1)
    ref = reference_audio(hls)
    got = read_wav(out)
    n = min(len(ref), len(got))
    assert snr_db(ref[:n], got[:n]) > 40


def test_download_audio16k_without_duration_or_callback(hls, tmp_path):
    nrk.download_audio16k(hls.url, tmp_path / "a.wav")
    assert (tmp_path / "a.wav").stat().st_size > HEADER_BYTES + 14 * SR


def test_download_audio16k_raises_on_failure(hls, tmp_path, no_retry_sleep):
    root = tmp_path / "hls"
    shutil.copytree(hls.root, root)
    (root / "lo" / "s5.ts").unlink()
    with pytest.raises(nrk.NrkError, match="Nedlasting av lyd feilet"):
        nrk.download_audio16k((root / "master.m3u8").as_uri(), tmp_path / "a.wav", duration_s=14.0)
