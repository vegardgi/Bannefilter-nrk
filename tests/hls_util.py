"""Delte hjelpere for tester som trenger en ekte (liten) HLS-strøm laget med ffmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TS_CLOCK = 90000
SR = 48000
DURATION_S = 14          # 7 biter à 2 s
N_SEGMENTS = 7

# Tonal «tale»: to frekvenssvingende toner med amplitudemodulasjon (ulik i L/R). Tonal og
# entydig i tid, så AAC-feilen blir liten og tidsforskyvning kan måles med krysskorrelasjon.
AUDIO_EXPR = (
    "aevalsrc="
    "0.3*sin(2*PI*(300*t+40*sin(2*PI*0.5*t)))*(0.6+0.4*sin(2*PI*1.3*t))"
    "|0.25*sin(2*PI*(450*t+30*sin(2*PI*0.4*t)))*(0.6+0.4*sin(2*PI*0.9*t))"
    f":s={SR}:d={DURATION_S}"
)


def _ffmpeg(*args) -> None:
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))


def _make_variant(out_dir: Path, size: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration={DURATION_S}",
            "-f", "lavfi", "-i", AUDIO_EXPR,
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-f", "hls", "-hls_time", "2", "-hls_segment_type", "mpegts",
            "-hls_playlist_type", "vod",
            "-hls_segment_filename", out_dir / "s%d.ts", out_dir / "v.m3u8")


def build_hls(root: Path) -> SimpleNamespace:
    """Lager master + to varianter. Variant 0 (lo) står først i masteren, variant 1 (hi) sist,
    slik at sortering etter båndbredde kan testes. Masteren har SUBTITLES-referanse."""
    root = Path(root)
    _make_variant(root / "lo", "160x90")
    _make_variant(root / "hi", "320x180")
    (root / "master.m3u8").write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n"
        '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="Norsk",LANGUAGE="nb",URI="subs.m3u8"\n'
        '#EXT-X-STREAM-INF:BANDWIDTH=300000,RESOLUTION=160x90,'
        'CODECS="avc1.42c00d,mp4a.40.2",SUBTITLES="subs"\nlo/v.m3u8\n'
        '#EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=320x180,'
        'CODECS="avc1.42c01e,mp4a.40.2",SUBTITLES="subs"\nhi/v.m3u8\n')
    segs = {n: [(root / d / f"s{i}.ts").read_bytes() for i in range(N_SEGMENTS)]
            for n, d in ((0, "lo"), (1, "hi"))}
    return SimpleNamespace(root=root, master=root / "master.m3u8",
                           url=(root / "master.m3u8").as_uri(), segs=segs,
                           n_segments=N_SEGMENTS, base=audio_pts(segs[1][0])[0] / TS_CLOCK)


def packets(ts: bytes, stream: str) -> list[dict]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
                        "packet=pts,dts,size", "-of", "json", "-i", "pipe:0"],
                       input=ts, capture_output=True, check=True)
    return json.loads(r.stdout).get("packets", [])


def audio_pts(ts: bytes) -> list[int]:
    return [int(p["pts"]) for p in packets(ts, "a:0")]


def video_ts(ts: bytes) -> list[tuple[int, int]]:
    return [(int(p["pts"]), int(p["dts"])) for p in packets(ts, "v:0")]


def decode_audio(ts: bytes) -> np.ndarray:
    """MPEG-TS -> (n, 2) float32 ved 48 kHz."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "mpegts", "-i", "pipe:0",
                        "-map", "0:a:0", "-f", "f32le", "-ar", str(SR), "-ac", "2", "pipe:1"],
                       input=ts, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype="<f4").reshape(-1, 2).copy()


def snr_db(ref: np.ndarray, x: np.ndarray) -> float:
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    sig = float(np.mean(ref ** 2))
    err = float(np.mean((x - ref) ** 2))
    return 10 * np.log10(max(sig, 1e-20) / max(err, 1e-20))


def peak_freq(x: np.ndarray, sr: int = SR) -> float:
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w))
    return float(np.argmax(spec) * sr / len(x))


def mag_at(x: np.ndarray, f: float, sr: int = SR) -> float:
    """Amplitude (ca.) til frekvenskomponenten f i x."""
    t = np.arange(len(x)) / sr
    return float(abs(np.sum(x * np.exp(-2j * np.pi * f * t))) * 2 / len(x))


def best_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 2500) -> int:
    """Forsinkelsen (samples) som gjør at a[n] best matcher b[n - lag]; 0 = ingen forskyvning."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lags = np.arange(-max_lag, max_lag + 1)
    return int(lags[np.argmax(c[lags % n])])
