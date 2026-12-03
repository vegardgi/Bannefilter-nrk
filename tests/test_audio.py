import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app import audio

SR = 48000


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], check=True)


def probe(path, stream="a:0"):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
         "stream=codec_name,sample_rate,channels,duration:stream_tags=language:format=duration",
         "-of", "json", str(path)], capture_output=True, check=True).stdout
    j = json.loads(out)
    return j["streams"][0], float(j["format"]["duration"])


def decode(path, ss=None, t=None, ac=1):
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if ss is not None:
        cmd += ["-ss", str(ss)]
    if t is not None:
        cmd += ["-t", str(t)]
    cmd += ["-i", str(path), "-vn", "-ac", str(ac), "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype="<f4")


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def seg(x, a, b):
    return x[int(a * SR):int(b * SR)]


def peak_freq(x):
    w = np.hanning(len(x))
    sp = np.abs(np.fft.rfft(x * w))
    return np.argmax(sp) * SR / len(x)


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    mp4 = d / "src.mp4"
    # 6 s testsrc + stereo rosa støy (bredbånd, stasjonær) i AAC
    ff("-f", "lavfi", "-i", "testsrc=d=6:s=160x120:r=15",
       "-f", "lavfi", "-i", "anoisesrc=d=6:c=pink:r=48000:a=0.25:seed=7",
       "-filter_complex", "[1:a]pan=stereo|c0=c0|c1=c0[a]", "-map", "0:v", "-map", "[a]",
       "-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
       "-shortest", mp4)
    return mp4


def build(media, tmp_path, hits, name="out.m4a"):
    out = tmp_path / name
    audio.build_censored_audio(media, out, hits)
    return out


def test_silence_ducks_to_minus_30_db_and_preserves_format(media, tmp_path):
    out = build(media, tmp_path, [dict(start=3.0, end=3.4, replacement="silence", recording_path=None)])
    s_in, d_in = probe(media)
    s_out, d_out = probe(out)
    assert s_out["codec_name"] == "aac"
    assert s_out["sample_rate"] == s_in["sample_rate"]
    assert s_out["channels"] == s_in["channels"] == 2
    assert abs(d_out - d_in) < 0.05
    a, b = decode(media), decode(out)
    assert abs(len(a) - len(b)) < 2048
    hole = db(rms(seg(b, 3.0, 3.4))) - db(rms(seg(a, 3.0, 3.4)))
    assert -32.5 < hole < -27.5
    # utenfor hullet er lyden uendret (AAC-kvantisering gir små avvik)
    for lo, hi in [(0.3, 2.5), (3.7, 5.7)]:
        assert abs(db(rms(seg(b, lo, hi))) - db(rms(seg(a, lo, hi)))) < 0.7
    # den smale marginen (25 ms) er dempet, men ordene rundt er urørt
    assert db(rms(seg(b, 2.978, 2.998))) - db(rms(seg(a, 2.978, 2.998))) < -20
    assert abs(db(rms(seg(b, 2.85, 2.955))) - db(rms(seg(a, 2.85, 2.955)))) < 0.7
    assert abs(db(rms(seg(b, 3.445, 3.6))) - db(rms(seg(a, 3.445, 3.6)))) < 0.7


def test_beep_is_1khz_and_level_matched(media, tmp_path):
    out = build(media, tmp_path, [dict(start=3.0, end=3.5, replacement="beep", recording_path=None)])
    a, b = decode(media), decode(out)
    hole = seg(b, 3.0, 3.5)
    assert abs(peak_freq(hole) - 1000) < 15
    # ca. 6 dB under omkringliggende nivå
    diff = db(rms(hole)) - db(rms(np.concatenate([seg(a, 2.0, 2.9), seg(a, 3.6, 4.5)])))
    assert -8.5 < diff < -3.5
    # pipet dekker hullet, ikke langt utenfor
    assert db(rms(seg(b, 3.3, 3.4))) > db(rms(seg(b, 3.0, 3.5))) - 3
    # ikke clipping
    assert np.max(np.abs(b)) < 1.0


def test_beep_lasts_about_as_long_as_the_word(media, tmp_path):
    """Pipet skal følge ordet – ikke dempemarginen (80 ms) på hver side."""
    out = build(media, tmp_path, [dict(start=3.0, end=3.4, replacement="beep", recording_path=None)])
    b = decode(out)
    def tone(lo, hi):  # andel energi rundt 1 kHz
        x = seg(b, lo, hi)
        f = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        hz = np.fft.rfftfreq(len(x), 1 / 48000)
        return f[(hz > 950) & (hz < 1050)].sum() / (f.sum() + 1e-12)
    assert tone(3.05, 3.35) > 0.8                       # pip mens ordet varer
    assert tone(2.93, 2.99) < 0.2 and tone(3.41, 3.47) < 0.2   # ikke i marginene
    # men den smale marginen er fortsatt dempet
    a = decode(media)
    assert db(rms(seg(b, 2.978, 2.998))) - db(rms(seg(a, 2.978, 2.998))) < -20


def test_very_short_word_gets_minimum_beep(media, tmp_path):
    out = build(media, tmp_path, [dict(start=3.0, end=3.02, replacement="beep", recording_path=None)])
    b = decode(out)
    assert abs(peak_freq(seg(b, 2.97, 3.05)) - 1000) < 30   # ca. 120 ms, sentrert på ordet


def test_recording_is_squeezed_to_the_word_and_never_extends_duck(media, tmp_path):
    """Et opptak lengre enn ordet presses til ordets lengde (samme tonehøyde) og
    legges nøyaktig over ordet; lyden før og etter ordet er urørt."""
    rec = tmp_path / "rec.wav"
    ff("-f", "lavfi", "-i", "sine=f=600:d=0.6:r=48000", "-af", "volume=0.5", "-ac", "1", rec)
    hit = dict(start=3.0, end=3.25, replacement="recording", recording_path=rec)
    out = build(media, tmp_path, [hit])
    a, b = decode(media), decode(out)
    assert abs(peak_freq(seg(b, 3.03, 3.22)) - 600) < 25          # tonehøyden bevart
    # urørt rett utenfor margin + fade
    assert abs(db(rms(seg(b, 2.85, 2.955))) - db(rms(seg(a, 2.85, 2.955)))) < 0.7
    assert abs(db(rms(seg(b, 3.295, 3.5))) - db(rms(seg(a, 3.295, 3.5)))) < 0.7


def test_short_recording_is_stretched_to_the_word(media, tmp_path):
    rec = tmp_path / "rec.wav"
    ff("-f", "lavfi", "-i", "sine=f=600:d=0.15:r=48000", "-af", "volume=0.5", "-ac", "1", rec)
    out = build(media, tmp_path, [dict(start=3.0, end=3.5, replacement="recording", recording_path=rec)])
    b = decode(out)
    for lo in (3.05, 3.2, 3.38):                                   # tonen fyller hele ordet
        assert abs(peak_freq(seg(b, lo, lo + 0.08)) - 600) < 40


def test_fit_length_exact_and_pitch_preserved():
    sr = 48000
    t = np.arange(int(0.8 * sr)) / sr
    x = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    for n in (int(0.3 * sr), int(0.8 * sr), int(1.4 * sr)):
        y = audio.fit_length(x, sr, n)
        assert len(y) == n
        f = np.abs(np.fft.rfft(y * np.hanning(n)))
        assert abs(np.argmax(f) * sr / n - 440) < 10

def test_close_hits_merge_and_many_hits(media, tmp_path):
    hits = [dict(start=1.0, end=1.2, replacement="silence"),
            dict(start=1.22, end=1.4, replacement="silence"),  # nesten inntil: slås sammen
            dict(start=2.0, end=2.2, replacement="silence"),
            dict(start=2.3, end=2.5, replacement="silence"),   # 100 ms mellom: ordet mellom beholdes
            dict(start=4.0, end=4.3, replacement="beep")]
    out = build(media, tmp_path, hits)
    a, b = decode(media), decode(out)
    assert db(rms(seg(b, 1.195, 1.225))) - db(rms(seg(a, 1.195, 1.225))) < -25
    assert abs(db(rms(seg(b, 2.243, 2.257))) - db(rms(seg(a, 2.243, 2.257)))) < 1.5
    assert abs(peak_freq(seg(b, 4.0, 4.3)) - 1000) < 20


def test_no_hits_roundtrip(media, tmp_path):
    out = build(media, tmp_path, [])
    a, b = decode(media), decode(out)
    assert abs(db(rms(a)) - db(rms(b))) < 0.5
    assert abs(len(a) - len(b)) < 2048


def test_mux_copies_video_and_sets_language(media, tmp_path):
    aud = build(media, tmp_path, [dict(start=3.0, end=3.4, replacement="beep")])
    out = tmp_path / "out.mp4"
    audio.mux(media, aud, out)

    def vmd5(p):
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(p), "-map", "0:v:0",
                            "-c", "copy", "-f", "md5", "-"], capture_output=True, check=True)
        return r.stdout.strip()

    assert vmd5(out) == vmd5(media)
    v, dur = probe(out, "v:0")
    assert v["codec_name"] == "h264"
    a, _ = probe(out, "a:0")
    assert a["codec_name"] == "aac"
    assert a.get("tags", {}).get("language") == "nor"
    _, dur_in = probe(media)
    assert abs(dur - dur_in) < 0.1
    # ingen A/V-drift: lyd- og videolengde innenfor ett par rammer
    _, _ = probe(out)
    vd = float(v["duration"])
    ad = float(a["duration"])
    assert abs(vd - ad) < 0.1
    # faststart: moov før mdat
    raw = out.read_bytes()
    assert raw.find(b"moov") < raw.find(b"mdat")


def make_speechlike(path, lead=1.0, tone=0.5, tail=1.0, codec="libopus", ext_args=()):
    ff("-f", "lavfi", "-i", f"anullsrc=r=48000:cl=mono", "-f", "lavfi", "-i",
       f"sine=f=300:d={tone}:r=48000", "-filter_complex",
       f"[0:a]atrim=0:{lead}[l];[0:a]atrim=0:{tail}[t];[1:a]volume=0.05[s];[l][s][t]concat=n=3:v=0:a=1[o]",
       "-map", "[o]", "-c:a", codec, *ext_args, path)


@pytest.mark.parametrize("name,codec", [("r.webm", "libopus"), ("r.mp4", "aac")])
def test_trim_recording(tmp_path, name, codec):
    src = tmp_path / name
    make_speechlike(src, codec=codec)
    out = tmp_path / "t.wav"
    dur = audio.trim_recording(src, out)
    assert 0.5 < dur < 0.75
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 1, 2)
        assert abs(w.getnframes() / 48000 - dur) < 1e-6
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32768.0
    assert 0.85 < np.max(np.abs(x)) < 0.92  # normalisert ca. -1 dBFS


def test_trim_silent_recording_raises(tmp_path):
    src = tmp_path / "s.webm"
    ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "1", "-c:a", "libopus", src)
    with pytest.raises(audio.AudioError):
        audio.trim_recording(src, tmp_path / "t.wav")


def read_wav(p):
    with wave.open(str(p)) as w:
        return w.getframerate(), w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0


def test_render_preview(media, tmp_path):
    hit = dict(start=3.0, end=3.4, replacement="beep", recording_path=None)
    o, c = tmp_path / "o.wav", tmp_path / "c.wav"
    audio.render_preview(media, hit, o, censored=False, pad_s=1.5)
    audio.render_preview(media, hit, c, censored=True, pad_s=1.5)
    sr, ch, xo = read_wav(o)
    _, _, xc = read_wav(c)
    assert sr == SR and ch == 2
    expect = (0.4 + 3.0) * SR * ch
    assert abs(len(xo) - expect) < SR * ch * 0.05 and len(xo) == len(xc)
    mo, mc = xo.reshape(-1, ch).mean(axis=1), xc.reshape(-1, ch).mean(axis=1)
    hole = slice(int(1.5 * SR), int(1.9 * SR))
    assert abs(peak_freq(mc[hole]) - 1000) < 20
    assert abs(peak_freq(mo[hole]) - 1000) > 50
    # utenfor hullet er de like
    assert np.allclose(mo[: int(1.2 * SR)], mc[: int(1.2 * SR)], atol=1e-4)
    # hullet er ikke sammenfallende
    assert rms(mo[hole] - mc[hole]) > 0.01
