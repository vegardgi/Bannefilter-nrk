"""Enhetstester for app.stream: HLS-parsing, sensurplan og sensurering av enkeltbiter.

Ingen nettverk: `file://`-URL-er mot en liten syntetisk HLS-strøm (se hls_util.py)."""

from __future__ import annotations

import subprocess
import wave

import numpy as np
import pytest

from app import stream
from app.stream import CensorPlan, Source, StreamError, censor_segment, _adts_frames
from hls_util import (N_SEGMENTS, SR, TS_CLOCK, audio_pts, best_lag, decode_audio, mag_at,
                      peak_freq, snr_db, video_ts)


# ------------------------------------------------------------------ Source
def write(path, text):
    path.write_text(text)
    return path.as_uri()


def test_source_parses_master_variants_and_lowest(hls):
    src = Source(hls.url)
    assert [v.bandwidth for v in src.variants] == [300000, 900000]
    assert [v.height for v in src.variants] == [90, 180]
    assert src.variants[0].url == (hls.root / "lo" / "v.m3u8").as_uri()
    assert src.lowest() == 0


def test_source_lowest_is_by_bandwidth_not_position(tmp_path):
    for n in "abc":
        (tmp_path / f"{n}.m3u8").write_text("#EXTM3U\n#EXTINF:2.0,\nx.ts\n")
    master = write(tmp_path / "m.m3u8",
                   "#EXTM3U\n"
                   "#EXT-X-STREAM-INF:BANDWIDTH=2000,RESOLUTION=640x360\na.m3u8\n"
                   "#EXT-X-STREAM-INF:BANDWIDTH=500,RESOLUTION=320x180\nb.m3u8\n"
                   "#EXT-X-STREAM-INF:BANDWIDTH=4000,RESOLUTION=1280x720\nc.m3u8\n")
    src = Source(master)
    assert src.lowest() == 1
    # Utgående master sorteres synkende på båndbredde, men indeksene (vN) følger kildens rekkefølge.
    out = src.master_playlist().splitlines()
    uris = [l for l in out if not l.startswith("#")]
    assert uris == ["v2.m3u8", "v0.m3u8", "v1.m3u8"]
    assert out[0] == "#EXTM3U"


def test_source_strips_subtitles_from_stream_inf(hls):
    out = Source(hls.url).master_playlist()
    assert "SUBTITLES" not in out and "subs" not in out and "EXT-X-MEDIA" not in out
    inf = [l for l in out.splitlines() if l.startswith("#EXT-X-STREAM-INF")]
    assert len(inf) == 2
    for l in inf:
        assert "BANDWIDTH=" in l and "RESOLUTION=" in l and 'CODECS="' in l
        assert ",," not in l and not l.endswith(",") and ":," not in l
    # Relative URI-er, høyeste kvalitet først
    uris = [l for l in out.splitlines() if l and not l.startswith("#")]
    assert uris == ["v1.m3u8", "v0.m3u8"]


@pytest.mark.parametrize("attrs", [
    'BANDWIDTH=1,SUBTITLES="s",RESOLUTION=2x2',
    'BANDWIDTH=1,RESOLUTION=2x2,SUBTITLES="s"',
    'SUBTITLES="s",BANDWIDTH=1,RESOLUTION=2x2',
])
def test_subtitles_removed_cleanly(tmp_path, attrs):
    (tmp_path / "v.m3u8").write_text("#EXTM3U\n#EXTINF:2.0,\nx.ts\n")
    src = Source(write(tmp_path / "m.m3u8", f"#EXTM3U\n#EXT-X-STREAM-INF:{attrs}\nv.m3u8\n"))
    line = src.master_playlist().splitlines()[3]
    assert "SUBTITLES" not in line
    assert line.startswith("#EXT-X-STREAM-INF:BANDWIDTH=")


def test_source_rejects_garbage(tmp_path):
    with pytest.raises(StreamError):
        Source(write(tmp_path / "x.m3u8", "<html>nei</html>"))
    with pytest.raises(StreamError):  # ingen varianter
        Source(write(tmp_path / "y.m3u8", "#EXTM3U\n#EXT-X-VERSION:3\n"))
    with pytest.raises(StreamError):  # kan ikke hentes
        Source((tmp_path / "finnes-ikke.m3u8").as_uri())


def test_source_parses_media_playlist(hls):
    src = Source(hls.url)
    v = src.variant(1)
    assert len(v.segments) == N_SEGMENTS
    assert [round(s, 3) for _, s, _ in v.segments] == [2.0 * i for i in range(N_SEGMENTS)]
    assert all(abs(d - 2.0) < 1e-6 for _, _, d in v.segments)
    assert v.segments[3][0] == (hls.root / "hi" / "s3.ts").as_uri()
    assert "#EXT-X-TARGETDURATION:2" in v.header
    with pytest.raises(StreamError):
        src.variant(2)
    with pytest.raises(StreamError):
        src.variant(-1)


def test_media_playlist_output(hls):
    src = Source(hls.url)
    lines = src.media_playlist(0).splitlines()
    assert lines[0] == "#EXTM3U" and lines[-1] == "#EXT-X-ENDLIST"
    assert lines.count("#EXT-X-MEDIA-SEQUENCE:0") == 1
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in lines
    assert [l for l in lines if l.endswith(".ts")] == [f"v0/{i}.ts" for i in range(N_SEGMENTS)]
    assert sum(l.startswith("#EXTINF:2.000,") for l in lines) == N_SEGMENTS


def test_media_playlist_adds_vod_and_resets_sequence(tmp_path):
    (tmp_path / "v.m3u8").write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:5\n#EXT-X-MEDIA-SEQUENCE:42\n"
        "#EXTINF:4.8,\na/b/one.ts\n#EXTINF:3.1,\nhttp://x.example/two.ts\n#EXT-X-ENDLIST\n")
    src = Source(write(tmp_path / "m.m3u8",
                       "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nv.m3u8\n"))
    v = src.variant(0)
    assert v.segments[0][0] == (tmp_path / "a/b/one.ts").as_uri()
    assert v.segments[1][0] == "http://x.example/two.ts"          # absolutte URL-er beholdes
    assert [round(s, 2) for _, s, _ in v.segments] == [0.0, 4.8]
    text = src.media_playlist(0)
    assert "MEDIA-SEQUENCE:42" not in text and "MEDIA-SEQUENCE:0" in text
    assert "#EXT-X-PLAYLIST-TYPE:EVENT" in text
    assert "#EXT-X-TARGETDURATION:5" in text
    assert text.count("#EXT-X-ENDLIST") == 1 and text.rstrip().endswith("#EXT-X-ENDLIST")
    assert "#EXTINF:4.800," in text and "#EXTINF:3.100," in text


def test_audio_base_is_first_audio_pts(hls):
    src = Source(hls.url)
    assert src.audio_base(1) == pytest.approx(hls.base)
    assert src.audio_base(0, b"ignored, cached") == pytest.approx(hls.base)


# ------------------------------------------------------------------ CensorPlan
def test_plan_touches_basic_interval():
    plan = CensorPlan([{"start": 10.0, "end": 10.5, "replacement": "beep"}], "v")
    extra = (stream.MARGIN_MS + stream.FADE_MS) / 1000 + 0.02       # 0,13 s
    assert plan.touches(10.0, 10.2)
    assert plan.touches(8.0, 10.0 - extra + 0.01)                   # akkurat innenfor marginen
    assert not plan.touches(8.0, 10.0 - extra - 0.01)
    assert plan.touches(10.5 + extra - 0.01, 12.0)
    assert not plan.touches(10.5 + extra + 0.01, 12.0)
    assert not plan.touches(0.0, 5.0)


def test_plan_ignores_hits_without_end_and_empty_plan():
    plan = CensorPlan([{"start": 1.0, "end": None, "replacement": "beep"}], "v")
    assert plan.hits == [] and not plan.touches(0, 100)
    assert not CensorPlan([], "v").touches(0, 100)


def test_plan_hits_near():
    hits = [{"start": 1.0, "end": 1.4}, {"start": 20.0, "end": 20.4}]
    plan = CensorPlan(hits, "v")
    assert plan.hits_near(0, 2) == [hits[0]]
    assert plan.hits_near(19, 21) == [hits[1]]
    assert plan.hits_near(5, 15) == []
    assert plan.hits_near(0, 100) == hits


def write_wav(path, seconds, hz=2000.0, sr=48000):
    t = np.arange(int(seconds * sr)) / sr
    pcm = (np.sin(2 * np.pi * hz * t) * 0.5 * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def test_plan_touches_extended_for_recording(tmp_path):
    rec = write_wav(tmp_path / "rec.wav", 2.0)
    hit = {"start": 10.0, "end": 10.5, "replacement": "recording", "recording_path": str(rec)}
    plan = CensorPlan([hit], "v")
    # opptaket sentreres på ordet og er 2 s langt: ±1 s + fade + slakk rundt senter (10,25)
    lo, hi = 10.0 - (1.0 + 0.030 + 0.05), 10.5 + (1.0 + 0.030 + 0.05)
    assert plan.touches(lo + 0.01, lo + 0.02) and not plan.touches(lo - 0.5, lo - 0.01)
    assert plan.touches(hi - 0.02, hi - 0.01) and not plan.touches(hi + 0.01, hi + 0.5)
    # samme treff som pip har bare ~0,13 s slakk
    beep = CensorPlan([{**hit, "replacement": "beep"}], "v")
    assert not beep.touches(9.0, 9.5) and plan.touches(9.0, 9.5)


def test_plan_recording_missing_file_falls_back_to_default_margin(tmp_path):
    hit = {"start": 10.0, "end": 10.5, "replacement": "recording",
           "recording_path": str(tmp_path / "finnes-ikke.wav")}
    plan = CensorPlan([hit], "v")
    assert not plan.touches(8.0, 9.5)
    assert plan.touches(8.0, 10.0)


# ------------------------------------------------------------------ _adts_frames
def adts(n_total: int, fill: int = 0x55) -> bytes:
    """Minimal ADTS-ramme på n_total byte (7 byte header, 44,1 kHz, stereo)."""
    h = bytes([0xFF, 0xF1, 0x50 | 0, 0x80 | ((n_total >> 11) & 3), (n_total >> 3) & 0xFF,
               ((n_total & 7) << 5) | 0x1F, 0xFC])
    return h + bytes([fill]) * (n_total - 7)


def test_adts_frames_splits_on_declared_length():
    frames = [adts(7), adts(20, 1), adts(300, 2), adts(2047, 3)]
    out = _adts_frames(b"".join(frames))
    assert out == frames


def test_adts_frames_empty_and_trailing_garbage():
    assert _adts_frames(b"") == []
    assert _adts_frames(adts(30) + b"\x00\x01\x02") == [adts(30)]   # < 7 byte hale ignoreres


@pytest.mark.parametrize("bad", [b"\x00" * 10, b"\xff\x00" + b"\x00" * 10, adts(20) + b"\x12" * 9])
def test_adts_frames_rejects_bad_sync(bad):
    with pytest.raises(StreamError):
        _adts_frames(bad)


def test_adts_frames_on_real_encoder_output():
    import subprocess
    x = (np.sin(2 * np.pi * 440 * np.arange(SR) / SR) * 0.3).astype("<f4")
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                          "-i", "pipe:0", "-c:a", "aac", "-b:a", "96k", "-f", "adts", "pipe:1"],
                         input=x.tobytes(), capture_output=True, check=True).stdout
    frames = _adts_frames(enc)
    assert b"".join(frames) == enc
    assert abs(len(frames) - SR / 1024) <= 3            # 1024 samples per ramme


# ------------------------------------------------------------------ LRU
def test_lru_evicts_oldest_but_keeps_one():
    c = stream._LRU(10)
    c.put("a", b"1234")
    c.put("b", b"5678")
    assert c.get("a") == b"1234"          # a blir «nylig brukt»
    c.put("c", b"9999")
    assert c.get("b") is None and c.get("a") and c.get("c")
    c.put("big", b"x" * 100)               # større enn grensen: den ene beholdes
    assert c.get("big") and c.get("a") is None
    c.clear()
    assert c.get("big") is None


# ------------------------------------------------------------------ censor_segment
def test_measurement_helpers_detect_shift_and_noise():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(20000).astype(np.float32)
    assert best_lag(x[100:15100], x[100:15100]) == 0
    assert best_lag(x[103:15103], x[100:15100]) == -3         # a[n] = b[n+3] = b[n-lag]
    assert best_lag(x[97:15097], x[100:15100]) == 3
    assert 39 < snr_db(x, x + 0.01 * x.std() * rng.standard_normal(20000)) < 41


class Case:
    def __init__(self, seg, hits):
        self.seg, self.hits = seg, hits


CASES = {
    "mid": Case(2, [{"start": 5.0, "end": 5.4, "replacement": "beep"}]),
    "near_end": Case(2, [{"start": 5.6, "end": 5.8, "replacement": "beep"}]),
    "near_start": Case(2, [{"start": 4.2, "end": 4.4, "replacement": "beep"}]),
    "first": Case(0, [{"start": 0.5, "end": 0.7, "replacement": "beep"}]),
    "last": Case(N_SEGMENTS - 1, [{"start": 12.5, "end": 12.8, "replacement": "beep"}]),
    "silence": Case(2, [{"start": 5.0, "end": 5.4, "replacement": "silence"}]),
}


def window(hls, i, n=1):
    lo, hi = max(0, i - 1), min(N_SEGMENTS, i + 2)
    return hls.segs[n][lo:hi], i - lo


@pytest.fixture(scope="module")
def censored(hls):
    cache = {}

    def get(name):
        if name not in cache:
            c = CASES[name]
            segs, idx = window(hls, c.seg)
            cache[name] = censor_segment(segs, idx, CensorPlan(c.hits, "t"), hls.base)
        return cache[name]
    return get


def seg_t0(hls, i, n=1):
    """Programtid (s) for første lydsample i original bit i."""
    return audio_pts(hls.segs[n][i])[0] / TS_CLOCK - hls.base


def region(hls, audio, i, t0, t1):
    a = int(round((t0 - seg_t0(hls, i)) * SR))
    b = int(round((t1 - seg_t0(hls, i)) * SR))
    assert 0 <= a < b <= len(audio), (a, b, len(audio))
    return audio[a:b]


@pytest.mark.parametrize("name", list(CASES))
def test_censored_segment_has_identical_pts(hls, censored, name):
    i = CASES[name].seg
    orig, new = hls.segs[1][i], censored(name)
    assert new != orig
    assert audio_pts(new) == audio_pts(orig)               # samme antall lydpakker, samme PTS
    assert video_ts(new) == video_ts(orig)                 # video urørt (PTS og DTS)
    assert len(audio_pts(new)) > 80


@pytest.mark.parametrize("name", ["mid", "first", "last", "silence"])
def test_censored_segment_video_is_untouched(hls, censored, name):
    from hls_util import packets
    i = CASES[name].seg
    assert [p["size"] for p in packets(censored(name), "v:0")] == \
           [p["size"] for p in packets(hls.segs[1][i], "v:0")]


@pytest.mark.parametrize("name", ["mid", "near_end", "near_start", "first", "last"])
def test_censored_segment_has_zero_time_shift(hls, censored, name):
    c = CASES[name]
    i = c.seg
    ref, new = decode_audio(hls.segs[1][i]), decode_audio(censored(name))
    assert len(new) == len(ref)
    hs, he = c.hits[0]["start"], c.hits[0]["end"]
    t_lo, t_hi = seg_t0(hls, i), seg_t0(hls, i) + len(ref) / SR
    # to rene utsnitt (ikke nær treffet): før og etter, hvert maks 0,5 s
    spans = []
    if hs - 0.3 - t_lo > 0.3:
        spans.append((max(t_lo + 0.05, hs - 0.8), hs - 0.3))
    if t_hi - (he + 0.3) > 0.3:
        spans.append((he + 0.3, min(t_hi - 0.05, he + 0.8)))
    assert spans
    for a, b in spans:
        x, y = region(hls, new, i, a, b), region(hls, ref, i, a, b)
        for ch in (0, 1):
            assert best_lag(x[:, ch], y[:, ch]) == 0
        assert snr_db(y, x) > 40


@pytest.mark.parametrize("name", ["near_end", "mid"])
def test_censored_segment_joins_next_original_seamlessly(hls, censored, name):
    i = CASES[name].seg
    new, orig, nxt = censored(name), hls.segs[1][i], hls.segs[1][i + 1]
    got, want = decode_audio(new + nxt), decode_audio(orig + nxt)
    assert len(got) == len(want)
    b = len(decode_audio(orig))                              # grensen mellom bit i og i+1
    for a, z in ((b, b + 480), (b + 480, b + 4800), (b + 4800, b + 24000), (b - 240, b + 240)):
        assert snr_db(want[a:z], got[a:z]) > 40, (a - b, z - b)


@pytest.mark.parametrize("name", ["near_start", "mid"])
def test_censored_segment_joins_previous_original_seamlessly(hls, censored, name):
    i = CASES[name].seg
    new, orig, prev = censored(name), hls.segs[1][i], hls.segs[1][i - 1]
    got, want = decode_audio(prev + new), decode_audio(prev + orig)
    assert len(got) == len(want)
    b = len(decode_audio(prev))
    for a, z in ((b - 24000, b - 4800), (b - 4800, b - 480), (b - 480, b), (b - 240, b + 240)):
        assert snr_db(want[a:z], got[a:z]) > 40, (a - b, z - b)


def test_censored_segment_beep_at_hit(hls, censored):
    i, hit = CASES["mid"].seg, CASES["mid"].hits[0]
    ref, new = decode_audio(hls.segs[1][i]), decode_audio(censored("mid"))
    a, b = hit["start"] + 0.05, hit["end"] - 0.05
    x, y = region(hls, new, i, a, b), region(hls, ref, i, a, b)
    for ch in (0, 1):
        assert abs(peak_freq(x[:, ch]) - 1000) < 40          # pip ved 1 kHz
        assert peak_freq(y[:, ch]) < 700                      # originalen er lavfrekvent «tale»
        assert mag_at(x[:, ch], 1000) > 0.02                  # tydelig hørbart
        assert mag_at(x[:, ch], 1000) > 100 * mag_at(y[:, ch], 1000)
    # bak pipen er originalen dempet kraftig
    assert snr_db(y, x) < 3                                   # helt annen lyd i hullet


def test_censored_segment_silence_ducks(hls, censored):
    i, hit = CASES["silence"].seg, CASES["silence"].hits[0]
    ref, new = decode_audio(hls.segs[1][i]), decode_audio(censored("silence"))
    a, b = hit["start"] + 0.06, hit["end"] - 0.06
    x, y = region(hls, new, i, a, b), region(hls, ref, i, a, b)
    rms = lambda s: float(np.sqrt(np.mean(s ** 2)))
    assert rms(x) < rms(y) * 10 ** (-25 / 20)                 # ca. -30 dB
    assert mag_at(x[:, 0], 1000) < 0.002                      # ingen pip


def test_censored_segment_recording_replacement(hls, tmp_path):
    rec = write_wav(tmp_path / "rec.wav", 0.5, hz=2000.0)
    hit = {"start": 5.0, "end": 5.2, "replacement": "recording", "recording_path": str(rec)}
    plan = CensorPlan([hit], "t")
    assert plan.touches(4.0, 6.0) and not plan.touches(2.0, 4.0) and not plan.touches(6.0, 8.0)
    segs, idx = window(hls, 2)
    cache = {}                                                # opptaket leses og caches
    out = censor_segment(segs, idx, plan, hls.base, cache)
    assert str(rec) in cache and len(cache[str(rec)]) == 24000
    assert audio_pts(out) == audio_pts(hls.segs[1][2])
    y = region(hls, decode_audio(out), 2, 4.95, 5.25)         # opptaket sentreres på 5,1 s
    assert abs(peak_freq(y[:, 0]) - 2000) < 40


def test_censored_segment_crossing_boundary_beeps_on_both_sides(hls):
    hit = {"start": 5.9, "end": 6.2, "replacement": "beep"}
    plan = CensorPlan([hit], "t")
    assert plan.touches(4.0, 6.0) and plan.touches(6.0, 8.0) and not plan.touches(8.0, 10.0)
    outs = {}
    for i in (2, 3):
        segs, idx = window(hls, i)
        outs[i] = censor_segment(segs, idx, plan, hls.base)
        assert audio_pts(outs[i]) == audio_pts(hls.segs[1][i])
    end2 = seg_t0(hls, 2) + len(decode_audio(hls.segs[1][2])) / SR
    a2 = region(hls, decode_audio(outs[2]), 2, 5.93, end2 - 0.005)
    b3 = region(hls, decode_audio(outs[3]), 3, seg_t0(hls, 3) + 0.005, 6.17)
    assert abs(peak_freq(a2[:, 0]) - 1000) < 60
    assert abs(peak_freq(b3[:, 0]) - 1000) < 60
    # beep-amplituden er lik på begge sider av grensen (samme nivåmåling)
    assert mag_at(a2[:, 0], 1000) == pytest.approx(mag_at(b3[:, 0], 1000), rel=0.3)


def test_censor_segment_works_for_other_variant(hls):
    """Lav variant har ulik video, men samme lyd: samme garantier."""
    hit = {"start": 5.0, "end": 5.4, "replacement": "beep"}
    segs, idx = window(hls, 2, n=0)
    out = censor_segment(segs, idx, CensorPlan([hit], "t"), hls.base)
    assert audio_pts(out) == audio_pts(hls.segs[0][2])
    assert video_ts(out) == video_ts(hls.segs[0][2])


def test_censor_segment_without_audio_returns_input_untouched(hls, tmp_path):
    import subprocess
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "mpegts", "-i", "pipe:0",
                        "-an", "-c:v", "copy", "-f", "mpegts", "pipe:1"],
                       input=hls.segs[1][2], capture_output=True, check=True)
    plan = CensorPlan([{"start": 5.0, "end": 5.4, "replacement": "beep"}], "t")
    assert censor_segment([r.stdout], 0, plan, hls.base) == r.stdout


# --- Programmer med Dolby Digital (AC-3) i tillegg til AAC ----------------------

def _ts_with_ac3(tmp_path):
    out = tmp_path / "ac3.ts"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                    "-t", "2", "-map", "0:v", "-map", "1:a", "-map", "1:a",
                    "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "ac3", "-f", "mpegts", str(out)],
                   check=True)
    return out.read_bytes()


def test_strip_extra_audio_keeps_video_and_aac_only(tmp_path):
    from app import stream
    ts = _ts_with_ac3(tmp_path)
    assert stream.audio_streams(ts) == ["aac", "ac3"]
    assert stream.aac_index(ts) == 0
    out = stream.strip_extra_audio(ts, 0)
    assert stream.audio_streams(out) == ["aac"]
    assert stream._audio_pts(out) == stream._audio_pts(ts, 0)


def test_master_playlist_drops_dolby_codecs():
    from app import stream
    inf = '#EXT-X-STREAM-INF:BANDWIDTH=1,CODECS="avc1.640028,ac-3,mp4a.40.2",RESOLUTION=2x2'
    assert stream._only_aac_codecs(inf) == '#EXT-X-STREAM-INF:BANDWIDTH=1,CODECS="avc1.640028,mp4a.40.2",RESOLUTION=2x2'
