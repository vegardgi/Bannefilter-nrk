"""Strømming uten lagring: NRKs HLS-strøm sendes videre, og bare bitene som
inneholder banneord får nytt (sensurert) lydspor – i minnet, mens de spilles av.

NRK leverer HLS med MPEG-TS-biter (4,8 s, video + AAC-lyd). For en bit med treff:
1. hent biten og naboene (i-1, i, i+1) fra NRK,
2. dekod lyden for hele vinduet, demp/legg på pip med samme kode som før (audio._Plan),
3. kod AAC for hele vinduet i én omgang (ingen klikk i overgangene),
4. plukk ut nøyaktig de AAC-rammene som hører til bit i, og mux dem med bitens
   urørte video. Tidsstemplene blir identiske med originalen.
Biter uten treff sendes rett gjennom fra NRK.
"""
from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import audio

log = logging.getLogger(__name__)

TS_CLOCK = 90000
# Bitene kan være ~10 MB (1080p), og lydpakkene kan komme sent i fila; uten større
# analysegrense finner ikke ffmpeg lydformatet («sample rate not set»).
PROBE = ["-probesize", "64M", "-analyzeduration", "30M"]
AAC_FRAME = 1024
AAC_ENCODER_DELAY = 1024       # ffmpeg sin aac-koder legger inn 1024 samples forsinkelse
AUDIO_BITRATE = "192k"
DUCK_DB, FADE_MS, MARGIN_MS = -30.0, 30.0, 80.0
SAFE_MARGIN_S = 3.0          # biter må slutte så langt før grensen for ferdig behandlet lyd


class StreamError(RuntimeError):
    pass


class NotFound(StreamError):
    """Ukjent variant eller bit."""


class NotReady(StreamError):
    """Biten er ikke ferdig behandlet ennå (fortløpende behandling)."""


# --------------------------------------------------------------------------
# Henting med liten minnecache
# --------------------------------------------------------------------------

class _LRU:
    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._d: OrderedDict = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key, value: bytes) -> None:
        with self._lock:
            if key in self._d:
                self._size -= len(self._d.pop(key))
            self._d[key] = value
            self._size += len(value)
            while self._size > self.max_bytes and len(self._d) > 1:
                _, old = self._d.popitem(last=False)
                self._size -= len(old)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._size = 0


def fetch(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise StreamError(f"NRK svarte {e.code} for {url}") from e
    except OSError as e:
        raise StreamError(f"Fikk ikke hentet {url}: {e}") from e


def _run(cmd: list[str], inp: bytes | None = None) -> bytes:
    r = subprocess.run(cmd, input=inp, capture_output=True)
    if r.returncode != 0:
        raise StreamError(f"{cmd[0]} feilet: {r.stderr.decode('utf-8', 'replace')[-400:]}")
    return r.stdout


# --------------------------------------------------------------------------
# Spillelister
# --------------------------------------------------------------------------

_ATTR_RE = re.compile(r'([A-Z0-9-]+)=("[^"]*"|[^,]*)')


def _attrs(line: str) -> dict:
    return {k: v.strip('"') for k, v in _ATTR_RE.findall(line.split(":", 1)[1])}


class Variant:
    def __init__(self, url: str, inf: str, bandwidth: int, height: int):
        self.url, self.inf, self.bandwidth, self.height = url, inf, bandwidth, height
        self.segments: list[tuple[str, float, float]] | None = None  # (url, start, dur)
        self.audio_codecs: list[str] | None = None   # lydspor i bitene, f.eks. ["aac", "ac3"]
        self.header: list[str] = []


class Source:
    """En NRK-HLS-strøm (master + varianter). Holder kun spillelister i minnet."""

    def __init__(self, master_url: str):
        self.master_url = master_url
        text = fetch(master_url).decode("utf-8", "replace")
        if "#EXTM3U" not in text:
            raise StreamError("Ugyldig HLS-spilleliste fra NRK")
        self.variants: list[Variant] = []
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("#EXT-X-STREAM-INF"):
                uri = next((l.strip() for l in lines[i + 1:] if l.strip() and not l.startswith("#")), None)
                if not uri:
                    continue
                a = _attrs(line)
                res = a.get("RESOLUTION", "0x0").split("x")
                # Tekstingen tas bort: den inneholder banneordene i klartekst.
                head, attrs = line.split(":", 1)
                parts = [m.group(0) for m in re.finditer(r'[A-Z0-9-]+=(?:"[^"]*"|[^,]*)', attrs)]
                inf = head + ":" + ",".join(x for x in parts if not x.startswith("SUBTITLES="))
                self.variants.append(Variant(urllib.parse.urljoin(master_url, uri), inf,
                                             int(a.get("BANDWIDTH", 0)), int(res[-1] or 0)))
        if not self.variants:
            raise StreamError("Fant ingen videovarianter i NRK-strømmen")
        self._lock = threading.Lock()
        self._audio_base: float | None = None

    def variant(self, n: int) -> Variant:
        if not 0 <= n < len(self.variants):
            raise NotFound("Ukjent variant")
        v = self.variants[n]
        with self._lock:
            if v.segments is None:
                text = fetch(v.url).decode("utf-8", "replace")
                segs, header, t, dur = [], [], 0.0, None
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("#EXTINF"):
                        dur = float(line.split(":", 1)[1].split(",")[0])
                    elif line.startswith("#EXT-X-ENDLIST") or line.startswith("#EXT-X-MEDIA-SEQUENCE"):
                        continue
                    elif line.startswith("#") and not segs and dur is None:
                        if not line.startswith("#EXTM3U"):
                            header.append(line)
                    elif not line.startswith("#"):
                        segs.append((urllib.parse.urljoin(v.url, line), t, dur or 0.0))
                        t += dur or 0.0
                        dur = None
                v.segments, v.header = segs, header
        return v

    def lowest(self) -> int:
        return min(range(len(self.variants)), key=lambda i: self.variants[i].bandwidth)

    def master_playlist(self) -> str:
        out = ["#EXTM3U", "#EXT-X-VERSION:3", "#EXT-X-INDEPENDENT-SEGMENTS"]
        for n, v in sorted(enumerate(self.variants), key=lambda x: -x[1].bandwidth):
            out += [_only_aac_codecs(v.inf), f"v{n}.m3u8"]
        return "\n".join(out) + "\n"

    def media_playlist(self, n: int, safe_until: float | None = None) -> str:
        """Spilleliste for variant n. Med safe_until (fortløpende behandling) tas bare
        biter som er ferdig behandlet med, og lista får ikke ENDLIST – spilleren henter
        den da på nytt og ser nye biter etter hvert. Typen er alltid EVENT, så den ikke
        endres når behandlingen blir ferdig (det tillater ikke HLS)."""
        v = self.variant(n)
        out = ["#EXTM3U"] + [h for h in v.header
                             if not h.startswith(("#EXT-X-MEDIA-SEQUENCE", "#EXT-X-PLAYLIST-TYPE",
                                                  "#EXT-X-START", "#EXT-X-ENDLIST"))]
        out += ["#EXT-X-PLAYLIST-TYPE:EVENT", "#EXT-X-START:TIME-OFFSET=0,PRECISE=YES",
                "#EXT-X-MEDIA-SEQUENCE:0"]
        for i, (_, start, dur) in enumerate(v.segments):
            if safe_until is not None and start + dur > safe_until - SAFE_MARGIN_S:
                break
            out += [f"#EXTINF:{dur:.3f},", f"v{n}/{i}.ts"]
        if safe_until is None:
            out.append("#EXT-X-ENDLIST")
        return "\n".join(out) + "\n"

    def audio_base(self, n: int, seg0: bytes | None = None) -> float:
        """PTS (s) for første lydramme i programmet = tid 0 i transkripsjonen."""
        if self._audio_base is None:
            v = self.variant(n)
            data = seg0 if seg0 is not None else fetch(v.segments[0][0])
            pts = _audio_pts(data, aac_index(data))
            self._audio_base = pts[0] / TS_CLOCK if pts else 0.0
        return self._audio_base


def audio_streams(ts: bytes) -> list[str]:
    """Kodeknavn for lydsporene i en TS-bit, i rekkefølge (a:0, a:1, …)."""
    out = _run(["ffprobe", "-v", "error", *PROBE, "-select_streams", "a", "-show_entries",
                "stream=codec_name", "-of", "json", "-i", "pipe:0"], ts)
    import json
    return [st.get("codec_name", "") for st in json.loads(out or b"{}").get("streams", [])]


def aac_index(ts: bytes) -> int:
    """Indeksen (blant lydsporene) til AAC-sporet. Noen NRK-programmer har i tillegg
    Dolby Digital (AC-3), som nettlesere ikke kan spille."""
    codecs = audio_streams(ts)
    return codecs.index("aac") if "aac" in codecs else 0


def _only_aac_codecs(inf: str) -> str:
    """Tar Dolby-kodeker ut av CODECS (vi sender bare AAC-sporet videre)."""
    def fix(m):
        codecs = [c for c in m.group(1).split(",") if c.strip().lower() not in ("ac-3", "ec-3")]
        return f'CODECS="{",".join(codecs)}"'
    return re.sub(r'CODECS="([^"]*)"', fix, inf)


def _audio_pts(ts: bytes, k: int = 0) -> list[int]:
    out = _run(["ffprobe", "-v", "error", *PROBE, "-select_streams", f"a:{k}", "-show_entries",
                "packet=pts", "-of", "csv=p=0", "-i", "pipe:0"], ts)
    return [int(x.strip(",")) for x in out.decode().split() if x.strip(",").lstrip("-").isdigit()]


def _audio_params(ts: bytes, k: int = 0) -> tuple[int, int]:
    out = _run(["ffprobe", "-v", "error", *PROBE, "-select_streams", f"a:{k}", "-show_entries",
                "stream=sample_rate,channels", "-of", "csv=p=0", "-i", "pipe:0"], ts)
    sr, ch = out.decode().strip().split("\n")[0].split(",")[:2]
    return int(sr), int(ch)


# --------------------------------------------------------------------------
# Sensurplan per program
# --------------------------------------------------------------------------

class CensorPlan:
    """Treffene som skal sensureres (fra siste bygg), med tidsintervallene de påvirker."""

    def __init__(self, hits: list[dict], version: str, safe_until: float | None = None):
        self.hits = [h for h in hits if h.get("end") is not None]
        self.version = version
        self.safe_until = safe_until   # None = hele programmet er behandlet
        self._recs: dict = {}
        self._iv = []
        rec_len = {}
        for h in self.hits:
            extra = (MARGIN_MS + FADE_MS) / 1000.0 + 0.02
            if h.get("replacement") == "recording" and h.get("recording_path"):
                p = str(h["recording_path"])
                if p not in rec_len:
                    try:
                        rec_len[p] = len(audio._decode_mono(Path(p), 48000)) / 48000.0
                    except Exception:
                        rec_len[p] = 0.0
                extra = max(extra, rec_len[p] / 2 + FADE_MS / 1000.0 + 0.05)
            self._iv.append((h["start"] - extra, max(h["end"], h["start"]) + extra))

    def ready(self, t_end: float) -> bool:
        """Er alt fram til t_end ferdig behandlet?"""
        return self.safe_until is None or t_end <= self.safe_until - SAFE_MARGIN_S

    def signature(self, t0: float, t1: float) -> tuple:
        """Identifiserer treffene som påvirker [t0, t1) – brukes som cachenøkkel, så en
        ferdig laget bit gjenbrukes selv om planen ellers oppdateres."""
        return tuple((round(h["start"], 3), round(h["end"], 3), h.get("replacement"),
                      h.get("recording_path")) for h in self.hits_near(t0, t1))

    def touches(self, t0: float, t1: float) -> bool:
        return any(a < t1 and b > t0 for a, b in self._iv)

    def hits_near(self, t0: float, t1: float) -> list[dict]:
        return [h for h, (a, b) in zip(self.hits, self._iv) if a < t1 and b > t0]


# --------------------------------------------------------------------------
# Generering av sensurert bit
# --------------------------------------------------------------------------

def _adts_frames(data: bytes) -> list[bytes]:
    frames, i = [], 0
    while i + 7 <= len(data):
        if data[i] != 0xFF or (data[i + 1] & 0xF0) != 0xF0:
            raise StreamError("Ugyldig AAC-data fra koderen")
        n = ((data[i + 3] & 3) << 11) | (data[i + 4] << 3) | (data[i + 5] >> 5)
        if n < 7 or i + n > len(data):
            raise StreamError("Ugyldig AAC-ramme fra koderen")
        frames.append(data[i:i + n])
        i += n
    return frames


def strip_extra_audio(ts: bytes, k: int = 0) -> bytes:
    """Beholder bare video + AAC-sporet (uten omkoding, samme tidsstempler og PID-er
    som sensurerte biter), så alle biter har samme spor og nettlesere kan spille dem."""
    return _run(["ffmpeg", "-v", "error", *PROBE, "-copyts", "-f", "mpegts", "-i", "pipe:0",
                 "-map", "0:v:0?", "-map", f"0:a:{k}?", "-c", "copy",
                 "-f", "mpegts", "-muxdelay", "0", "-muxpreload", "0", "-mpegts_copyts", "1",
                 "-streamid", "0:256", "-streamid", "1:257", "pipe:1"], ts)


def censor_segment(segs: list[bytes], idx: int, plan: CensorPlan, base: float,
                   recordings_cache: dict | None = None, aac: int | None = None) -> bytes:
    """segs: påfølgende TS-biter (vinduet), idx: hvilken av dem som skal returneres.
    base: PTS (s) som tilsvarer tid 0 i transkripsjonen."""
    target = segs[idx]
    k = aac_index(target) if aac is None else aac
    pts_first = _audio_pts(segs[0], k)
    pts_target = _audio_pts(target, k)
    if not pts_first or not pts_target:
        return target  # ingen lyd i biten
    sr, ch = _audio_params(target, k)
    window = b"".join(segs)
    raw = _run(["ffmpeg", "-v", "error", *PROBE, "-f", "mpegts", "-i", "pipe:0", "-map", f"0:a:{k}",
                "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "pipe:1"], window)
    pcm = np.frombuffer(raw, dtype="<f4").reshape(-1, ch).copy()
    if not len(pcm):
        return target

    t_window = pts_first[0] / TS_CLOCK - base          # programtid for første sample
    shift = int(round(t_window * sr))
    hits = plan.hits_near(t_window - 2, t_window + len(pcm) / sr + 2)
    p = audio._Plan(hits, sr, duck_db=DUCK_DB, fade_ms=FADE_MS, margin_ms=MARGIN_MS,
                    recordings=recordings_cache, shift=shift)
    if p.needs_levels:
        pw = audio._Power(sr)
        pw.add_block(pcm)
        pw.finish()
        p.set_levels(pw)
    pcm = p.apply(pcm, 0)

    # Kod hele vinduet samlet. Kompenser for koderens forsinkelse ved å hoppe over
    # de første samplene, så ramme k tilsvarer originalens ramme k i vinduet.
    pad = np.zeros((2 * AAC_FRAME, ch), dtype=np.float32)
    enc_in = np.concatenate([pcm[AAC_ENCODER_DELAY:], pad]).astype("<f4")
    enc = _run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", str(ch),
                "-i", "pipe:0", "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-f", "adts", "pipe:1"],
               enc_in.tobytes())
    frames = _adts_frames(enc)
    off = int(round((pts_target[0] - pts_first[0]) / TS_CLOCK * sr / AAC_FRAME))
    sel = frames[off:off + len(pts_target)]
    if len(sel) != len(pts_target):
        raise StreamError(f"Fikk {len(sel)} av {len(pts_target)} lydrammer")

    with tempfile.TemporaryDirectory(prefix="bannefilter-") as td:
        vpath = Path(td) / "seg.ts"
        vpath.write_bytes(target)
        out = _run(["ffmpeg", "-v", "error", "-copyts", *PROBE, "-i", str(vpath),
                    "-itsoffset", f"{pts_target[0] / TS_CLOCK:.6f}", "-f", "aac", "-i", "pipe:0",
                    "-map", "0:v:0?", "-map", "1:a:0", "-c", "copy",
                    "-f", "mpegts", "-muxdelay", "0", "-muxpreload", "0", "-mpegts_copyts", "1",
                    "-streamid", "0:256", "-streamid", "1:257", "pipe:1"], b"".join(sel))
    return out


# --------------------------------------------------------------------------
# Tjeneste som holder kilder/planer og serverer biter
# --------------------------------------------------------------------------

class Streamer:
    def __init__(self, cache_mb: int = 120):
        self._sources: dict[str, tuple[float, Source]] = {}
        self._plans: dict[str, CensorPlan] = {}
        self._lock = threading.Lock()
        self._gen_locks: dict = {}
        self.raw_cache = _LRU(cache_mb * 1024 * 1024 // 2)
        self.out_cache = _LRU(cache_mb * 1024 * 1024 // 2)
        self.recordings: dict = {}
        self.source_ttl = 1800.0
        self.prefetch_s = 90.0       # lag sensurerte biter så langt fram i tid
        self._pool = None
        self._queued: set = set()

    # Kilder og planer --------------------------------------------------------
    def source(self, pid: str, master_url_fn) -> Source:
        with self._lock:
            hit = self._sources.get(pid)
            if hit and time.time() - hit[0] < self.source_ttl:
                return hit[1]
        src = Source(master_url_fn())
        with self._lock:
            self._sources[pid] = (time.time(), src)
        return src

    def forget(self, pid: str) -> None:
        with self._lock:
            self._sources.pop(pid, None)
            self._plans.pop(pid, None)

    def set_plan(self, pid: str, plan: CensorPlan) -> None:
        with self._lock:
            self._plans[pid] = plan

    def plan(self, pid: str) -> CensorPlan | None:
        with self._lock:
            return self._plans.get(pid)

    # Biter --------------------------------------------------------------------
    @staticmethod
    def _probe_variant(v: "Variant", sample: bytes) -> None:
        if v.audio_codecs is None:
            v.audio_codecs = audio_streams(sample)

    def _clean(self, url: str, v: "Variant") -> bytes:
        """Urørt bit fra NRK. Har strømmen flere lydspor (f.eks. AC-3 i tillegg til AAC),
        sendes bare video + AAC videre, så nettlesere kan spille den."""
        data = self._raw(url)
        self._probe_variant(v, data)
        if v.audio_codecs in (["aac"], []):
            return data
        key = ("ren", url)
        out = self.out_cache.get(key)
        if out is None:
            k = v.audio_codecs.index("aac") if "aac" in v.audio_codecs else 0
            out = strip_extra_audio(data, k)
            self.out_cache.put(key, out)
        return out

    def _raw(self, url: str) -> bytes:
        data = self.raw_cache.get(url)
        if data is None:
            data = fetch(url)
            self.raw_cache.put(url, data)
        return data

    def segment(self, pid: str, src: Source, n: int, i: int, plan: CensorPlan | None) -> bytes:
        data = self._segment(pid, src, n, i, plan)
        if plan is not None and self.prefetch_s > 0:
            self._prefetch(pid, src, n, i, plan)
        return data

    def _prefetch(self, pid: str, src: Source, n: int, i: int, plan: CensorPlan) -> None:
        """Lager sensurerte biter som snart skal spilles, i bakgrunnen, så de er klare
        når spilleren ber om dem."""
        from concurrent.futures import ThreadPoolExecutor
        v = src.variant(n)
        t_end = v.segments[i][1] + v.segments[i][2] + self.prefetch_s
        todo = [k for k in range(i + 1, len(v.segments))
                if v.segments[k][1] < t_end and plan.ready(v.segments[k][1] + v.segments[k][2])
                and plan.touches(v.segments[k][1], v.segments[k][1] + v.segments[k][2])]
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bannefilter-prefetch")
            for k in todo:
                key = self._key(pid, n, k, v, plan)
                if key in self._queued or self.out_cache.get(key) is not None:
                    continue
                self._queued.add(key)
                self._pool.submit(self._prefetch_one, key, src, plan)

    def _prefetch_one(self, key, src: Source, plan: CensorPlan) -> None:
        pid, n, k, _ = key
        try:
            self._segment(pid, src, n, k, plan)
        except Exception as e:
            log.info("Forhåndslaging av bit %s feilet: %s", key, e)
        finally:
            with self._lock:
                self._queued.discard(key)

    @staticmethod
    def _key(pid: str, n: int, i: int, v: Variant, plan: CensorPlan) -> tuple:
        lo, hi = max(0, i - 1), min(len(v.segments), i + 2) - 1
        t0 = v.segments[lo][1]
        t1 = v.segments[hi][1] + v.segments[hi][2]
        return (pid, n, i, plan.signature(t0 - 2, t1 + 2))

    def _segment(self, pid: str, src: Source, n: int, i: int, plan: CensorPlan | None) -> bytes:
        v = src.variant(n)
        if not 0 <= i < len(v.segments):
            raise NotFound("Ukjent bit")
        url, start, dur = v.segments[i]
        if plan is not None and not plan.ready(start + dur):
            raise NotReady("Denne delen er ikke ferdig behandlet ennå")
        if plan is None or not plan.touches(start, start + dur):
            return self._clean(url, v)
        key = self._key(pid, n, i, v, plan)
        out = self.out_cache.get(key)
        if out is not None:
            return out
        with self._lock:
            lk = self._gen_locks.setdefault(key, threading.Lock())
        with lk:
            out = self.out_cache.get(key)
            if out is None:
                lo, hi = max(0, i - 1), min(len(v.segments), i + 2)
                segs = [self._raw(v.segments[k][0]) for k in range(lo, hi)]
                base = src.audio_base(n, segs[0] if lo == 0 else None)
                self._probe_variant(v, segs[i - lo])
                out = censor_segment(segs, i - lo, plan, base, self.recordings,
                                     aac=v.audio_codecs.index("aac") if "aac" in v.audio_codecs else 0)
                self.out_cache.put(key, out)
        with self._lock:
            self._gen_locks.pop(key, None)
        return out

    def censored_segment_indices(self, src: Source, n: int, plan: CensorPlan) -> list[int]:
        v = src.variant(n)
        return [i for i, (_, s, d) in enumerate(v.segments) if plan.touches(s, s + d)]


# --------------------------------------------------------------------------
# Forhåndslytt av ett treff (original eller sensurert), hentet fra strømmen
# --------------------------------------------------------------------------

def render_preview(src: Source, hit: dict, out_wav: Path, *, censored: bool, pad_s: float = 2.0) -> None:
    n = src.lowest()
    v = src.variant(n)
    ctx = pad_s + audio.REF_SECONDS + 0.5
    t0, t1 = hit["start"] - ctx, max(hit["end"], hit["start"]) + ctx
    idx = [i for i, (_, s, d) in enumerate(v.segments) if s < t1 and s + d > t0]
    if not idx:
        raise StreamError("Fant ingen lyd på det tidspunktet")
    segs = [fetch(v.segments[i][0]) for i in idx]
    base = src.audio_base(n, segs[0] if idx[0] == 0 else None)
    pts = _audio_pts(segs[0])
    if not pts:
        raise StreamError("Fant ingen lyd på det tidspunktet")
    offset = pts[0] / TS_CLOCK - base          # programtid ved start av utdraget
    shifted = {**hit, "start": hit["start"] - offset, "end": hit["end"] - offset}
    with tempfile.TemporaryDirectory(prefix="bannefilter-") as td:
        f = Path(td) / "utdrag.ts"
        f.write_bytes(b"".join(segs))
        audio.render_preview(f, shifted, Path(out_wav), censored=censored, pad_s=pad_s)
