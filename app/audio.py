"""Lydbehandling for Bannefilter: sensurert lydspor, mux, opptakstrimming og forhåndslytt.

Kun numpy + ffmpeg/ffprobe (subprocess). Lyden strømmes som f32le-PCM gjennom
ffmpeg-pipe og behandles blokkvis, slik at minnebruk er uavhengig av programlengde.
"""
from __future__ import annotations

import bisect
import json
import logging
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

BEEP_HZ = 1000.0
BEEP_FADE_MS = 10.0
BEEP_MIN_MS = 120.0         # korteste pip (og korteste innsatte opptak)
# Dempingen skal treffe selve ordet og ikke ordene rundt: liten margin og kort fade.
MARGIN_MS = 25.0
FADE_MS = 15.0
DUCK_DB = -30.0
MAX_STRETCH = 4.0           # opptak presses/strekkes maks så mye; ellers kuttes/fylles
BEEP_REL_DB = -6.0          # pip litt lavere enn omkringliggende tale
REF_SECONDS = 1.0           # RMS-referansevindu før/etter hullet
DEFAULT_REF_RMS = 0.03      # ca. -30 dBFS, brukes hvis alt rundt er stille
SILENCE_FLOOR_POWER = 1e-8  # under dette (-80 dBFS) regnes som stillhet
PEAK_LIMIT = 0.9
BLOCK_SECONDS = 4.0


class AudioError(RuntimeError):
    """Norsk feilmelding om lydbehandling."""


# --------------------------------------------------------------------------
# ffmpeg-hjelpere
# --------------------------------------------------------------------------

def _run(cmd: list[str], what: str, inp: bytes | None = None) -> bytes:
    try:
        p = subprocess.run(cmd, capture_output=True, input=inp)
    except FileNotFoundError as e:
        raise AudioError("ffmpeg er ikke installert") from e
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise AudioError(f"{what} feilet: {' | '.join(tail)}")
    return p.stdout


def _probe(src: Path) -> dict:
    """Samplerate, kanaler og starttid for første lydspor."""
    out = _run([FFPROBE, "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels,start_time,duration",
                "-of", "json", str(src)], "Analyse av lydspor")
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise AudioError("Filen har ikke noe lydspor")
    s = streams[0]
    st = s.get("start_time")
    return {
        "sr": int(s["sample_rate"]),
        "ch": int(s["channels"]),
        "start": float(st) if st not in (None, "N/A") else 0.0,
    }


class _Decoder:
    """ffmpeg -> f32le PCM via pipe, levert som (n, ch)-blokker."""

    def __init__(self, src: Path, sr: int, ch: int, ss: float | None = None,
                 t: float | None = None, block_frames: int = 0):
        cmd = [FFMPEG, "-v", "error", "-nostdin"]
        if ss is not None:
            cmd += ["-ss", f"{ss:.6f}"]
        if t is not None:
            cmd += ["-t", f"{t:.6f}"]
        cmd += ["-i", str(src), "-vn", "-map", "0:a:0", "-ac", str(ch), "-ar", str(sr),
                "-f", "f32le", "-"]
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._err)
        self.ch = ch
        self.block_frames = block_frames or 65536

    def blocks(self):
        nbytes = self.block_frames * self.ch * 4
        frame_bytes = self.ch * 4
        rem = b""
        while True:
            buf = self.proc.stdout.read(nbytes)
            if not buf:
                break
            buf = rem + buf
            n = len(buf) // frame_bytes
            rem = buf[n * frame_bytes:]
            if n:
                yield np.frombuffer(buf, dtype="<f4", count=n * self.ch).reshape(n, self.ch).copy()
        self.close()

    def read_all(self) -> np.ndarray:
        parts = list(self.blocks())
        if not parts:
            return np.zeros((0, self.ch), dtype=np.float32)
        return np.concatenate(parts)

    def close(self):
        if self.proc.stdout:
            self.proc.stdout.close()
        rc = self.proc.wait()
        if rc != 0:
            self._err.seek(0)
            tail = self._err.read().decode("utf-8", "replace").strip().splitlines()[-3:]
            self._err.close()
            raise AudioError(f"Dekoding av lyd feilet: {' | '.join(tail)}")
        self._err.close()

    def abort(self):
        try:
            self.proc.kill()
            self.proc.wait()
        except Exception:
            pass
        self._err.close()


def _decode_mono(path: Path, sr: int) -> np.ndarray:
    d = _Decoder(path, sr, 1)
    return d.read_all()[:, 0]


# --------------------------------------------------------------------------
# Effektmåling (RMS per 10 ms-vindu)
# --------------------------------------------------------------------------

class _Power:
    def __init__(self, sr: int):
        self.win = max(1, sr // 100)
        self._sums: list[np.ndarray] = []
        self._cnts: list[np.ndarray] = []
        self.cs = self.cc = None

    def add_block(self, x: np.ndarray) -> None:
        """Blokker må være multipler av win, unntatt den siste."""
        n = len(x)
        p = (x.astype(np.float64) ** 2).mean(axis=1)  # snitt over kanaler
        nw = -(-n // self.win)
        pad = nw * self.win - n
        if pad:
            p = np.concatenate([p, np.zeros(pad)])
        sums = p.reshape(nw, self.win).sum(axis=1)
        cnts = np.full(nw, self.win, dtype=np.float64)
        if pad:
            cnts[-1] = self.win - pad
        self._sums.append(sums)
        self._cnts.append(cnts)

    def finish(self) -> None:
        if self._sums:
            self.cs = np.concatenate([[0.0], np.cumsum(np.concatenate(self._sums))])
            self.cc = np.concatenate([[0.0], np.cumsum(np.concatenate(self._cnts))])
        else:
            self.cs = self.cc = np.zeros(1)

    def sums(self, a: int, b: int) -> tuple[float, float]:
        """(sum av effekt, antall samples) for [a, b), på vindusoppløsning."""
        nwin = len(self.cs) - 1
        ia = min(max(a // self.win, 0), nwin)
        ib = min(max(-(-b // self.win), 0), nwin)
        if ib <= ia:
            return 0.0, 0.0
        return float(self.cs[ib] - self.cs[ia]), float(self.cc[ib] - self.cc[ia])


# --------------------------------------------------------------------------
# Plan: dempeområder og overlegg
# --------------------------------------------------------------------------

def fit_length(x: np.ndarray, sr: int, n: int) -> np.ndarray:
    """Tidsstrekker et monoopptak til nøyaktig n samples med ffmpeg «atempo»
    (endrer farten, ikke tonehøyden). Utover MAX_STRETCH kuttes/fylles resten."""
    x = np.asarray(x, dtype=np.float32)
    if n <= 0 or not len(x):
        return np.zeros(max(n, 0), dtype=np.float32)
    factor = len(x) / n
    if abs(factor - 1.0) > 0.03:
        f = min(max(factor, 1 / MAX_STRETCH), MAX_STRETCH)
        steps = []
        while f > 2.0:
            steps.append(2.0)
            f /= 2.0
        while f < 0.5:
            steps.append(0.5)
            f /= 0.5
        steps.append(f)
        flt = ",".join(f"atempo={v:.6f}" for v in steps)
        try:
            raw = _run([FFMPEG, "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1",
                        "-i", "pipe:0", "-filter:a", flt, "-f", "f32le", "-ar", str(sr), "-ac", "1",
                        "pipe:1"], "tidsstrekking av opptak", inp=x.tobytes())
            x = np.frombuffer(raw, dtype="<f4").copy()
        except AudioError as e:
            log.warning("Klarte ikke å tilpasse lengden på opptaket: %s", e)
    if len(x) >= n:
        x = x[:n].copy()
    else:
        x = np.concatenate([x, np.zeros(n - len(x), dtype=np.float32)])
    fb = min(int(0.008 * sr), n // 4)          # kort fade i begge ender mot klikk
    if fb > 0:
        ramp = np.linspace(0.0, 1.0, fb, dtype=np.float32)
        x[:fb] *= ramp
        x[-fb:] *= ramp[::-1]
    return x


class _Overlay:
    __slots__ = ("o0", "o1", "kind", "data", "gain", "word")

    def __init__(self, o0, o1, kind, data=None, word=None):
        self.o0, self.o1, self.kind, self.data = o0, o1, kind, data
        self.gain = 0.0
        self.word = word or (o0, o1)


class _Plan:
    def __init__(self, hits: list[dict], sr: int, *, duck_db: float, fade_ms: float,
                 margin_ms: float, recordings: dict | None = None, shift: int = 0):
        """shift: trekkes fra alle sampleposisjoner (brukes av forhåndslytt)."""
        self.sr = sr
        self.F = max(1, int(round(fade_ms * sr / 1000.0)))
        self.duck = 10.0 ** (duck_db / 20.0)
        m = int(round(margin_ms * sr / 1000.0))
        self._rec_cache: dict[str, np.ndarray | None] = recordings if recordings is not None else {}

        ducks: list[list[int]] = []
        beeps: list[list[int]] = []
        overlays: list[_Overlay] = []
        for h in sorted(hits, key=lambda h: h["start"]):
            s = int(round(h["start"] * sr)) - shift
            e = int(round(max(h["end"], h["start"]) * sr)) - shift
            a, b = s - m, e + m
            kind = h.get("replacement") or "beep"
            rec = None
            if kind == "recording":
                rec = self._load_recording(h.get("recording_path"))
                if rec is None:
                    log.warning("Opptak mangler for treff «%s», bruker pip", h.get("word"))
                    kind = "beep"
            if kind == "recording":
                # Opptaket presses (eller strekkes) til ordets lengde, uten å endre
                # tonehøyden, og legges nøyaktig over ordet. Dempingen utvides aldri.
                L = max(e - s, int(BEEP_MIN_MS * sr / 1000.0))
                o0 = (s + e) // 2 - L // 2
                fitted = self._fit(h.get("recording_path"), rec, L)
                overlays.append(_Overlay(o0, o0 + L, "rec", fitted, word=(s, e)))
            elif kind == "beep":
                # Pipet følger selve ordet (ikke dempemarginen), men er minst BEEP_MIN_MS
                # og sentrert på ordet om ordet er svært kort.
                lo, hi = s, e
                mn = int(BEEP_MIN_MS * sr / 1000.0)
                if hi - lo < mn:
                    c = (lo + hi) // 2
                    lo, hi = c - mn // 2, c - mn // 2 + mn
                beeps.append([lo, hi])
            ducks.append([a, b])

        # pip i overlappende/nære hull slås sammen til ett
        for a, b in self._merge(beeps, 0):
            overlays.append(_Overlay(a, b, "beep"))
        overlays.sort(key=lambda o: o.o0)
        self.overlays = overlays
        self._starts = [o.o0 for o in overlays]
        self._maxlen = max((o.o1 - o.o0 for o in overlays), default=0)

        merged = self._merge(ducks, 2 * self.F)
        self.A = [a for a, _ in merged]
        self.B = [b for _, b in merged]

    @staticmethod
    def _merge(iv: list[list[int]], gap: int) -> list[list[int]]:
        out: list[list[int]] = []
        for a, b in sorted(iv):
            if out and a - out[-1][1] <= gap:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    def _fit(self, path, rec: np.ndarray, n: int) -> np.ndarray:
        key = f"{path}|{n}"
        if key not in self._rec_cache:
            self._rec_cache[key] = fit_length(rec, self.sr, n)
        return self._rec_cache[key]

    def _load_recording(self, path) -> np.ndarray | None:
        if not path:
            return None
        key = str(path)
        if key not in self._rec_cache:
            try:
                data = _decode_mono(Path(path), self.sr)
                self._rec_cache[key] = data if len(data) else None
            except (AudioError, OSError) as e:
                log.warning("Kunne ikke lese opptak %s: %s", path, e)
                self._rec_cache[key] = None
        return self._rec_cache[key]

    @property
    def needs_levels(self) -> bool:
        return bool(self.overlays)

    # -- nivåtilpasning ----------------------------------------------------
    def set_levels(self, power: _Power) -> None:
        R = int(REF_SECONDS * self.sr)
        for o in self.overlays:
            s0, c0 = power.sums(o.o0 - R, o.o0)
            s1, c1 = power.sums(o.o1, o.o1 + R)
            c = c0 + c1
            pw = (s0 + s1) / c if c else 0.0
            if pw < SILENCE_FLOOR_POWER:                 # stille rundt: mål i selve ordet
                sw, cw = power.sums(*o.word)
                pw = sw / cw if cw else 0.0
            ref = np.sqrt(pw) if pw >= SILENCE_FLOOR_POWER else DEFAULT_REF_RMS
            if o.kind == "beep":
                amp = ref * 10 ** (BEEP_REL_DB / 20) * np.sqrt(2.0)
                o.gain = min(amp, PEAK_LIMIT)
            else:
                d = o.data
                rms = float(np.sqrt(np.mean(d.astype(np.float64) ** 2))) or 1e-9
                peak = float(np.max(np.abs(d))) or 1e-9
                o.gain = min(ref / rms, PEAK_LIMIT / peak)

    # -- anvendelse på en blokk -------------------------------------------
    def apply(self, x: np.ndarray, f0: int) -> np.ndarray:
        n = len(x)
        f1 = f0 + n
        F = self.F
        touched = False
        i0 = bisect.bisect_right(self.B, f0 - F)
        i1 = bisect.bisect_left(self.A, f1 + F)
        for i in range(i0, i1):
            a, b = self.A[i], self.B[i]
            lo, hi = max(f0, a - F), min(f1, b + F)
            if hi <= lo:
                continue
            t = np.arange(lo, hi)
            dist = np.maximum(np.maximum(a - t, t - b + 1), 0)
            g = self.duck + (1.0 - self.duck) * np.minimum(1.0, dist / F)
            x[lo - f0:hi - f0] *= g[:, None].astype(np.float32)
            touched = True

        j0 = bisect.bisect_left(self._starts, f0 - self._maxlen)
        j1 = bisect.bisect_left(self._starts, f1)
        for j in range(j0, j1):
            o = self.overlays[j]
            lo, hi = max(f0, o.o0), min(f1, o.o1)
            if hi <= lo:
                continue
            k = np.arange(lo - o.o0, hi - o.o0)
            if o.kind == "beep":
                L = o.o1 - o.o0
                fb = max(1, min(int(BEEP_FADE_MS * self.sr / 1000.0), L // 2))
                env = np.minimum(1.0, np.minimum(k / fb, (L - k) / fb))
                sig = np.sin(2 * np.pi * BEEP_HZ * k / self.sr) * env * o.gain
            else:
                sig = o.data[lo - o.o0:hi - o.o0] * o.gain
            x[lo - f0:hi - f0] += sig[:, None].astype(np.float32)
            touched = True
        if touched:
            np.clip(x, -1.0, 1.0, out=x)
        return x


# --------------------------------------------------------------------------
# Offentlig API
# --------------------------------------------------------------------------

def _block_frames(sr: int) -> int:
    win = max(1, sr // 100)
    return win * int(BLOCK_SECONDS * 100)


def build_censored_audio(src_media: Path, out_audio: Path, hits: list[dict], *,
                         duck_db=DUCK_DB, fade_ms=FADE_MS, margin_ms=MARGIN_MS) -> None:
    src_media, out_audio = Path(src_media), Path(out_audio)
    info = _probe(src_media)
    sr, ch = info["sr"], info["ch"]
    bf = _block_frames(sr)
    plan = _Plan(hits, sr, duck_db=duck_db, fade_ms=fade_ms, margin_ms=margin_ms)

    if plan.needs_levels:  # pass 1: mål RMS-profil for volumtilpasning
        power = _Power(sr)
        dec = _Decoder(src_media, sr, ch, block_frames=bf)
        try:
            for blk in dec.blocks():
                power.add_block(blk)
        except BaseException:
            dec.abort()
            raise
        power.finish()
        plan.set_levels(power)

    bitrate = f"{min(320, 96 * ch)}k"
    err = tempfile.TemporaryFile()
    enc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch),
         "-i", "-", "-c:a", "aac", "-b:a", bitrate, "-movflags", "+faststart", str(out_audio)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
    dec = _Decoder(src_media, sr, ch, block_frames=bf)
    pos = 0
    try:
        for blk in dec.blocks():
            blk = plan.apply(blk, pos)
            pos += len(blk)
            enc.stdin.write(blk.astype("<f4", copy=False).tobytes())
        enc.stdin.close()
    except BaseException:
        dec.abort()
        enc.kill()
        enc.wait()
        err.close()
        raise
    rc = enc.wait()
    if rc != 0:
        err.seek(0)
        tail = err.read().decode("utf-8", "replace").strip().splitlines()[-3:]
        err.close()
        raise AudioError(f"Koding av lyd feilet: {' | '.join(tail)}")
    err.close()


def mux(src_media: Path, audio: Path, out_mp4: Path) -> None:
    """Original video urørt + nytt lydspor (språk nor), faststart."""
    src_media, audio, out_mp4 = Path(src_media), Path(audio), Path(out_mp4)
    try:
        start = _probe(src_media)["start"]
    except AudioError:
        start = 0.0
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-y", "-i", str(src_media)]
    if abs(start) > 0.001:  # bevar originalens lydforskyvning mot video
        cmd += ["-itsoffset", f"{start:.6f}"]
    cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy", "-metadata:s:a:0", "language=nor",
            "-movflags", "+faststart", str(out_mp4)]
    _run(cmd, "Sammenslåing av video og lyd")


def trim_recording(src: Path, out_wav: Path) -> float:
    """Trimmer stillhet (beholder ~20 ms), normaliserer toppnivå, mono 48 kHz WAV."""
    sr = 48000
    x = _decode_mono(Path(src), sr)
    if len(x) == 0:
        raise AudioError("Opptaket er tomt")
    win = sr // 100
    nw = -(-len(x) // win)
    padded = np.concatenate([x, np.zeros(nw * win - len(x), dtype=x.dtype)])
    rms = np.sqrt((padded.astype(np.float64).reshape(nw, win) ** 2).mean(axis=1))
    thr = max(10 ** (-50 / 20), rms.max() * 10 ** (-35 / 20))
    active = np.nonzero(rms >= thr)[0]
    if len(active) == 0 or rms.max() < 10 ** (-50 / 20):
        raise AudioError("Opptaket ser ut til å være stille")
    keep = int(0.020 * sr)
    a = max(0, int(active[0]) * win - keep)
    b = min(len(x), (int(active[-1]) + 1) * win + keep)
    y = x[a:b].astype(np.float64)
    peak = float(np.max(np.abs(y)))
    y *= 0.89 / peak  # ca. -1 dBFS
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return len(pcm) / sr


def render_preview(src_media: Path, hit: dict, out_wav: Path, *, censored: bool, pad_s=2.0) -> None:
    """WAV-utdrag hit ± pad_s, enten original eller sensurert (samme kode som hovedfunksjonen)."""
    src_media, out_wav = Path(src_media), Path(out_wav)
    info = _probe(src_media)
    sr, ch = info["sr"], info["ch"]
    t0 = max(0.0, hit["start"] - pad_s)
    t1 = max(hit["end"], hit["start"]) + pad_s
    ctx = REF_SECONDS + 0.5  # ekstra lyd rundt for nivåmåling
    d0 = max(0.0, t0 - ctx)
    data = _Decoder(src_media, sr, ch, ss=d0, t=(t1 + ctx) - d0).read_all()
    if len(data) == 0:
        raise AudioError("Fant ingen lyd på det tidspunktet")
    if censored:
        shift = int(round(d0 * sr))
        plan = _Plan([hit], sr, duck_db=DUCK_DB, fade_ms=FADE_MS, margin_ms=MARGIN_MS, shift=shift)
        if plan.needs_levels:
            power = _Power(sr)
            power.add_block(data)
            power.finish()
            plan.set_levels(power)
        data = plan.apply(data.copy(), 0)
    a = int(round((t0 - d0) * sr))
    b = min(len(data), a + int(round((t1 - t0) * sr)))
    pcm = np.clip(np.round(data[a:b] * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
