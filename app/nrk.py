"""Henting av NRK TV-programmer: program-ID, manifest (med DRM-sjekk) og nedlasting."""
from __future__ import annotations

import json
import logging
import re
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger("bannefilter.nrk")

PSAPI = "https://psapi.nrk.no"
# NRK-program-ID: fire bokstaver + åtte sifre (f.eks. MUHH69000118)
ID_RE = re.compile(r"\b([A-Z]{4}\d{8})\b", re.I)
_DUR_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?")


class NrkError(RuntimeError):
    """Feil som skal vises til brukeren (norsk tekst)."""


def _get(url: str, accept: str = "application/json") -> bytes:
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NrkError("Fant ikke programmet hos NRK") from e
        raise NrkError(f"NRK svarte med feil {e.code}") from e
    except OSError as e:
        raise NrkError(f"Fikk ikke kontakt med NRK: {e}") from e


def resolve_program_id(url: str) -> str:
    url = url.strip()
    m = ID_RE.search(url)
    if m:
        return m.group(1).upper()
    if not re.match(r"https?://(tv|www)\.nrk\.no/", url):
        raise NrkError("Dette ser ikke ut som en NRK TV-lenke")
    # Lenker uten ID (f.eks. /program/<navn>): program-ID-en står i siden.
    html = _get(url, "text/html").decode("utf-8", "replace")
    m = re.search(r'prf(?:Id)?["\':=\s]+([A-Z]{4}\d{8})', html) or ID_RE.search(html)
    if not m:
        raise NrkError("Fant ingen program-ID i lenken. Lim inn lenken til en enkelt episode.")
    return m.group(1).upper()


def _duration_s(iso: str | None) -> float:
    m = _DUR_RE.fullmatch(iso or "")
    if not m:
        return 0.0
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)


def fetch_manifest(program_id: str) -> dict:
    """Returnerer {id, title, duration_s, hls_url}. NrkError ved DRM, geoblokk o.l."""
    d = json.loads(_get(f"{PSAPI}/playback/manifest/program/{program_id}"))
    if d.get("playability") != "playable":
        np_ = d.get("nonPlayable") or {}
        msg = np_.get("endUserMessage") or np_.get("reason") or "ukjent årsak"
        raise NrkError(f"Programmet kan ikke spilles av: {msg}")
    if d.get("streamingMode") != "onDemand":
        raise NrkError("Direktesendinger støttes ikke")
    playable = d.get("playable") or {}
    assets = playable.get("assets") or []
    clear = [a for a in assets
             if a.get("format") == "HLS" and not a.get("encrypted")
             and (a.get("encryptionScheme") or "none") == "none"]
    if not clear:
        schemes = ", ".join(sorted({str(a.get("encryptionScheme")) for a in assets})) or "ukjent"
        raise NrkError(f"Strømmen er DRM-beskyttet ({schemes}) og kan ikke behandles")
    title = program_id
    try:
        meta = json.loads(_get(f"{PSAPI}/playback/metadata/program/{program_id}"))
        t = (meta.get("preplay") or {}).get("titles") or {}
        title = " – ".join(x for x in (t.get("title"), t.get("subtitle")) if x) or title
    except (NrkError, ValueError):
        pass
    return {"id": program_id, "title": title,
            "duration_s": _duration_s(playable.get("duration")),
            "hls_url": _best_quality_url(clear[0]["url"])}


def _best_quality_url(url: str) -> str:
    """Manifestlenken har ?adap=small, som begrenser til 720p. Uten parameteren
    tilbys også 1080p. Bruk den hvis den svarer, ellers original lenke."""
    bare = url.split("?", 1)[0]
    if bare == url:
        return url
    try:
        if b"#EXTM3U" in _get(bare, "*/*")[:200]:
            return bare
    except NrkError:
        pass
    return url


def download_audio16k(hls_url: str, out_wav: Path, duration_s: float | None = None,
                      progress_cb=None) -> None:
    """Henter kun lydsporet (laveste videovariant, biter i parallell) som 16 kHz mono
    WAV for transkribering. Ingen video lagres."""
    dl = AudioDownload(hls_url, out_wav, duration_s).start()
    while not dl.done:
        got = dl.wait_for(dl.available_s + 30, timeout=1.0)
        if progress_cb and duration_s:
            progress_cb(min(1.0, got / duration_s))
    dl.wait_for(0)  # kaster ved feil


class AudioDownload:
    """Henter lydsporet som 16 kHz mono WAV fortløpende i en bakgrunnstråd, slik at
    transkriberingen kan starte lenge før nedlastingen er ferdig.

    WAV-headeren skrives først med en antatt (romslig) lengde, så fila kan leses
    stykkevis mens den skrives (f.eks. med wave-modulen); når nedlastingen er ferdig,
    rettes headeren til riktig lengde."""

    SR = 16000

    def __init__(self, hls_url: str, out_wav: Path, expected_s: float | None = None):
        self.hls_url, self.out_wav = hls_url, Path(out_wav)
        self.expected_s = float(expected_s or 4 * 3600)
        self._bytes = 0
        self.done = False
        self.error: str | None = None
        self._cond = threading.Condition()
        self._proc: subprocess.Popen | None = None
        self._stopped = False
        self._feed_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="bannefilter-lyd", daemon=True)

    # -- offentlig -----------------------------------------------------------
    WORKERS = 8           # samtidige nedlastinger av biter (mye raskere enn én og én)

    def start(self) -> "AudioDownload":
        from .stream import Source, StreamError
        try:
            src = Source(self.hls_url)
            self._segments = [u for u, _, _ in src.variant(src.lowest()).segments]
        except StreamError as e:
            raise NrkError(f"Kunne ikke lese strømmen fra NRK: {e}") from e
        if not self._segments:
            raise NrkError("Strømmen fra NRK er tom")
        try:  # noen programmer har også et Dolby-spor (AC-3); bruk AAC-sporet
            from .stream import aac_index, fetch
            self._first = fetch(self._segments[0], timeout=20)   # gjenbrukes i _feed
            self._aac = aac_index(self._first)
        except Exception:  # noqa: BLE001
            self._aac = 0
        self.out_wav.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.out_wav, "wb")
        self._f.write(self._header(int((self.expected_s + 120) * self.SR)))
        self._f.flush()
        self._thread.start()
        return self

    @property
    def available_s(self) -> float:
        with self._cond:
            return self._bytes / 2 / self.SR

    def wait_for(self, t: float, timeout: float | None = None) -> float:
        """Venter til minst t sekunder er lastet ned (eller nedlastingen er ferdig).
        Returnerer tilgjengelig lengde. Kaster NrkError hvis nedlastingen feilet."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._bytes / 2 / self.SR < t and not self.done:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    break
                self._cond.wait(left if left is not None else 1.0)
            if self.error:
                raise NrkError(self.error)
            return self._bytes / 2 / self.SR

    def stop(self) -> None:
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            self._proc.kill()

    # -- internt -------------------------------------------------------------
    def _header(self, nframes: int) -> bytes:
        data = nframes * 2
        return (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE" + b"fmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, self.SR, self.SR * 2, 2, 16)
                + b"data" + struct.pack("<I", data))

    def _fetch(self, url: str) -> bytes:
        from .stream import StreamError, fetch
        first = getattr(self, "_first", None)
        if first is not None and url == self._segments[0]:
            self._first = None
            return first
        for attempt in range(4):
            if self._stopped:
                raise NrkError("avbrutt")
            try:
                return fetch(url, timeout=20)
            except StreamError:
                if attempt == 3:
                    raise
                time.sleep(1.0 + attempt)
        raise NrkError("uventet")

    def _feed(self) -> None:
        """Henter bitene parallelt og skriver dem i riktig rekkefølge til ffmpeg."""
        from concurrent.futures import ThreadPoolExecutor
        try:
            with ThreadPoolExecutor(self.WORKERS, thread_name_prefix="bannefilter-bit") as ex:
                pending = []
                it = iter(self._segments)
                for url in it:
                    pending.append(ex.submit(self._fetch, url))
                    if len(pending) >= self.WORKERS * 2:
                        break
                while pending:
                    data = pending.pop(0).result()
                    self._proc.stdin.write(data)
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append(ex.submit(self._fetch, nxt))
        except Exception as e:  # noqa: BLE001
            self._feed_error = f"Nedlasting av lyd feilet: {e}"
            self._stopped = True
        finally:
            try:
                self._proc.stdin.close()
            except OSError:
                pass

    def _run(self) -> None:
        cmd = ["ffmpeg", "-loglevel", "error", "-nostats", "-probesize", "64M",
               "-analyzeduration", "30M", "-f", "mpegts", "-i", "pipe:0",
               "-map", f"0:a:{getattr(self, '_aac', 0)}", "-vn", "-ac", "1", "-ar", str(self.SR),
               "-f", "s16le", "pipe:1"]
        err = b""
        t0 = time.monotonic()
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE)
            feeder = threading.Thread(target=self._feed, name="bannefilter-lyd-inn", daemon=True)
            feeder.start()
            errbuf = []
            errt = threading.Thread(target=lambda: errbuf.append(self._proc.stderr.read()), daemon=True)
            errt.start()
            while True:
                chunk = self._proc.stdout.read(64 * 1024)
                if not chunk:
                    break
                self._f.write(chunk)
                self._f.flush()
                with self._cond:
                    self._bytes += len(chunk)
                    self._cond.notify_all()
            rc = self._proc.wait()
            feeder.join()
            errt.join(timeout=5)
            err = b"".join(errbuf)
            if self._feed_error:
                self.error = self._feed_error
            elif rc != 0 or self._bytes == 0:
                self.error = f"Nedlasting av lyd feilet: {err.decode('utf-8', 'replace').strip()[-300:]}"
            else:  # riktig lengde i headeren
                self._f.seek(0)
                self._f.write(self._header(self._bytes // 2))
                secs = self._bytes / 2 / self.SR
                dt = time.monotonic() - t0
                log.info("Lyd hentet: %.0f s på %.1f s (%.0fx sanntid)", secs, dt, secs / dt if dt else 0)
        except Exception as e:  # noqa: BLE001 – rapporteres via .error
            self.error = f"Nedlasting av lyd feilet: {e}"
        finally:
            self._f.close()
            with self._cond:
                self.done = True
                self._cond.notify_all()
