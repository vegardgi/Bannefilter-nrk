"""Henting av NRK TV-programmer: program-ID, manifest (med DRM-sjekk) og nedlasting."""
from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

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
    """Henter kun lydsporet fra HLS-strømmen (laveste videovariant, minst trafikk)
    og skriver 16 kHz mono WAV for transkribering. Ingen video lagres."""
    from .stream import Source, StreamError
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        src = Source(hls_url)
        url = src.variants[src.lowest()].url
    except StreamError as e:
        raise NrkError(f"Kunne ikke lese strømmen fra NRK: {e}") from e
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
           "-i", url, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", "-f", "wav", str(out_wav)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in p.stdout:
        if progress_cb and duration_s and line.startswith("out_time_us="):
            try:
                progress_cb(min(1.0, int(line.split("=")[1]) / 1e6 / duration_s))
            except ValueError:
                pass
    err = p.stderr.read()
    if p.wait() != 0:
        out_wav.unlink(missing_ok=True)
        raise NrkError(f"Nedlasting av lyd feilet: {err.strip()[-300:]}")
