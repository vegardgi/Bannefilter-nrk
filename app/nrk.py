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


def _best_program_map(hls_url: str) -> list[str]:
    """Velg HLS-varianten med høyest oppløsning (video + tilhørende lyd)."""
    try:
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_programs", "-of", "json", hls_url],
                            capture_output=True, text=True, timeout=120)
        best = None
        for prog in json.loads(pr.stdout).get("programs", []):
            streams = prog.get("streams", [])
            h = max((st.get("height") or 0 for st in streams if st.get("codec_type") == "video"),
                    default=0)
            has_audio = any(st.get("codec_type") == "audio" for st in streams)
            if h and has_audio and (best is None or h > best[0]):
                best = (h, prog["program_id"])
        if best:
            return ["-map", f"0:p:{best[1]}:v:0", "-map", f"0:p:{best[1]}:a:0"]
    except (ValueError, KeyError, subprocess.SubprocessError):
        pass
    return ["-map", "0:v:0", "-map", "0:a:0"]


def download_media(hls_url: str, out_mp4: Path, progress_cb=None) -> None:
    """Laster ned beste video + lyd fra HLS uten omkoding."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_suffix(".part.mp4")
    total = 0.0
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
           "-i", hls_url, *_best_program_map(hls_url), "-c", "copy",
           "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(tmp)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if progress_cb:
        try:
            pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", hls_url], capture_output=True, text=True, timeout=60)
            total = float(pr.stdout.strip() or 0)
        except (ValueError, subprocess.SubprocessError):
            total = 0.0
    for line in p.stdout:
        if progress_cb and total and line.startswith("out_time_us="):
            try:
                progress_cb(min(1.0, int(line.split("=")[1]) / 1e6 / total))
            except ValueError:
                pass
    err = p.stderr.read()
    if p.wait() != 0:
        tmp.unlink(missing_ok=True)
        raise NrkError(f"Nedlasting feilet: {err.strip()[-300:]}")
    tmp.replace(out_mp4)


def extract_wav16k(src_media: Path, out_wav: Path) -> None:
    """16 kHz mono WAV til transkribering."""
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_media),
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise NrkError(f"Kunne ikke hente ut lydsporet: {r.stderr.strip()[-300:]}")
