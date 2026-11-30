#!/usr/bin/env python3
"""Proof of concept: NRK-lenke -> lyd -> ordnivå-transkripsjon -> banneord-treff.

Bruk:
    python poc/poc.py https://tv.nrk.no/serie/17/sesong/1/episode/MYNT17000118 \
        --model /sti/til/nb-whisper-large-verbatim/ct2 --out data/poc

Skriver <out>/<id>.wav, <id>.transcript.json og <id>.hits.json, og
rapporterer tidsbruk per steg.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PSAPI = "https://psapi.nrk.no"
# NRK-program-ID-er: fire bokstaver + åtte sifre (f.eks. MYNT17000118)
ID_RE = re.compile(r"\b([A-Z]{4}\d{8})\b", re.I)


class NrkError(RuntimeError):
    pass


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise NrkError(f"NRK svarte {e.code} for {url}") from e


def resolve_program_id(url: str) -> str:
    m = ID_RE.search(url)
    if m:
        return m.group(1).upper()
    # Lenker uten ID (f.eks. /program/<slug> eller /serie/<slug>): les siden.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", "replace")
    m = re.search(r'prf(?:Id)?["\':=\s]+([A-Z]{4}\d{8})', html) or ID_RE.search(html)
    if not m:
        raise NrkError("Fant ingen program-ID i lenken")
    return m.group(1).upper()


def fetch_manifest(program_id: str) -> dict:
    """Returnerer {id, title, duration, hls_url}. Feiler tydelig ved DRM/geoblokk."""
    d = _get_json(f"{PSAPI}/playback/manifest/program/{program_id}")
    if d.get("playability") != "playable":
        np = d.get("nonPlayable") or {}
        raise NrkError(
            f"Kan ikke spilles av: {np.get('endUserMessage') or np.get('reason') or 'ukjent årsak'}"
        )
    if d.get("streamingMode") != "onDemand":
        raise NrkError("Direktesendinger støttes ikke")
    assets = d["playable"]["assets"]
    clear = [
        a for a in assets
        if a.get("format") == "HLS" and not a.get("encrypted")
        and a.get("encryptionScheme", "none") == "none"
    ]
    if not clear:
        schemes = sorted({a.get("encryptionScheme", "?") for a in assets})
        raise NrkError(f"Strømmen er DRM-beskyttet ({', '.join(schemes)}) og kan ikke behandles")
    title = (d.get("statistics", {}).get("qualityOfExperience", {}) or {}).get("title") or program_id
    return {"id": program_id, "title": title, "hls_url": clear[0]["url"],
            "duration": d["playable"].get("duration")}


def download_audio(hls_url: str, wav: Path) -> None:
    """Henter kun lydsporet (16 kHz mono) rett fra HLS med ffmpeg."""
    wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", hls_url,
         "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
    )


def _fix_mels(model) -> None:
    """NB-Whisper sin ct2-mappe mangler preprocessor_config.json, så faster-whisper
    antar 80 mel-bånd selv om large-v3-baserte modeller bruker 128."""
    from faster_whisper.feature_extractor import FeatureExtractor
    n = model.model.n_mels
    if model.feature_extractor.mel_filters.shape[0] != n:
        model.feature_extractor = FeatureExtractor(feature_size=n)


def transcribe(wav: Path, model_path: str, compute_type: str, threads: int) -> dict:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_path, device="auto", compute_type=compute_type,
                         cpu_threads=threads)
    _fix_mels(model)
    # Les WAV selv (16 kHz mono s16) i stedet for via PyAV.
    import wave
    import numpy as np
    with wave.open(str(wav)) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    segments, info = model.transcribe(
        audio,
        language="no",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
    )
    out = []
    for s in segments:
        out.append({
            "start": s.start, "end": s.end, "text": s.text.strip(),
            "words": [{"w": w.word.strip(), "start": w.start, "end": w.end, "p": w.probability}
                      for w in (s.words or [])],
        })
        print(f"  [{s.start:7.1f}] {s.text.strip()}", flush=True)
    return {"duration": info.duration, "speech_duration": info.duration_after_vad,
            "segments": out}


# --- ordliste -------------------------------------------------------------
# "stem": treffer hvor som helst i ordet (bøyninger + sammensetninger)
# "exact": kun hele ordet (for korte/tvetydige ord)
DEFAULT_WORDLIST = {
    "stem": [
        "faen", "fanken", "fader", "jævl", "jævel", "helvete", "hælvete", "helsike",
        "satan", "fitte", "kukk", "mørkuk", "pikk", "dritt", "drit", "ræv", "rasshøl",
        "rævhøl", "hestkuk", "forbann", "fuck", "føkk", "fakk", "shit", "bitch",
        "hore", "kødd", "pule", "pult", "bæsj", "piss", "søren", "pokker", "dæven",
        "herreg", "herregud",
    ],
    "exact": ["fy", "fan", "fæn", "fæl", "kuk", "kuken", "ræva", "hore", "hora", "føkk",
              "dust", "idiot", "tispe", "svin"],
    # ord som inneholder en stamme, men ikke er banning
    "allow": ["pikkolo", "skritt", "fritt", "forfader", "faderen", "fader", "pissoar",
              "drite", "fy", "fæl", "dust", "idiot", "svin"],
}


def normalize(word: str) -> str:
    return re.sub(r"[^a-zæøåäöé]", "", word.lower())


def find_hits(transcript: dict, wl: dict = DEFAULT_WORDLIST) -> list[dict]:
    allow = set(wl.get("allow", []))
    exact = set(wl.get("exact", [])) - allow
    stems = wl.get("stem", [])
    hits = []
    for si, seg in enumerate(transcript["segments"]):
        for w in seg["words"]:
            n = normalize(w["w"])
            if not n or n in allow:
                continue
            rule = n if n in exact else next((s for s in stems if s in n), None)
            if rule:
                hits.append({"word": w["w"], "norm": n, "rule": rule,
                             "start": round(w["start"], 3), "end": round(w["end"], 3),
                             "p": round(w["p"], 3), "segment": si, "context": seg["text"]})
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--model", required=True, help="sti til CTranslate2-modell (NB-Whisper)")
    ap.add_argument("--out", default="data/poc")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    timing = {}

    t = time.time()
    try:
        pid = resolve_program_id(a.url)
        man = fetch_manifest(pid)
    except NrkError as e:
        print(f"FEIL: {e}", file=sys.stderr)
        return 2
    timing["manifest_s"] = time.time() - t
    print(f"{man['id']}: {man['title']} ({man['duration']}) – ingen DRM")

    wav = out / f"{pid}.wav"
    t = time.time()
    if not wav.exists():
        download_audio(man["hls_url"], wav)
    timing["download_audio_s"] = time.time() - t

    tj = out / f"{pid}.transcript.json"
    t = time.time()
    if tj.exists():
        tr = json.loads(tj.read_text())
    else:
        tr = transcribe(wav, a.model, a.compute_type, a.threads)
        tr["program"] = man
        tj.write_text(json.dumps(tr, ensure_ascii=False, indent=1))
    timing["transcribe_s"] = time.time() - t

    hits = find_hits(tr)
    (out / f"{pid}.hits.json").write_text(json.dumps(hits, ensure_ascii=False, indent=1))
    print(f"\n{len(hits)} treff:")
    for h in hits:
        print(f"  {h['start']:7.2f}-{h['end']:7.2f}  {h['word']:<14} p={h['p']:.2f}  «{h['context']}»")
    print("\nTidsbruk:", json.dumps({k: round(v, 1) for k, v in timing.items()}))
    (out / f"{pid}.timing.json").write_text(json.dumps(timing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
