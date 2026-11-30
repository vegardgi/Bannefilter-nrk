"""Lokal transkribering med ordnivå-tidskoder (NB-Whisper via faster-whisper)."""
from __future__ import annotations

import os
import threading
import wave
from pathlib import Path

# Verbatim-varianten beholder banneord og nøling i stedet for å "rydde" teksten.
DEFAULT_MODEL = "NbAiLab/nb-whisper-large-verbatim"

_model = None
_lock = threading.Lock()


def _model_path() -> str:
    m = os.environ.get("BANNEFILTER_MODEL", DEFAULT_MODEL)
    if Path(m).exists():
        return m
    # NB-Whisper-repoene har CTranslate2-modellen i undermappen ct2/
    from huggingface_hub import snapshot_download
    root = snapshot_download(m, allow_patterns=["ct2/*"])
    ct2 = Path(root) / "ct2"
    return str(ct2 if ct2.exists() else root)


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(
                _model_path(),
                device=os.environ.get("BANNEFILTER_DEVICE", "auto"),
                compute_type=os.environ.get("BANNEFILTER_COMPUTE", "int8"),
                cpu_threads=int(os.environ.get("BANNEFILTER_THREADS", "0")),
            )
            # ct2-mappen til NB-Whisper mangler preprocessor_config.json, så
            # faster-whisper antar 80 mel-bånd; large-v3-baserte modeller bruker 128.
            from faster_whisper.feature_extractor import FeatureExtractor
            n_mels = _model.model.n_mels
            if _model.feature_extractor.mel_filters.shape[0] != n_mels:
                _model.feature_extractor = FeatureExtractor(feature_size=n_mels)
        return _model


def transcribe(wav: Path, progress_cb=None) -> dict:
    """wav: 16 kHz mono s16. Returnerer {duration, segments:[{start,end,text,words:[{w,start,end,p}]}]}."""
    import numpy as np
    with wave.open(str(wav)) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    segments, info = _get_model().transcribe(
        audio,
        language="no",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,  # hopper over partier uten tale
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
        if progress_cb and info.duration:
            progress_cb(min(1.0, s.end / info.duration))
    return {"duration": info.duration, "speech_duration": info.duration_after_vad, "segments": out}
