"""Lokal transkribering med ordnivå-tidskoder (NB-Whisper via faster-whisper)."""
from __future__ import annotations

import logging
import os
import threading
import wave
from pathlib import Path

# Verbatim-varianten beholder banneord og nøling i stedet for å "rydde" teksten.
SR = 16000
DEFAULT_MODEL = "NbAiLab/nb-whisper-large-verbatim"

_model = None
_backend: str | None = None
_lock = threading.Lock()
log = logging.getLogger("bannefilter.transcribe")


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


def read_wav_window(wav: Path, t0: float, t1: float):
    """Leser [t0, t1) sekunder fra en 16 kHz mono s16 WAV som float32 (tåler at fila
    fortsatt skrives: leser bare det som finnes)."""
    import numpy as np
    with wave.open(str(wav)) as f:
        sr = f.getframerate()
        a = int(t0 * sr)
        f.setpos(min(a, f.getnframes()))
        raw = f.readframes(max(0, int(t1 * sr) - a))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def backend() -> str:
    """"mlx" (Apple-GPU på Mac) eller "cpu" (faster-whisper)."""
    global _backend
    if _backend is None:
        from . import mlx_backend
        _backend = "mlx" if mlx_backend.available() else "cpu"
        log.info("Transkriberer med %s", "MLX (Apple-GPU)" if _backend == "mlx" else "faster-whisper (CPU)")
    return _backend


def warm_up() -> None:
    """Laster modellen i forkant (kalles ved oppstart), så første program starter raskere."""
    try:
        if backend() == "mlx":
            from . import mlx_backend
            import numpy as np
            mlx_backend.decode(np.zeros(16000, dtype=np.float32), _mlx_repo())
        else:
            _get_model()
    except Exception:  # noqa: BLE001
        log.exception("Kunne ikke forhåndslaste talemodellen")


def _mlx_repo() -> str:
    m = os.environ.get("BANNEFILTER_MODEL", DEFAULT_MODEL)
    # En lokal ct2-mappe (CPU-format) kan ikke brukes av MLX; bruk standardmodellen da.
    return DEFAULT_MODEL if Path(m).exists() and not (Path(m) / "weights.safetensors").exists() else m


GROUP_S = 30.0   # maks tale per dekoding (Whispers eget vindu)


def group_chunks(chunks: list[dict], max_samples: float) -> list[list[dict]]:
    """Samler påfølgende tale-biter (sample-intervaller fra VAD) i grupper på maks
    max_samples tale. En enkelt for lang bit deles."""
    groups: list[list[dict]] = []
    cur: list[dict] = []
    n = 0
    for c in chunks:
        a, b = int(c["start"]), int(c["end"])
        while b - a > max_samples:
            if cur:
                groups.append(cur)
                cur, n = [], 0
            groups.append([{"start": a, "end": a + int(max_samples)}])
            a += int(max_samples)
        if cur and n + (b - a) > max_samples:
            groups.append(cur)
            cur, n = [], 0
        if b > a:
            cur.append({"start": a, "end": b})
            n += b - a
    if cur:
        groups.append(cur)
    return groups


def transcribe_groups(audio, offset_s: float):
    """Transkriberer et utsnitt (float32, 16 kHz) gruppe for gruppe.

    Tale finnes med VAD og samles i grupper på maks 30 s som dekodes hver for seg
    (WhisperX-metoden). Vanlig sekvensiell dekoding over sammenklemt tale hoppet i
    våre målinger av og til over et halvt minutt tale – også med banneord.

    Gir én dict per gruppe etter hvert som de blir ferdige:
    {"start", "end" (programtid for gruppens tale), "last" (siste gruppe),
     "segments": [{start, end, text, words:[{w, start, end, p}]}]}.
    Grensene mellom grupper ligger i pauser, så alt før en ferdig gruppes slutt er
    trygt å strømme selv om resten av utsnittet ikke er transkribert ennå."""
    import numpy as np
    from faster_whisper.vad import SpeechTimestampsMap, VadOptions, get_speech_timestamps

    audio = np.asarray(audio, dtype=np.float32)
    chunks = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
    if backend() == "mlx":
        from . import mlx_backend
        decode = lambda x: mlx_backend.decode(x, _mlx_repo())  # noqa: E731
    else:
        decode = _decode_cpu
    groups = group_chunks(chunks, GROUP_S * SR)
    for gi, group in enumerate(groups):
        speech = np.concatenate([audio[c["start"]:c["end"]] for c in group])
        tmap = SpeechTimestampsMap(group, SR)
        segs = []
        for seg in decode(speech):
            words = []
            for w in seg["words"]:
                ci = tmap.get_chunk_index(w["start"])
                words.append({"w": w["w"], "p": w["p"],
                              "start": tmap.get_original_time(w["start"], ci) + offset_s,
                              "end": tmap.get_original_time(w["end"], ci, is_end=True) + offset_s})
            if words:
                segs.append({"start": words[0]["start"], "end": words[-1]["end"],
                             "text": seg["text"], "words": words})
        yield {"start": group[0]["start"] / SR + offset_s, "end": group[-1]["end"] / SR + offset_s,
               "last": gi == len(groups) - 1, "segments": segs}


def transcribe_window(audio, offset_s: float) -> list[dict]:
    """Som transcribe_groups, men samlet: alle segmenter i utsnittet."""
    return [s for g in transcribe_groups(audio, offset_s) for s in g["segments"]]


def _decode_cpu(speech) -> list[dict]:
    """Dekoder ≤ 30 s tale med faster-whisper. Tider er lokale (sekunder i `speech`)."""
    segments, _ = _get_model().transcribe(
        speech,
        language="no",
        beam_size=int(os.environ.get("BANNEFILTER_BEAM", "1")),
        # Ingen nye forsøk med høyere temperatur: kostet over dobbelt så lang tid i
        # musikkpartier og ga samme ord i våre målinger.
        temperature=0.0,
        # Uten Whispers egne segment-tidsmerker: gruppen er uansett maks 30 s, og det
        # unngår at dekodingen går i stå (målt 122 s mot 19 s for samme gruppe).
        without_timestamps=True,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    return [{"text": s.text.strip(),
             "words": [{"w": w.word.strip(), "start": w.start, "end": w.end, "p": w.probability}
                       for w in (s.words or [])]} for s in segments]
