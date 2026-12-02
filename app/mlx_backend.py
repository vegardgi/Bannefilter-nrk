"""Transkribering med MLX (Apples GPU-rammeverk) – mange ganger raskere enn CPU på Mac.

NB-Whisper verbatim finnes ikke ferdig i MLX-format, så modellen konverteres fra
Hugging Face-vektene første gang (tar et par minutter, lagres i HF-cachen).
Taledeteksjon (Silero VAD) lånes fra faster-whisper, slik at partier uten tale
hoppes over akkurat som i CPU-varianten.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import platform
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("bannefilter.mlx")

SR = 16000
_lock = threading.Lock()
_model_dir: str | None = None


def available() -> bool:
    """MLX brukes på Mac med Apple Silicon når pakken finnes (kan slås av med
    BANNEFILTER_BACKEND=cpu, eller tvinges med BANNEFILTER_BACKEND=mlx)."""
    choice = os.environ.get("BANNEFILTER_BACKEND", "auto").lower()
    if choice == "cpu":
        return False
    if choice != "mlx" and not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        return False
    try:
        import mlx.core  # noqa: F401
        import mlx_whisper  # noqa: F401
    except Exception as e:  # noqa: BLE001
        log.info("MLX ikke tilgjengelig (%s) – bruker CPU", e)
        return False
    return True


# ---------------------------------------------------------------------------
# Konvertering Hugging Face (transformers) -> mlx-whisper
# ---------------------------------------------------------------------------

def _remap(k: str) -> str | None:
    k = k.removeprefix("model.")
    if k == "encoder.embed_positions.weight":
        return None  # lagres for seg (se convert): mlx-whisper har den ikke som parameter
    reps = [
        ("decoder.embed_positions.weight", "decoder.positional_embedding"),
        ("decoder.embed_tokens", "decoder.token_embedding"),
        ("encoder.layer_norm", "encoder.ln_post"),
        ("decoder.layer_norm", "decoder.ln"),
        (".layers.", ".blocks."),
        (".self_attn_layer_norm", ".attn_ln"),
        (".encoder_attn_layer_norm", ".cross_attn_ln"),
        (".final_layer_norm", ".mlp_ln"),
        (".self_attn.", ".attn."),
        (".encoder_attn.", ".cross_attn."),
        (".q_proj", ".query"), (".k_proj", ".key"), (".v_proj", ".value"), (".out_proj", ".out"),
        (".fc1", ".mlp1"), (".fc2", ".mlp2"),
    ]
    for a, b in reps:
        k = k.replace(a, b)
    return k


def convert(hf_dir: str | Path, out_dir: str | Path, dtype: str = "float16") -> Path:
    """Konverterer en Hugging Face Whisper-modell (safetensors) til mlx-whisper-format."""
    import mlx.core as mx
    from safetensors import safe_open

    hf_dir, out_dir = Path(hf_dir), Path(out_dir)
    cfg = json.loads((hf_dir / "config.json").read_text())
    dims = {
        "n_mels": cfg["num_mel_bins"], "n_audio_ctx": cfg["max_source_positions"],
        "n_audio_state": cfg["d_model"], "n_audio_head": cfg["encoder_attention_heads"],
        "n_audio_layer": cfg["encoder_layers"], "n_vocab": cfg["vocab_size"],
        "n_text_ctx": cfg["max_target_positions"], "n_text_state": cfg["d_model"],
        "n_text_head": cfg["decoder_attention_heads"], "n_text_layer": cfg["decoder_layers"],
    }
    mdt = getattr(mx, dtype)
    weights: dict = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(hf_dir / "model*.safetensors")))
    if not files:
        raise RuntimeError(f"Fant ingen safetensors-filer i {hf_dir}")
    for f in files:
        with safe_open(f, "np") as sf:
            for k in sf.keys():
                nk = _remap(k)
                if nk is None:
                    # NB-Whisper har trent videre på koderens posisjonsinnkoding, så den
                    # avviker fra standard-sinusene mlx-whisper ellers regner ut.
                    np.save(out_dir / "encoder_positional_embedding.npy", sf.get_tensor(k))
                    continue
                v = sf.get_tensor(k)
                if nk.endswith(("conv1.weight", "conv2.weight")):
                    v = v.transpose(0, 2, 1)  # torch (ut, inn, k) -> mlx (ut, k, inn)
                weights[nk] = mx.array(v).astype(mdt)
    try:  # tidsjusteringshoder for ordtidskoder (fra modellens generation_config)
        gen = json.loads((hf_dir / "generation_config.json").read_text())
        if gen.get("alignment_heads"):
            weights["alignment_heads"] = mx.array(np.array(gen["alignment_heads"], dtype=np.int32))
    except (OSError, ValueError):
        pass
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "weights.part.safetensors"
    mx.save_safetensors(str(tmp), weights)
    (out_dir / "config.json").write_text(json.dumps(dims))
    os.replace(tmp, out_dir / "weights.safetensors")
    return out_dir


def _dtype() -> str:
    return os.environ.get("BANNEFILTER_MLX_DTYPE", "float16")


def model_dir(repo: str) -> str:
    """Sti til MLX-modellen; konverterer fra Hugging Face første gang."""
    global _model_dir
    with _lock:
        if _model_dir:
            return _model_dir
        if Path(repo).exists() and (Path(repo) / "weights.safetensors").exists():
            _model_dir = str(repo)
            return _model_dir
        from huggingface_hub import snapshot_download
        cache = Path(os.environ.get("BANNEFILTER_MLX_CACHE",
                                    Path.home() / ".cache" / "bannefilter" / "mlx"))
        out = cache / f"{repo.replace('/', '--')}-{_dtype()}"
        if not (out / "weights.safetensors").exists():
            log.info("Konverterer %s til MLX (første gang, tar litt tid) …", repo)
            hf = snapshot_download(repo, allow_patterns=["model*.safetensors", "config.json", "generation_config.json"])
            convert(hf, out, dtype=_dtype())
            log.info("MLX-modell klar: %s", out)
        _model_dir = str(out)
        return _model_dir


# ---------------------------------------------------------------------------
# Transkribering
# ---------------------------------------------------------------------------

def _load(path: str) -> None:
    """Laster modellen i mlx-whisper sin cache og setter inn modellens egen
    posisjonsinnkoding for koderen."""
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder
    dtype = mx.float16 if _dtype() == "float16" else mx.float32
    if ModelHolder.model is not None and ModelHolder.model_path == path:
        return
    model = ModelHolder.get_model(path, dtype)
    pe = Path(path) / "encoder_positional_embedding.npy"
    if pe.exists():
        model.encoder._positional_embedding = mx.array(np.load(pe)).astype(dtype)

def decode(speech: np.ndarray, repo: str) -> list[dict]:
    """Dekoder ≤ 30 s tale med mlx-whisper (grådig, uten segment-tidsmerker).
    Tider er lokale (sekunder i `speech`). VAD og gruppering gjøres i transcribe.py."""
    import mlx_whisper

    path = model_dir(repo)
    _load(path)
    res = mlx_whisper.transcribe(
        np.asarray(speech, dtype=np.float32), path_or_hf_repo=path, language="no",
        task="transcribe", word_timestamps=True, condition_on_previous_text=False,
        verbose=None, temperature=0.0, without_timestamps=True,
        fp16=_dtype() == "float16",
    )
    return [{"text": s.get("text", "").strip(),
             "words": [{"w": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"]),
                        "p": float(w.get("probability", 1.0))} for w in (s.get("words") or [])]}
            for s in res.get("segments", [])]
