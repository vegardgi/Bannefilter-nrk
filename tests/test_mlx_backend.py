"""Tester for app.mlx_backend: nøkkel-oversettelse, valg av backend, konvertering av
Hugging Face-Whisper til mlx-whisper-format (sammenlignet med transformers) og
transcribe_window (VAD + tidskoder tilbake til original tidslinje)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from app import mlx_backend


# ------------------------------------------------------------------- _remap
@pytest.mark.parametrize("hf, mlx", [
    # koder
    ("model.encoder.conv1.weight", "encoder.conv1.weight"),
    ("model.encoder.conv1.bias", "encoder.conv1.bias"),
    ("model.encoder.conv2.weight", "encoder.conv2.weight"),
    ("model.encoder.conv2.bias", "encoder.conv2.bias"),
    ("model.encoder.layer_norm.weight", "encoder.ln_post.weight"),
    ("model.encoder.layer_norm.bias", "encoder.ln_post.bias"),
    ("model.encoder.layers.0.self_attn.q_proj.weight", "encoder.blocks.0.attn.query.weight"),
    ("model.encoder.layers.0.self_attn.q_proj.bias", "encoder.blocks.0.attn.query.bias"),
    ("model.encoder.layers.1.self_attn.k_proj.weight", "encoder.blocks.1.attn.key.weight"),
    ("model.encoder.layers.2.self_attn.v_proj.weight", "encoder.blocks.2.attn.value.weight"),
    ("model.encoder.layers.2.self_attn.v_proj.bias", "encoder.blocks.2.attn.value.bias"),
    ("model.encoder.layers.3.self_attn.out_proj.weight", "encoder.blocks.3.attn.out.weight"),
    ("model.encoder.layers.3.self_attn.out_proj.bias", "encoder.blocks.3.attn.out.bias"),
    ("model.encoder.layers.0.self_attn_layer_norm.weight", "encoder.blocks.0.attn_ln.weight"),
    ("model.encoder.layers.0.self_attn_layer_norm.bias", "encoder.blocks.0.attn_ln.bias"),
    ("model.encoder.layers.0.fc1.weight", "encoder.blocks.0.mlp1.weight"),
    ("model.encoder.layers.0.fc2.bias", "encoder.blocks.0.mlp2.bias"),
    ("model.encoder.layers.0.final_layer_norm.weight", "encoder.blocks.0.mlp_ln.weight"),
    ("model.encoder.layers.31.final_layer_norm.bias", "encoder.blocks.31.mlp_ln.bias"),
    # dekoder
    ("model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"),
    ("model.decoder.embed_positions.weight", "decoder.positional_embedding"),   # ingen «.weight»
    ("model.decoder.layer_norm.weight", "decoder.ln.weight"),
    ("model.decoder.layer_norm.bias", "decoder.ln.bias"),
    ("model.decoder.layers.0.self_attn.q_proj.weight", "decoder.blocks.0.attn.query.weight"),
    ("model.decoder.layers.0.self_attn.k_proj.weight", "decoder.blocks.0.attn.key.weight"),
    ("model.decoder.layers.0.self_attn.v_proj.bias", "decoder.blocks.0.attn.value.bias"),
    ("model.decoder.layers.0.self_attn.out_proj.weight", "decoder.blocks.0.attn.out.weight"),
    ("model.decoder.layers.0.self_attn_layer_norm.weight", "decoder.blocks.0.attn_ln.weight"),
    ("model.decoder.layers.1.encoder_attn.q_proj.weight", "decoder.blocks.1.cross_attn.query.weight"),
    ("model.decoder.layers.1.encoder_attn.k_proj.weight", "decoder.blocks.1.cross_attn.key.weight"),
    ("model.decoder.layers.1.encoder_attn.v_proj.weight", "decoder.blocks.1.cross_attn.value.weight"),
    ("model.decoder.layers.1.encoder_attn.out_proj.bias", "decoder.blocks.1.cross_attn.out.bias"),
    ("model.decoder.layers.1.encoder_attn_layer_norm.weight", "decoder.blocks.1.cross_attn_ln.weight"),
    ("model.decoder.layers.1.encoder_attn_layer_norm.bias", "decoder.blocks.1.cross_attn_ln.bias"),
    ("model.decoder.layers.1.fc1.weight", "decoder.blocks.1.mlp1.weight"),
    ("model.decoder.layers.1.fc2.weight", "decoder.blocks.1.mlp2.weight"),
    ("model.decoder.layers.1.final_layer_norm.bias", "decoder.blocks.1.mlp_ln.bias"),
])
def test_remap_all_key_kinds(hf, mlx):
    assert mlx_backend._remap(hf) == mlx


def test_remap_encoder_positions_are_stored_separately():
    # None = «ikke en parameter i mlx-whisper» (convert lagrer den som .npy)
    assert mlx_backend._remap("model.encoder.embed_positions.weight") is None
    assert mlx_backend._remap("encoder.embed_positions.weight") is None


def test_remap_without_model_prefix_gives_same_result():
    for k in ("encoder.layers.0.fc1.weight", "decoder.layers.2.encoder_attn_layer_norm.bias",
              "decoder.embed_positions.weight"):
        assert mlx_backend._remap(k) == mlx_backend._remap("model." + k)


def test_remap_only_removes_leading_model_prefix():
    assert mlx_backend._remap("proj_out.weight") == "proj_out.weight"   # urørt (ikke lagret når bundet)


# ---------------------------------------------------------------- available()
@pytest.fixture
def fake_mlx(monkeypatch):
    for name in ("mlx", "mlx.core", "mlx_whisper"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))


def set_platform(monkeypatch, system, machine):
    monkeypatch.setattr(mlx_backend.platform, "system", lambda: system)
    monkeypatch.setattr(mlx_backend.platform, "machine", lambda: machine)


@pytest.mark.parametrize("env, system, machine, expected", [
    (None, "Darwin", "arm64", True),
    ("auto", "Darwin", "arm64", True),
    ("AUTO", "Darwin", "arm64", True),
    ("bla", "Darwin", "arm64", True),          # ukjent verdi = auto
    ("cpu", "Darwin", "arm64", False),         # slått av
    ("CPU", "Darwin", "arm64", False),
    (None, "Linux", "x86_64", False),          # auto: bare Apple Silicon
    (None, "Darwin", "x86_64", False),
    (None, "Linux", "aarch64", False),
    ("mlx", "Linux", "x86_64", True),          # tvunget
    ("MLX", "Darwin", "x86_64", True),
])
def test_available_env_and_platform(monkeypatch, fake_mlx, env, system, machine, expected):
    set_platform(monkeypatch, system, machine)
    if env is None:
        monkeypatch.delenv("BANNEFILTER_BACKEND", raising=False)
    else:
        monkeypatch.setenv("BANNEFILTER_BACKEND", env)
    assert mlx_backend.available() is expected


@pytest.mark.parametrize("missing", ["mlx_whisper", "mlx.core"])
def test_available_false_when_package_missing(monkeypatch, fake_mlx, missing):
    set_platform(monkeypatch, "Darwin", "arm64")
    monkeypatch.setenv("BANNEFILTER_BACKEND", "mlx")
    monkeypatch.setitem(sys.modules, missing, None)      # None i sys.modules gir ImportError
    assert mlx_backend.available() is False


def test_available_cpu_choice_does_not_even_import(monkeypatch):
    set_platform(monkeypatch, "Darwin", "arm64")
    monkeypatch.setenv("BANNEFILTER_BACKEND", "cpu")
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    assert mlx_backend.available() is False


# ------------------------------------------------------- transcribe_window
@pytest.fixture
def fake_pipeline(monkeypatch):
    """Falsk modell/VAD/mlx_whisper slik at transcribe_window testes uten modell."""
    state = types.SimpleNamespace(chunks=[], result={"segments": []}, calls=[], loaded=[])

    monkeypatch.setattr(mlx_backend, "model_dir", lambda repo: f"/modell/{repo}")
    monkeypatch.setattr(mlx_backend, "_load", lambda path: state.loaded.append(path))

    def fake_vad(audio, opts):
        return state.chunks

    import faster_whisper.vad as vad
    monkeypatch.setattr(vad, "get_speech_timestamps", fake_vad)

    mw = types.ModuleType("mlx_whisper")

    def fake_transcribe(audio, **kw):
        state.calls.append((np.array(audio), kw))
        return state.result

    mw.transcribe = fake_transcribe
    monkeypatch.setitem(sys.modules, "mlx_whisper", mw)
    return state


SR = 16000


def _tw(audio, offset, repo):
    """Den felles transcribe.transcribe_window (VAD + gruppering) med MLX som dekoder."""
    import os
    from app import transcribe
    old = (transcribe._backend, os.environ.get("BANNEFILTER_MODEL"))
    transcribe._backend = "mlx"
    os.environ["BANNEFILTER_MODEL"] = repo
    try:
        return transcribe.transcribe_window(audio, offset)
    finally:
        transcribe._backend = old[0]
        if old[1] is None:
            os.environ.pop("BANNEFILTER_MODEL", None)
        else:
            os.environ["BANNEFILTER_MODEL"] = old[1]


def test_transcribe_window_maps_times_back_and_adds_offset(fake_pipeline, monkeypatch):
    monkeypatch.delenv("BANNEFILTER_MLX_DTYPE", raising=False)
    audio = (np.arange(20 * SR) % 100).astype(np.float32) / 100          # kjent innhold
    # tale ved 2–5 s og 10–14 s (7 s tale totalt)
    fake_pipeline.chunks = [{"start": 2 * SR, "end": 5 * SR}, {"start": 10 * SR, "end": 14 * SR}]
    fake_pipeline.result = {"segments": [
        {"start": 1.0, "end": 4.0, "text": " Hei faen ", "words": [
            {"word": " Hei", "start": 1.0, "end": 1.5, "probability": 0.9},
            {"word": " faen ", "start": 2.0, "end": 3.0, "probability": 0.5}]},   # slutter ved chunk-grensen
        {"start": 3.5, "end": 5.0, "text": "bra", "words": [
            {"word": "bra", "start": 3.5, "end": 4.0}]},                          # i chunk 2, uten probability
    ]}
    out = _tw(audio, 100.0, "NbAiLab/test")

    assert fake_pipeline.loaded == ["/modell/NbAiLab/test"]
    (speech, kw), = fake_pipeline.calls
    expected = np.concatenate([audio[2 * SR:5 * SR], audio[10 * SR:14 * SR]])
    assert speech.shape == expected.shape and np.array_equal(speech, expected)   # kun talepartiene
    assert kw["language"] == "no" and kw["word_timestamps"] is True
    assert kw["condition_on_previous_text"] is False and kw["path_or_hf_repo"] == "/modell/NbAiLab/test"
    assert kw["fp16"] is True                                                   # standard dtype

    assert [s["text"] for s in out] == ["Hei faen", "bra"]
    w = out[0]["words"]
    assert [x["w"] for x in w] == ["Hei", "faen"]                               # trimmet
    # tale-tid 1,0 → original 3,0; 2,0 → chunk 0 (2 + 2 = 4,0 → 4,0); ende 3,0 → 5,0 (chunkens slutt)
    assert w[0]["start"] == pytest.approx(100 + 3.0) and w[0]["end"] == pytest.approx(100 + 3.5)
    assert w[1]["start"] == pytest.approx(100 + 4.0) and w[1]["end"] == pytest.approx(100 + 5.0)
    assert w[0]["p"] == 0.9 and w[1]["p"] == 0.5
    b = out[1]["words"][0]
    # tale-tid 3,5 ligger i chunk 1 (starter ved 3,0 tale-tid = 10 s original): 10 + 0,5
    assert b["start"] == pytest.approx(100 + 10.5) and b["end"] == pytest.approx(100 + 11.0)
    assert b["p"] == 1.0                                                        # standard
    # segmenttid følger første/siste ord
    assert out[0]["start"] == w[0]["start"] and out[0]["end"] == w[1]["end"]
    assert out[1]["start"] == b["start"] and out[1]["end"] == b["end"]
    assert all(set(s) == {"start", "end", "text", "words"} for s in out)
    assert all(set(x) == {"w", "start", "end", "p"} for s in out for x in s["words"])


def test_transcribe_window_no_speech_returns_nothing(fake_pipeline):
    fake_pipeline.chunks = []
    assert _tw(np.zeros(5 * SR, np.float32), 0.0, "x") == []
    assert fake_pipeline.calls == []                       # modellen kjøres ikke på stillhet


def test_transcribe_window_drops_segments_without_words(fake_pipeline):
    fake_pipeline.chunks = [{"start": 4 * SR, "end": 8 * SR}]
    fake_pipeline.result = {"segments": [{"start": 0.5, "end": 2.0, "text": " ...", "words": []},
                                         {"start": 2.0, "end": 3.0, "text": "x"}]}
    assert _tw(np.zeros(10 * SR, np.float32), 10.0, "x") == []


def test_mlx_decode_uses_whole_group_without_timestamps(fake_pipeline):
    mlx_backend.decode(np.zeros(SR, np.float32), "x")
    (_, kw), = fake_pipeline.calls
    assert kw["without_timestamps"] is True and kw["temperature"] == 0.0


def test_transcribe_window_converts_input_to_float32_and_uses_dtype_env(fake_pipeline, monkeypatch):
    monkeypatch.setenv("BANNEFILTER_MLX_DTYPE", "float32")
    fake_pipeline.chunks = [{"start": 0, "end": SR}]
    _tw(np.zeros(SR, dtype=np.float64), 0.0, "x")
    speech, kw = fake_pipeline.calls[0]
    assert speech.dtype == np.float32 and kw["fp16"] is False


# ------------------------------------------------------------- model_dir
def test_model_dir_uses_existing_local_mlx_dir_and_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(mlx_backend, "_model_dir", None)
    (tmp_path / "weights.safetensors").write_bytes(b"x")
    assert mlx_backend.model_dir(str(tmp_path)) == str(tmp_path)
    assert mlx_backend.model_dir("noe/helt-annet") == str(tmp_path)      # cachet for prosessen


# ---------------------------------------------------- konvertering mot transformers
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Bitteliten tilfeldig HF-Whisper (lagret som safetensors) + dens konverterte MLX-variant."""
    pytest.importorskip("mlx_whisper")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(0)
    cfg = WhisperConfig(
        vocab_size=90, num_mel_bins=80, d_model=32,
        encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50, max_target_positions=24,
        activation_function="gelu", pad_token_id=0, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=3,
    )
    model = WhisperForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layer_norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.15 * torch.randn_like(p))
        # NB-Whisper-lignende: koderens posisjonsinnkoding er IKKE sinus (trent videre)
        model.model.encoder.embed_positions.weight.copy_(torch.randn(50, 32))
    heads = [[1, 0], [1, 2], [0, 3]]
    model.generation_config = GenerationConfig(alignment_heads=heads)
    hf_dir = tmp_path_factory.mktemp("hf")
    model.save_pretrained(hf_dir, safe_serialization=True)

    out_dir = tmp_path_factory.mktemp("mlx") / "ut"
    ret = mlx_backend.convert(hf_dir, out_dir, dtype="float32")
    return types.SimpleNamespace(model=model, hf_dir=hf_dir, out=out_dir, ret=ret, heads=heads,
                                 torch=torch, cfg=cfg)


def test_convert_writes_expected_files_and_config(tiny):
    assert tiny.ret == tiny.out
    names = sorted(p.name for p in tiny.out.iterdir())
    assert names == ["config.json", "encoder_positional_embedding.npy", "weights.safetensors"]
    assert json.loads((tiny.out / "config.json").read_text()) == {
        "n_mels": 80, "n_audio_ctx": 50, "n_audio_state": 32, "n_audio_head": 4, "n_audio_layer": 2,
        "n_vocab": 90, "n_text_ctx": 24, "n_text_state": 32, "n_text_head": 4, "n_text_layer": 2}
    pe = np.load(tiny.out / "encoder_positional_embedding.npy")
    assert pe.shape == (50, 32)
    np.testing.assert_allclose(pe, tiny.model.model.encoder.embed_positions.weight.detach().numpy())


def test_convert_weights_match_the_mlx_model_structure(tiny):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_whisper import whisper
    w = mx.load(str(tiny.out / "weights.safetensors"))
    dims = whisper.ModelDimensions(**json.loads((tiny.out / "config.json").read_text()))
    params = {k for k, _ in tree_flatten(whisper.Whisper(dims, mx.float32).parameters())}
    # alle parametre dekkes, og ingenting overskytende (bortsett fra alignment_heads)
    assert set(w) - {"alignment_heads"} == params - {"alignment_heads"}
    assert "encoder.embed_positions.weight" not in w
    assert w["encoder.conv1.weight"].shape == (32, 3, 80)       # (ut, k, inn)
    assert w["encoder.conv2.weight"].shape == (32, 3, 32)
    assert w["alignment_heads"].tolist() == tiny.heads
    assert str(w["alignment_heads"].dtype) == "mlx.core.int32"
    assert str(w["encoder.conv1.weight"].dtype) == "mlx.core.float32"
    assert not list(tiny.out.glob("*.part*"))


def test_convert_float16_and_no_generation_config(tiny, tmp_path):
    import mlx.core as mx
    hf = tmp_path / "hf"
    hf.mkdir()
    for f in ("config.json", "model.safetensors"):
        (hf / f).write_bytes((tiny.hf_dir / f).read_bytes())      # ingen generation_config.json
    out = mlx_backend.convert(hf, tmp_path / "out" / "dypt", dtype="float16")   # oppretter mapper
    w = mx.load(str(out / "weights.safetensors"))
    assert "alignment_heads" not in w
    assert str(w["decoder.ln.weight"].dtype) == "mlx.core.float16"
    assert (out / "encoder_positional_embedding.npy").exists()


def test_convert_without_safetensors_raises(tmp_path):
    pytest.importorskip("mlx.core")
    (tmp_path / "config.json").write_text(json.dumps({
        "num_mel_bins": 80, "max_source_positions": 50, "d_model": 32, "encoder_attention_heads": 4,
        "encoder_layers": 1, "vocab_size": 90, "max_target_positions": 24,
        "decoder_attention_heads": 4, "decoder_layers": 1}))
    with pytest.raises(RuntimeError, match="safetensors"):
        mlx_backend.convert(tmp_path, tmp_path / "ut")


@pytest.fixture
def clean_holder(monkeypatch):
    from mlx_whisper.transcribe import ModelHolder
    monkeypatch.setattr(ModelHolder, "model", None)
    monkeypatch.setattr(ModelHolder, "model_path", None)
    monkeypatch.setenv("BANNEFILTER_MLX_DTYPE", "float32")
    return ModelHolder


def _inputs(tiny):
    import mlx.core as mx
    rng = np.random.default_rng(1)
    mel = rng.normal(size=(1, 80, 100)).astype(np.float32)           # 100 rammer -> 50 etter conv2
    tokens = rng.integers(0, 90, size=(1, 7))
    return mel, tokens, mx.array(mel.transpose(0, 2, 1)), mx.array(tokens)


def _hf_outputs(tiny, mel, tokens):
    torch = tiny.torch
    with torch.no_grad():
        enc = tiny.model.model.encoder(torch.from_numpy(mel)).last_hidden_state.numpy()
        logits = tiny.model(input_features=torch.from_numpy(mel),
                            decoder_input_ids=torch.from_numpy(tokens)).logits.numpy()
    return enc, logits


def test_converted_model_matches_transformers(tiny, clean_holder):
    import mlx.core as mx
    mel, tokens, mel_mx, tok_mx = _inputs(tiny)
    enc_ref, logits_ref = _hf_outputs(tiny, mel, tokens)

    mlx_backend._load(str(tiny.out))                       # mlx_whisper.load_models.load_model + patch
    model = clean_holder.model
    assert clean_holder.model_path == str(tiny.out)
    enc = model.encoder(mel_mx)
    logits = model(mel_mx, tok_mx)
    mx.eval(enc, logits)
    assert np.asarray(enc).shape == enc_ref.shape
    assert np.abs(np.asarray(enc) - enc_ref).max() < 1e-3
    assert np.asarray(logits).shape == logits_ref.shape
    assert np.abs(np.asarray(logits) - logits_ref).max() < 1e-3
    assert model.alignment_heads.tolist() == tiny.heads


def test_encoder_positional_embedding_patch_is_needed(tiny, clean_holder):
    """Uten innsettingen i _load bruker mlx-whisper sinus-innkodingen, og koderen blir ulik."""
    import mlx.core as mx
    from mlx_whisper.load_models import load_model
    mel, tokens, mel_mx, _ = _inputs(tiny)
    enc_ref, _ = _hf_outputs(tiny, mel, tokens)

    unpatched = load_model(str(tiny.out), dtype=mx.float32)
    enc_bad = np.asarray(unpatched.encoder(mel_mx))
    assert np.abs(enc_bad - enc_ref).max() > 1e-2          # tydelig forskjell

    mlx_backend._load(str(tiny.out))
    enc_ok = np.asarray(clean_holder.model.encoder(mel_mx))
    assert np.abs(enc_ok - enc_ref).max() < 1e-3
    pe = np.load(tiny.out / "encoder_positional_embedding.npy")
    np.testing.assert_allclose(np.asarray(clean_holder.model.encoder._positional_embedding), pe, atol=1e-6)


def test_load_is_cached_and_reloads_for_new_path(tiny, clean_holder, tmp_path):
    mlx_backend._load(str(tiny.out))
    first = clean_holder.model
    mlx_backend._load(str(tiny.out))
    assert clean_holder.model is first                     # samme sti: ingen ny lasting
    other = mlx_backend.convert(tiny.hf_dir, tmp_path / "annen", dtype="float32")
    mlx_backend._load(str(other))
    assert clean_holder.model is not first and clean_holder.model_path == str(other)


def test_load_without_embedding_file_keeps_sinusoids(tiny, clean_holder, tmp_path):
    import mlx.core as mx
    from mlx_whisper.whisper import sinusoids
    d = tmp_path / "uten"
    d.mkdir()
    for f in ("config.json", "weights.safetensors"):
        (d / f).write_bytes((tiny.out / f).read_bytes())
    mlx_backend._load(str(d))
    got = np.asarray(clean_holder.model.encoder._positional_embedding)
    np.testing.assert_allclose(got, np.asarray(sinusoids(50, 32).astype(mx.float32)), atol=1e-6)


def test_model_dir_converts_from_hf_once_and_caches_on_disk(tiny, monkeypatch, tmp_path):
    import huggingface_hub
    calls = []

    def fake_snapshot(repo, allow_patterns=None):
        calls.append((repo, tuple(allow_patterns or ())))
        return str(tiny.hf_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setenv("BANNEFILTER_MLX_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("BANNEFILTER_MLX_DTYPE", "float32")
    monkeypatch.setattr(mlx_backend, "_model_dir", None)

    path = mlx_backend.model_dir("Org/modell-x")
    assert Path(path) == tmp_path / "cache" / "Org--modell-x-float32"
    assert (Path(path) / "weights.safetensors").exists()
    assert (Path(path) / "encoder_positional_embedding.npy").exists()
    assert calls == [("Org/modell-x", ("model*.safetensors", "config.json", "generation_config.json"))]

    monkeypatch.setattr(mlx_backend, "_model_dir", None)        # «ny prosess»: ferdig konvertert på disk
    assert mlx_backend.model_dir("Org/modell-x") == path
    assert len(calls) == 1
