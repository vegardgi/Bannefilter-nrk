"""Tester for app/align.py uten nettverk og uten ekte wav2vec2-modell.

Vinduslogikk, tokenisering og fallback testes rent. Ende-til-ende-testene bruker en
falsk CTC-modell: WAV-fila koder «hvilket token som uttales» i hver 20 ms-ramme,
og den falske modellen gjør det om til log-sannsynligheter. Selve
torchaudio.functional.forced_align er ekte (hoppes over om torch mangler).
"""
from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from app import align
from app.align import Word

VOCAB = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
VOCAB.update({"å": 27, "æ": 28, "ø": 29, "|": 0, "[UNK]": 30, "[PAD]": 31})
BLANK = 31
FRAME = 320  # samples per 20 ms


# ------------------------------------------------------------------ tekst

@pytest.mark.parametrize("n,expected", [
    (0, "null"), (7, "sju"), (21, "tjueen"), (40, "førti"), (100, "hundre"),
    (101, "hundreogen"), (250, "tohundreogfemti"), (1990, "nittennitti"),
    (2000, "totusen"), (2024, "totusenogtjuefire"), (1000, "tusen"),
])
def test_number_words(n, expected):
    assert align.number_words(n) == expected


@pytest.mark.parametrize("word,expected", [
    ("Faen", "faen"), ("tinder-time", "tindertime"), ("café", "cafe"),
    ("jævla!", "jævla"), ("100", "hundre"), ("Smørbrød", "smørbrød"),
    ("mötley", "møtley"), ("Å", "å"), ("…", ""), ("4b", "fireb"),
])
def test_normalize_word(word, expected):
    assert align.normalize_word(word) == expected


def test_tokenize_skips_unknown():
    vocab = {"a": 1, "b": 2}
    assert align.tokenize_word("ab-c", vocab) == [1, 2]
    assert align.tokenize_word("???", vocab) == []


def test_word_variants_english():
    assert align.word_variants("shit")[0] == "shit"
    assert "sjit" in align.word_variants("shit")
    assert {"fakk", "føkk"} <= set(align.word_variants("fuck"))
    assert "bitsj" in align.word_variants("bitch")
    assert align.word_variants("faen") == ["faen"]
    assert align.word_variants("!!") == []


def test_build_targets_skips_empty_words_and_adds_separators():
    words = [Word(0, "ab", 0, 1), Word(0, "123?", 1, 2), Word(0, "!", 2, 3), Word(0, "b", 3, 4)]
    vocab = {"a": 1, "b": 2, "e": 3, "t": 4, "n": 5, "o": 6, "r": 7, "h": 8, "u": 9, "d": 10,
             "g": 11, "j": 12, "w": 13, "|": 0}
    tokens, spans = align.build_targets(words, 0, 3, vocab, 0)
    assert 2 not in spans  # «!» har ingen tokens
    assert set(spans) == {0, 1, 3}
    a, b = spans[3]
    assert tokens[a:b] == [2] and tokens[a - 1] == 0
    t2, s2 = align.build_targets(words, 0, 0, vocab, 0, override={0: "ba"})
    assert t2 == [2, 1] and s2 == {0: (0, 2)}


# ------------------------------------------------------------------ vindu

def _words(spec):
    return [Word(0, w, s, e) for w, s, e in spec]


def test_find_hit_word_matches_segment_start_and_word():
    tr = {"segments": [
        {"words": [{"w": "faen", "start": 1.0, "end": 1.2}, {"w": "da", "start": 1.2, "end": 1.4}]},
        {"words": [{"w": "faen", "start": 5.0, "end": 5.3}]},
    ]}
    words = align.flatten_words(tr)
    assert align.find_hit_word(words, {"word": "faen", "segment": 1}, 5.0) == 2
    assert align.find_hit_word(words, {"word": "faen", "segment": 0}, 1.0) == 0
    # avrundet start (matcher.py runder til 3 desimaler) og manglende segment
    assert align.find_hit_word(words, {"word": "faen"}, 5.0004) == 2
    assert align.find_hit_word(words, {"word": "shit"}, 99.0) is None


def test_flatten_words_tolerates_bad_entries():
    tr = {"segments": [{"words": [{"w": "a", "start": 1, "end": 0.5}, {"w": "b"},
                                  {"w": "c", "start": "x", "end": 2}]}, {}]}
    words = align.flatten_words(tr)
    assert len(words) == 1 and words[0].end == 1.0  # slutt < start rettes


def test_select_window_span_gap_and_max_words():
    words = _words([("a", 0.0, 0.3), ("b", 0.3, 0.6), ("c", 4.0, 4.2), ("d", 4.2, 4.5),
                    ("e", 4.5, 4.8), ("f", 4.8, 5.0), ("g", 9.2, 9.6)])
    # treff «d»: «b» stopper på pausen (3,4 s > 2), «g» er utenfor span
    assert align.select_window(words, 3, span=2.5, max_gap=2.0, max_words=20) == (2, 5)
    # større pause tillatt: tar med a, b
    assert align.select_window(words, 3, span=5.0, max_gap=4.0, max_words=20) == (0, 5)
    lo, hi = align.select_window(words, 3, span=5.0, max_gap=4.0, max_words=3)
    assert hi - lo + 1 == 3 and lo <= 3 <= hi


def test_select_window_long_segment_gap():
    # som 1317,28 s-treffet: «kommer» etterfølges av et 75 s hull i samme segment
    words = _words([("gjort", 17.02, 17.28), ("shit", 17.28, 18.78), ("kommer", 19.52, 20.24),
                    ("uansett", 95.85, 96.37)])
    assert align.select_window(words, 1, 2.5, 2.0, 24) == (0, 2)


def test_window_bounds_pads_clamps_and_extends_at_edge():
    words = _words([("a", 0.2, 0.5), ("b", 0.5, 0.9), ("c", 5.0, 5.5)])
    t0, t1 = align.window_bounds(words, 0, 1, 1, pad=0.5, total_s=100.0)
    assert t0 == 0.0  # klippet ved 0
    # treffet er siste ord i vinduet → ekstra lyd etter (opp til 2*pad, ikke forbi neste ord)
    assert t1 == pytest.approx(0.9 + 1.0)
    t0, t1 = align.window_bounds(words, 2, 2, 2, pad=0.5, total_s=5.8)
    assert t1 == 5.8
    assert t0 == pytest.approx(4.0)


def test_window_bounds_caps_length():
    words = _words([(f"w{i}", i * 1.0, i * 1.0 + 0.5) for i in range(60)])
    t0, t1 = align.window_bounds(words, 0, 59, 30, pad=0.5, total_s=1000)
    assert t1 - t0 <= align.MAX_AUDIO_S + 1e-9
    assert t0 <= 30.0 and t1 >= 30.5


def test_token_spans():
    b = BLANK
    labels = np.array([b, 1, 1, b, 2, b, 2, 2, b, 0, 3, b])
    assert align.token_spans(labels, b, 5) == [(1, 3), (4, 5), (6, 8), (9, 10), (10, 11)]
    assert align.token_spans(np.array([b, 1, b]), b, 2) == [(1, 2), None]


def test_evaluate_rules():
    ok, _ = align.evaluate(10.0, 10.3, 0.8, 0.8, 9.7, 10.2, False)
    assert ok
    assert not align.evaluate(10.0, 10.04, 0.8, 0.8, 9.7, 10.2, False)[0]   # for kort
    assert not align.evaluate(10.0, 12.0, 0.8, 0.8, 9.7, 10.2, False)[0]    # for langt
    assert not align.evaluate(10.0, 10.3, 0.1, 0.8, 9.7, 10.2, False)[0]    # usikker
    assert not align.evaluate(10.0, 10.3, 0.8, 0.8, 9.7, 10.2, True)[0]     # i kanten
    assert not align.evaluate(15.0, 15.3, 0.4, 0.8, 9.7, 10.2, False)[0]    # langt unna, usikker
    assert align.evaluate(15.0, 15.3, 0.9, 0.8, 9.7, 10.2, False)[0]        # langt unna, sikker


# ------------------------------------------------------------------ WAV

def _write_wav(path: Path, x: np.ndarray, sr=16000, ch=1):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(ch)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(x.astype("<i2").tobytes())


def test_wav_reader_reads_slices(tmp_path):
    x = (np.arange(16000 * 3) % 1000).astype(np.int16)
    p = tmp_path / "a.wav"
    _write_wav(p, x)
    r = align.WavReader(p)
    assert r.duration == pytest.approx(3.0)
    y = r.read(1.0, 1.5)
    assert len(y) == 8000
    assert np.allclose(y * 32768, x[16000:24000])
    assert len(r.read(2.8, 5.0)) == int(0.2 * 16000)  # klippet ved slutten
    r.close()


def test_wav_reader_stereo_and_resample(tmp_path):
    x = np.full((8000 * 2, 2), 1000, dtype=np.int16)  # 2 s, 8 kHz, stereo
    p = tmp_path / "s.wav"
    _write_wav(p, x.reshape(-1), sr=8000, ch=2)
    r = align.WavReader(p)
    y = r.read(0.0, 1.0)
    assert len(y) == 16000 and np.allclose(y, 1000 / 32768)
    r.close()


# ------------------------------------------------------------------ fallback

HITS = [
    {"word": "faen", "norm": "faen", "rule": "faen", "start": 1.0, "end": 1.3, "p": 0.9,
     "segment": 0, "context": "hei faen", "replacement": "beep"},
    {"word": "shit", "norm": "shit", "rule": "shit", "start": 2.0, "end": 2.4, "p": 0.8,
     "segment": 0, "context": "hei faen shit"},
]
TRANSCRIPT = {"segments": [{"start": 0.5, "end": 2.4, "text": "hei faen shit", "words": [
    {"w": "hei", "start": 0.5, "end": 1.0, "p": 0.9},
    {"w": "faen", "start": 1.0, "end": 1.3, "p": 0.9},
    {"w": "shit", "start": 2.0, "end": 2.4, "p": 0.8},
]}]}


def test_refine_hits_without_model_keeps_whisper_times(monkeypatch, tmp_path):
    monkeypatch.setattr(align, "get_aligner", lambda: None)
    calls = []
    out = align.refine_hits(tmp_path / "missing.wav", TRANSCRIPT, HITS, progress_cb=calls.append)
    assert [h["word"] for h in out] == ["faen", "shit"]
    for h, orig in zip(out, HITS):
        assert h["aligned"] is False
        assert h["whisper_start"] == orig["start"] and h["whisper_end"] == orig["end"]
        assert h["start"] <= orig["start"] and h["end"] > orig["end"]  # litt utvidet
        for k, v in orig.items():
            if k not in ("start", "end"):
                assert h[k] == v
    assert HITS[0]["start"] == 1.0 and "aligned" not in HITS[0]  # input uendret
    assert calls[-1] == 1.0


def test_refine_hits_empty(monkeypatch):
    monkeypatch.setattr(align, "get_aligner", lambda: pytest.fail("skal ikke laste modell"))
    calls = []
    assert align.refine_hits(Path("x.wav"), TRANSCRIPT, [], progress_cb=calls.append) == []
    assert calls == [1.0]


def test_refine_hits_unreadable_wav(monkeypatch, tmp_path):
    monkeypatch.setattr(align, "get_aligner", lambda: object())
    out = align.refine_hits(tmp_path / "missing.wav", TRANSCRIPT, HITS)
    assert all(h["aligned"] is False for h in out)


def test_get_aligner_without_torch(monkeypatch):
    def boom(name):
        raise ImportError("No module named 'torch'", name="torch")
    monkeypatch.setattr(align, "_Aligner", boom)
    monkeypatch.setattr(align, "_aligner", None)
    monkeypatch.setattr(align, "_failed_at", None)
    assert align.get_aligner() is None
    assert align._failed_at is not None  # prøver ikke igjen for hvert kall


def test_model_name_from_env(monkeypatch):
    seen = []
    monkeypatch.setattr(align, "_Aligner", lambda name: seen.append(name) or "A")
    monkeypatch.setattr(align, "_aligner", None)
    monkeypatch.setattr(align, "_failed_at", None)
    monkeypatch.setenv(align.MODEL_ENV, "min/modell")
    assert align.get_aligner() == "A"
    assert align.get_aligner() == "A" and seen == ["min/modell"]  # lastes én gang


# ------------------------------------------------------------------ falsk CTC-modell

def _render(utterances, total_s):
    """Syntetisk «tale»: hver 20 ms-ramme har konstant verdi = (token-id + 1) * 500.

    utterances: [(start_s, tekst)] – hvert tegn varer 2 rammer, ordskille 1 ramme."""
    n = int(total_s * 16000) // FRAME
    lab = np.zeros(n, dtype=np.int16)
    for t, text in utterances:
        f = int(round(t * 16000 / FRAME))
        for wi, w in enumerate(text.split()):
            if wi:
                lab[f] = VOCAB["|"] + 1
                f += 1
            for c in w:
                lab[f:f + 2] = VOCAB[c] + 1
                f += 2
    return np.repeat(lab * 500, FRAME).astype(np.int16)


def _fake_aligner(torch, fail=False):
    class Fake(align._Aligner):
        def __init__(self):
            self.torch = torch
            self.vocab = VOCAB
            self.blank = BLANK
            self.sep = VOCAB["|"]
            self.device = "cpu"
            self.calls = 0

        def log_probs(self, audio):
            self.calls += 1
            if fail:
                raise RuntimeError("modellen krasjet")
            n = len(audio) // FRAME
            v = np.rint(audio[: n * FRAME].reshape(n, FRAME) * 32768 / 500)
            lab = np.median(v, axis=1).astype(int)
            lp = np.full((n, 32), np.log(0.1 / 31), dtype=np.float32)
            ids = np.where(lab > 0, lab - 1, BLANK)
            lp[np.arange(n), ids] = np.log(0.9)
            return torch.from_numpy(lp)[None]

    return Fake()


@pytest.fixture
def torch_mod():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    return torch


def _tr(words):
    return {"segments": [{"start": words[0][1], "end": words[-1][2],
                          "text": " ".join(w for w, _, _ in words),
                          "words": [{"w": w, "start": s, "end": e, "p": 0.9} for w, s, e in words]}]}


def _hit(word, start, end, seg=0):
    return {"word": word, "norm": word, "rule": word, "start": start, "end": end, "p": 0.9,
            "segment": seg, "context": ""}


def test_refine_with_fake_model_corrects_early_whisper(monkeypatch, tmp_path, torch_mod):
    # Ekte tale: «hei du» 1,00 s, «faen» 2,00 s, «da» 2,40 s. Whisper ligger 350 ms for tidlig.
    wav = tmp_path / "p.wav"
    _write_wav(wav, _render([(1.0, "hei du"), (2.0, "faen"), (2.4, "da")], 6.0))
    words = [("hei", 0.65, 0.77), ("du", 0.77, 1.0), ("faen", 1.65, 1.95), ("da", 2.05, 2.2)]
    fake = _fake_aligner(torch_mod)
    monkeypatch.setattr(align, "get_aligner", lambda: fake)
    progress = []
    out = align.refine_hits(wav, _tr(words), [_hit("faen", 1.65, 1.95)], progress.append)
    h = out[0]
    assert h["aligned"] is True
    assert h["start"] == pytest.approx(2.0, abs=0.03)
    assert h["end"] == pytest.approx(2.16, abs=0.03)  # 4 tegn × 40 ms
    assert (h["whisper_start"], h["whisper_end"]) == (1.65, 1.95)
    assert progress == [1.0]


def test_refine_with_fake_model_hallucinated_neighbour(monkeypatch, tmp_path, torch_mod):
    # Som 1317,28 s-treffet: Whisper har «shit» 2 s for tidlig og et naboord («kommer»)
    # som ikke finnes i lyden. Uttalen er «sjit».
    wav = tmp_path / "p.wav"
    _write_wav(wav, _render([(1.0, "da var gjort"), (4.0, "sjit")], 7.0))
    words = [("da", 0.9, 1.0), ("var", 1.0, 1.2), ("gjort", 1.2, 1.7), ("shit", 1.7, 3.2),
             ("kommer", 3.9, 4.6)]
    fake = _fake_aligner(torch_mod)
    monkeypatch.setattr(align, "get_aligner", lambda: fake)
    h = align.refine_hits(wav, _tr(words), [_hit("shit", 1.7, 3.2)])[0]
    assert h["aligned"] is True
    assert h["start"] == pytest.approx(4.0, abs=0.03)
    assert h["end"] == pytest.approx(4.16, abs=0.03)


def test_refine_with_fake_model_word_missing_from_audio(monkeypatch, tmp_path, torch_mod):
    # Treffordet finnes ikke i lyden. Det kan delvis «passe» på naboordet «da»
    # (felles «a»), men lyden forklares like godt uten ordet → Whisper-tid beholdes.
    wav = tmp_path / "p.wav"
    _write_wav(wav, _render([(1.0, "hei du"), (2.6, "da")], 5.0))
    words = [("hei", 1.0, 1.2), ("du", 1.2, 1.4), ("faen", 1.9, 2.3), ("da", 2.6, 2.8)]
    fake = _fake_aligner(torch_mod)
    monkeypatch.setattr(align, "get_aligner", lambda: fake)
    h = align.refine_hits(wav, _tr(words), [_hit("faen", 1.9, 2.3)])[0]
    assert h["aligned"] is False
    assert h["start"] <= 1.9 and h["end"] >= 2.3
    assert h["align_score"] is not None
    assert fake.calls == len(align.ATTEMPTS)  # prøvde også bredere vindu


def test_refine_never_raises_per_hit(monkeypatch, tmp_path, torch_mod):
    wav = tmp_path / "p.wav"
    _write_wav(wav, _render([(1.0, "faen")], 3.0))
    monkeypatch.setattr(align, "get_aligner", lambda: _fake_aligner(torch_mod, fail=True))
    hits = [_hit("faen", 0.8, 1.1), _hit("ukjent", 50.0, 50.3)]
    out = align.refine_hits(wav, _tr([("faen", 0.8, 1.1)]), hits)
    assert [h["aligned"] for h in out] == [False, False]
    assert [h["word"] for h in out] == ["faen", "ukjent"]


def test_refine_is_idempotent_on_whisper_times(monkeypatch, tmp_path, torch_mod):
    wav = tmp_path / "p.wav"
    _write_wav(wav, _render([(1.0, "hei du"), (2.0, "faen")], 5.0))
    words = [("hei", 0.65, 0.77), ("du", 0.77, 1.0), ("faen", 1.65, 1.95)]
    monkeypatch.setattr(align, "get_aligner", lambda: _fake_aligner(torch_mod))
    once = align.refine_hits(wav, _tr(words), [_hit("faen", 1.65, 1.95)])
    twice = align.refine_hits(wav, _tr(words), once)
    assert twice[0]["start"] == once[0]["start"] and twice[0]["whisper_start"] == 1.65


# ------------------------------------------------------------------ ekte modell (valgfri)

@pytest.mark.skipif(not os.environ.get("BANNEFILTER_ALIGN_TESTDATA"),
                    reason="sett BANNEFILTER_ALIGN_TESTDATA=<sti uten endelse> for test mot ekte modell/data")
def test_real_model_on_testdata():  # pragma: no cover - tung, kjøres manuelt
    import json
    base = os.environ["BANNEFILTER_ALIGN_TESTDATA"]
    tr = json.load(open(base + ".transcript.json"))
    hits = json.load(open(base + ".hits.json"))
    out = align.refine_hits(Path(base + ".wav"), tr, hits)
    assert len(out) == len(hits)
    assert sum(h["aligned"] for h in out) >= len(hits) * 0.8
