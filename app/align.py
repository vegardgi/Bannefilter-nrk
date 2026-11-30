"""Finjustering av tidskoder for treff med CTC forced alignment (WhisperX-stil).

Whisper sine ordtidskoder er for upresise til demping (ordstart typisk 300–400 ms
for tidlig, enkelte ord sekunder feil). For hvert treff tvangsjusteres et lite
vindu av naboord rundt treffet mot lyden med en wav2vec2-CTC-modell
(NbAiLab/nb-wav2vec2-300m-bokmaal) og ``torchaudio.functional.forced_align``.

Justeringen vurderes (ramme-sannsynlighet for ordets tokens, ordlengde, avvik fra
Whisper). Er den dårlig, prøves et bredere vindu; er den fortsatt dårlig,
beholdes Whisper-tidene (litt utvidet) og treffet merkes ``aligned=False``.
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "NbAiLab/nb-wav2vec2-300m-bokmaal"
MODEL_ENV = "BANNEFILTER_ALIGN_MODEL"
DEVICE_ENV = "BANNEFILTER_ALIGN_DEVICE"  # "cpu" | "mps" | "cuda" (valgfri)
SR = 16000

# Vinduforsøk: (naboord innenfor ±span s, største pause mellom ord som krysses,
# lydmarg før/etter vinduet, maks antall ord i vinduet)
ATTEMPTS = [
    dict(span=2.5, max_gap=2.0, pad=0.5, max_words=24),
    dict(span=6.0, max_gap=4.0, pad=1.5, max_words=48),
]
MAX_AUDIO_S = 20.0           # aldri mer lyd enn dette per forsøk

# Kvalitetskrav
MIN_WORD_S = 0.06
MAX_WORD_S = 1.5
MIN_WORD_PROB = 0.25         # snitt ramme-sannsynlighet for ordets tokens
MIN_WINDOW_PROB = 0.20       # snitt for alle tokens i vinduet (tekst/lyd passer sammen)
MIN_LLR = 0.2                # nats per token ordet må forbedre stien med (svakt kalibrert)
FAR_FROM_WHISPER_S = 1.5     # avstand mellom intervallene som krever ekstra sikkerhet
FAR_MIN_WORD_PROB = 0.60

# Utvidelse av Whisper-tidene ved fallback (Whisper starter som regel for tidlig,
# så slutten utvides mest).
FALLBACK_PRE = 0.05
FALLBACK_POST = 0.25

FAILURE_RETRY_S = 600.0  # s før vi prøver å laste modellen på nytt etter feil

# ---------------------------------------------------------------------------
# Tekst → tokens
# ---------------------------------------------------------------------------

_CHAR_MAP = {
    "é": "e", "è": "e", "ê": "e", "ë": "e", "á": "a", "à": "a", "â": "a",
    "ä": "æ", "ö": "ø", "ő": "ø", "ü": "y", "ó": "o", "ò": "o", "ô": "o",
    "í": "i", "ì": "i", "î": "i", "ï": "i", "ú": "u", "ù": "u", "û": "u",
    "ç": "s", "ñ": "n", "ß": "ss",
}

_ONES = ["null", "en", "to", "tre", "fire", "fem", "seks", "sju", "åtte", "ni", "ti",
         "elleve", "tolv", "tretten", "fjorten", "femten", "seksten", "sytten",
         "atten", "nitten"]
_TENS = ["", "", "tjue", "tretti", "førti", "femti", "seksti", "sytti", "åtti", "nitti"]


def number_words(n: int) -> str:
    """Norsk (bokmål) uttale av et heltall, uten mellomrom («tjueen», «nittennitti»)."""
    if n < 0:
        return "minus" + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (_ONES[o] if o else "")
    if 1100 <= n <= 1999 and n % 100:          # årstall: 1990 → nittennitti
        h, r = divmod(n, 100)
        return number_words(h) + number_words(r)
    if n < 1000:
        h, r = divmod(n, 100)
        s = ("hundre" if h == 1 else _ONES[h] + "hundre")
        return s + ("og" + number_words(r) if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        s = ("tusen" if k == 1 else number_words(k) + "tusen")
        if not r:
            return s
        return s + ("og" if r < 100 else "") + number_words(r)
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        s = ("enmillion" if m == 1 else number_words(m) + "millioner")
        return s + (number_words(r) if r else "")
    return ""  # urimelig stort – ikke uttalbart på en fornuftig måte


def normalize_word(word: str) -> str:
    """Gjør et Whisper-ord om til tegn modellen kjenner (a–z, æøå); tall skrives ut."""
    w = unicodedata.normalize("NFC", str(word)).lower()
    w = "".join(_CHAR_MAP.get(c, c) for c in w)
    w = re.sub(r"\d+", lambda m: number_words(int(m.group())) if len(m.group()) <= 9 else "", w)
    w = unicodedata.normalize("NFKD", w)
    # NFKD splitter å → a + ring; sett sammen igjen for æøå
    w = unicodedata.normalize("NFC", w)
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-zæøå]", "", w)


def tokenize_word(word: str, vocab: dict[str, int]) -> list[int]:
    """Token-id-er for et ord; ukjente tegn hoppes over."""
    return [vocab[c] for c in normalize_word(word) if c in vocab]


# ---------------------------------------------------------------------------
# Ord og vinduer
# ---------------------------------------------------------------------------

@dataclass
class Word:
    seg: int
    text: str
    start: float
    end: float


def flatten_words(transcript: dict) -> list[Word]:
    out: list[Word] = []
    for si, seg in enumerate(transcript.get("segments") or []):
        for w in seg.get("words") or []:
            try:
                s, e = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            out.append(Word(si, str(w.get("w", "")), s, max(s, e)))
    return out


def find_hit_word(words: list[Word], hit: dict, start: float) -> int | None:
    """Indeks i ``words`` for treffet (samme segment, samme start, samme ord)."""
    seg = hit.get("segment")
    text = hit.get("word")
    best, best_d = None, math.inf
    for i, w in enumerate(words):
        if seg is not None and w.seg != seg:
            continue
        d = abs(w.start - start)
        if text is not None and w.text != text:
            d += 10.0  # foretrekk samme ordform, men tillat nærmeste ved avvik
        if d < best_d:
            best, best_d = i, d
    if best is None or best_d > 0.5 + (10.0 if text is not None else 0.0):
        # siste utvei: samme ord nær tidspunktet i hele transkripsjonen
        cands = [(abs(w.start - start), i) for i, w in enumerate(words)
                 if (text is None or w.text == text)]
        if not cands:
            return None
        d, i = min(cands)
        return i if d < 0.5 else None
    return best


def select_window(words: list[Word], i: int, span: float, max_gap: float,
                  max_words: int) -> tuple[int, int]:
    """Indeksintervall [lo, hi] av naboord rundt ord i.

    Utvides så lenge nabo-ordet ligger innenfor ±span s av treffet (etter Whisper-
    tidene) og pausen mellom ordene ikke er større enn max_gap (Whisper-segmenter
    kan inneholde lange hull; der lønner det seg ikke å justere over)."""
    hs, he = words[i].start, words[i].end
    lo = hi = i
    while hi - lo + 1 < max_words:
        grew = False
        if lo > 0:
            p = words[lo - 1]
            if p.start >= hs - span and words[lo].start - p.end <= max_gap:
                lo -= 1
                grew = True
        if hi + 1 < len(words) and hi - lo + 1 < max_words:
            n = words[hi + 1]
            if n.end <= he + span and n.start - words[hi].end <= max_gap:
                hi += 1
                grew = True
        if not grew:
            break
    return lo, hi


def window_bounds(words: list[Word], lo: int, hi: int, i: int, pad: float,
                  total_s: float) -> tuple[float, float]:
    """Lydintervall for vinduet: fra første ords start − pad til siste ords slutt + pad.

    Er treffet selv ytterst i vinduet (pause mot naboen), får den siden litt ekstra
    lyd – Whisper kan ha bommet med mer enn pad der."""
    t0 = words[lo].start - pad
    t1 = words[hi].end + pad
    if lo == i:
        prev_end = words[lo - 1].end if lo > 0 else 0.0
        t0 = min(t0, max(prev_end, words[lo].start - 2 * pad))
    if hi == i:
        nxt = words[hi + 1].start if hi + 1 < len(words) else total_s
        t1 = max(t1, min(nxt, words[hi].end + 2 * pad))
    t0 = max(0.0, t0)
    t1 = min(total_s, t1)
    if t1 - t0 > MAX_AUDIO_S:  # kutt symmetrisk rundt treffet
        c = (words[i].start + words[i].end) / 2
        t0 = max(t0, c - MAX_AUDIO_S / 2)
        t1 = min(t1, t0 + MAX_AUDIO_S)
    return t0, t1


# ---------------------------------------------------------------------------
# Lyd
# ---------------------------------------------------------------------------

class WavReader:
    """Leser utsnitt av en (helst 16 kHz mono s16) WAV uten å laste hele fila."""

    def __init__(self, path: Path):
        self.f = wave.open(str(path), "rb")
        self.sr = self.f.getframerate()
        self.ch = self.f.getnchannels()
        self.sw = self.f.getsampwidth()
        self.n = self.f.getnframes()
        if self.sw not in (1, 2, 4):
            raise ValueError(f"ustøttet sample-bredde {self.sw}")

    @property
    def duration(self) -> float:
        return self.n / self.sr if self.sr else 0.0

    def read(self, t0: float, t1: float) -> np.ndarray:
        """Float32 mono, 16 kHz."""
        a = max(0, min(self.n, int(round(t0 * self.sr))))
        b = max(a, min(self.n, int(round(t1 * self.sr))))
        self.f.setpos(a)
        raw = self.f.readframes(b - a)
        if self.sw == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif self.sw == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if self.ch > 1:
            x = x[: len(x) // self.ch * self.ch].reshape(-1, self.ch).mean(axis=1)
        if self.sr != SR and len(x):
            n_out = int(round(len(x) * SR / self.sr))
            x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
        return x

    def close(self) -> None:
        self.f.close()


# ---------------------------------------------------------------------------
# Modell
# ---------------------------------------------------------------------------

class _Aligner:
    """Innpakning av CTC-modellen: lyd → log-sannsynligheter, og forced alignment."""

    frame_s = 320 / SR  # wav2vec2: 20 ms per ramme

    def __init__(self, name: str):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.torch = torch
        proc = Wav2Vec2Processor.from_pretrained(name)
        self.fe = proc.feature_extractor
        tok = proc.tokenizer
        self.vocab: dict[str, int] = tok.get_vocab()
        self.blank: int = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.sep: int | None = self.vocab.get(tok.word_delimiter_token or "|")
        model = Wav2Vec2ForCTC.from_pretrained(name).eval()
        self.model = model
        self.device = "cpu"
        want = os.environ.get(DEVICE_ENV, "").strip().lower()
        cands = [want] if want else []
        if not want:
            try:
                if torch.backends.mps.is_available():
                    cands.append("mps")
            except Exception:
                pass
        for dev in cands:
            if dev == "cpu":
                break
            try:
                m = model.to(dev)
                with torch.inference_mode():
                    m(torch.zeros(1, SR, device=dev)).logits.cpu()
                self.model, self.device = m, dev
                break
            except Exception as e:  # pragma: no cover - avhenger av maskinvare
                log.warning("Forced alignment: %s fungerer ikke (%s), bruker CPU", dev, e)
                self.model = model.to("cpu")
        log.info("Forced alignment-modell %s lastet (%s)", name, self.device)

    def log_probs(self, audio: np.ndarray):
        torch = self.torch
        inp = self.fe(audio, sampling_rate=SR, return_tensors="pt").input_values
        with torch.inference_mode():
            logits = self.model(inp.to(self.device)).logits
            return torch.log_softmax(logits.float(), dim=-1).cpu()

    def align(self, log_probs, tokens: list[int]):
        """→ (labels per ramme, log-sannsynlighet per ramme) som numpy."""
        import torchaudio.functional as F
        torch = self.torch
        targets = torch.tensor([tokens], dtype=torch.int32)
        ali, scores = F.forced_align(log_probs, targets, blank=self.blank)
        return ali[0].numpy(), scores[0].numpy()


_lock = threading.Lock()
_aligner: _Aligner | None = None
_failed_at: float | None = None


def get_aligner() -> _Aligner | None:
    """Laster modellen lat (én gang). None hvis torch/transformers/modell mangler."""
    global _aligner, _failed_at
    with _lock:
        if _aligner is not None:
            return _aligner
        if _failed_at is not None and time.monotonic() - _failed_at < FAILURE_RETRY_S:
            return None
        name = os.environ.get(MODEL_ENV) or DEFAULT_MODEL
        try:
            _aligner = _Aligner(name)
            _failed_at = None
        except ImportError as e:
            log.warning("Forced alignment utilgjengelig (mangler %s); beholder Whisper-tider", e.name or e)
            _failed_at = time.monotonic()
        except Exception as e:
            log.warning("Kunne ikke laste alignment-modell %s: %s; beholder Whisper-tider", name, e)
            _failed_at = time.monotonic()
        return _aligner


# ---------------------------------------------------------------------------
# Justering av ett treff
# ---------------------------------------------------------------------------

def token_spans(labels: np.ndarray, blank: int, n_tokens: int) -> list[tuple[int, int] | None]:
    """Rammeintervall [a, b) per target-token ut fra forced_align-etikettene.

    Nytt token starter når etiketten endres til en ikke-blank (eller etter blank)."""
    spans: list[list[int] | None] = [None] * n_tokens
    k, prev = -1, blank
    for f, t in enumerate(labels):
        t = int(t)
        if t != blank and t != prev:
            k += 1
        if t != blank and 0 <= k < n_tokens:
            if spans[k] is None:
                spans[k] = [f, f + 1]
            else:
                spans[k][1] = f + 1
        prev = t
    return [tuple(s) if s else None for s in spans]


def word_variants(word: str) -> list[str]:
    """Skrivemåter av treffordet å prøve mot lyden: normalisert form pluss
    uttalenære varianter for engelske ord («shit» → «sjit», «fuck» → «fakk»)."""
    base = normalize_word(word)
    out = [base] if base else []
    rules = [("sh", "sj"), ("tch", "tsj"), ("uck", "akk"), ("uck", "økk"), ("ck", "kk"),
             ("th", "t"), ("w", "v"), ("ch", "sj"), ("oo", "u"), ("ee", "i")]
    for a, b in rules:
        if a in base:
            v = base.replace(a, b)
            for a2, b2 in rules:  # én runde til, så «shitty» → «sjitty» osv. kombineres
                if a2 in v and a2 != a:
                    v = v.replace(a2, b2)
            if v not in out:
                out.append(v)
    return out[:6]


def build_targets(words: list[Word], lo: int, hi: int, vocab: dict[str, int],
                  sep: int | None, override: dict[int, str] | None = None
                  ) -> tuple[list[int], dict[int, tuple[int, int]]]:
    """Token-sekvens for ordene lo..hi og token-intervall per ordindeks.

    Ord uten gjenkjennelige tegn hoppes over. Ordskille (|) settes mellom ord.
    ``override`` gir alternativ (allerede normalisert) skrivemåte for enkeltord."""
    tokens: list[int] = []
    spans: dict[int, tuple[int, int]] = {}
    for j in range(lo, hi + 1):
        if override and j in override:
            ids = [vocab[c] for c in override[j] if c in vocab]
        else:
            ids = tokenize_word(words[j].text, vocab)
        if not ids:
            continue
        if tokens and sep is not None:
            tokens.append(sep)
        spans[j] = (len(tokens), len(tokens) + len(ids))
        tokens.extend(ids)
    return tokens, spans


def word_probability(scores: np.ndarray, token_frames: list[tuple[int, int]]) -> float:
    """Snitt ramme-sannsynlighet over rammene forced_align har gitt ordets tokens."""
    frames = [scores[a:b] for a, b in token_frames if b > a]
    if not frames:
        return 0.0
    return float(np.exp(np.concatenate(frames)).mean())


def _needed_frames(tokens: list[int]) -> int:
    return len(tokens) + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)


@dataclass
class AlignResult:
    start: float
    end: float
    word_prob: float
    window_prob: float
    ok: bool
    reason: str = ""
    how: str = ""
    llr: float = math.inf  # log-likelihood-forhold per token: med vs. uten ordet


def evaluate(start: float, end: float, word_prob: float, window_prob: float,
             w_start: float, w_end: float, at_edge: bool,
             llr: float = math.inf) -> tuple[bool, str]:
    """Er justeringen troverdig nok til å erstatte Whisper-tidene?"""
    dur = end - start
    if dur < MIN_WORD_S:
        return False, f"for kort ({dur * 1000:.0f} ms)"
    if dur > MAX_WORD_S:
        return False, f"for langt ({dur:.2f} s)"
    if word_prob < MIN_WORD_PROB:
        return False, f"lav ordsannsynlighet ({word_prob:.2f})"
    if window_prob < MIN_WINDOW_PROB:
        return False, f"lav vindussannsynlighet ({window_prob:.2f})"
    if at_edge:
        return False, "ordet havnet i kanten av lydvinduet"
    if llr < MIN_LLR:
        return False, f"lyden forklares like godt uten ordet ({llr:.1f})"
    dist = max(0.0, w_start - end, start - w_end)
    if dist > FAR_FROM_WHISPER_S and word_prob < FAR_MIN_WORD_PROB:
        return False, f"langt fra Whisper ({dist:.1f} s) og usikker ({word_prob:.2f})"
    return True, ""


def _better(a: AlignResult | None, b: AlignResult | None) -> AlignResult | None:
    if a is None:
        return b
    if b is None:
        return a
    if a.ok != b.ok:
        return a if a.ok else b
    return a if a.word_prob >= b.word_prob else b


def _path_score(aligner: _Aligner, log_probs, tokens: list[int]):
    """(etiketter, ramme-scores, total log-sannsynlighet) for beste sti, eller None."""
    if not tokens:
        lp = log_probs[0, :, aligner.blank].numpy()
        return None, lp, float(lp.sum())
    if log_probs.shape[1] < _needed_frames(tokens):
        return None
    labels, scores = aligner.align(log_probs, tokens)
    return labels, scores, float(scores.sum())


def align_in_window(aligner: _Aligner, log_probs, t0: float, t1: float, total_s: float,
                    words: list[Word], i: int, contexts: list[tuple[int, int, str]]
                    ) -> AlignResult | None:
    """Tvangsjuster treffordet i mot lyden [t0, t1) (log_probs allerede beregnet).

    Prøver hver kontekst (lo, hi, navn) – f.eks. naboord på begge sider, bare før
    eller bare etter – og hver skrivemåte av treffordet. Alle hypoteser dekker de
    samme rammene, så den med høyest total log-sannsynlighet for hele stien vinner:
    utelatt tale må da forklares som «blank» og straffes, mens et naboord Whisper
    har funnet på (uten lyd) straffer konteksten som tar det med.

    Til slutt sammenlignes vinneren med samme kontekst *uten* treffordet
    (log-likelihood-forhold per token): forklarer lyden seg like godt uten ordet,
    er det trolig ikke der vi fant det."""
    fr = aligner.frame_s
    n_frames = log_probs.shape[1]
    best = None  # (total, lo, hi, how, variant, labels, scores, tokens, spans)
    for lo, hi, how in contexts:
        for variant in word_variants(words[i].text) or [None]:
            override = {i: variant} if variant is not None else None
            tokens, spans = build_targets(words, lo, hi, aligner.vocab, aligner.sep, override)
            if i not in spans:
                continue
            res = _path_score(aligner, log_probs, tokens)
            if res is None:
                continue
            labels, scores, total = res
            if best is None or total > best[0]:
                best = (total, lo, hi, how, variant, labels, scores, tokens, spans)
    if best is None:
        return None
    total, lo, hi, how, variant, labels, scores, tokens, spans = best
    tspans = token_spans(labels, aligner.blank, len(tokens))
    a, b = spans[i]
    ws = [s for s in tspans[a:b] if s is not None]
    if not ws:
        return None
    f0, f1 = ws[0][0], ws[-1][1]
    start, end = t0 + f0 * fr, t0 + f1 * fr
    word_prob = word_probability(scores, ws)
    nonblank = labels != aligner.blank
    window_prob = float(np.exp(scores[nonblank]).mean()) if nonblank.any() else 0.0
    base_tokens, _ = build_targets(words, lo, hi, aligner.vocab, aligner.sep, {i: ""})
    base = _path_score(aligner, log_probs, base_tokens)
    llr = (total - base[2]) / (b - a) if base is not None else math.inf
    # Ordet presset helt ut mot kanten der lyden er kuttet tyder på at det
    # egentlig ligger utenfor vinduet.
    at_edge = (f0 <= 1 and t0 > 0.0) or (f1 >= n_frames - 1 and t1 < total_s)
    ok, reason = evaluate(start, end, word_prob, window_prob,
                          words[i].start, words[i].end, at_edge, llr)
    return AlignResult(round(start, 3), round(end, 3), word_prob, window_prob, ok,
                       reason, f"{how}:{variant}", llr)


def align_hit(aligner: _Aligner, reader: WavReader, words: list[Word], i: int) -> AlignResult | None:
    """Justerer ett treff: først et lite vindu, så et bredere om resultatet er
    dårlig. I hvert vindu konkurrerer kontekstene «begge sider», «bare før» og
    «bare etter» (se align_in_window). Første godkjente resultat vinner; ellers
    returneres beste forsøk (ok=False)."""
    best: AlignResult | None = None
    for n, attempt in enumerate(ATTEMPTS):
        lo, hi = select_window(words, i, attempt["span"], attempt["max_gap"], attempt["max_words"])
        t0, t1 = window_bounds(words, lo, hi, i, attempt["pad"], reader.duration)
        audio = reader.read(t0, t1)
        if len(audio) < SR // 10:
            continue
        lp = aligner.log_probs(audio)
        contexts = [(lo, hi, f"w{n}")]
        if hi > i:
            contexts.append((lo, i, f"w{n}-før"))
        if lo < i:
            contexts.append((i, hi, f"w{n}-etter"))
        r = align_in_window(aligner, lp, t0, t1, reader.duration, words, i, contexts)
        if r is not None and r.ok:
            return r
        best = _better(best, r)
    return best


def _fallback(hit: dict, ws: float, we: float) -> dict:
    hit["start"] = round(max(0.0, ws - FALLBACK_PRE), 3)
    hit["end"] = round(we + FALLBACK_POST, 3)
    hit["aligned"] = False
    return hit


def refine_hits(wav16k: Path, transcript: dict, hits: list[dict],
                progress_cb: Callable[[float], Any] | None = None) -> list[dict]:
    """Finjusterer start/end for hvert treff med forced alignment.

    Returnerer nye treff-dicter i samme rekkefølge med alle felter bevart, der
    start/end er justert, og med ``aligned`` (bool), ``whisper_start``/
    ``whisper_end`` (originale Whisper-tider) og ``align_score`` (snitt ramme-
    sannsynlighet for ordet, None om ikke forsøkt). Kaster aldri for enkelttreff:
    ved feil eller usikker justering beholdes Whisper-tidene, litt utvidet.
    progress_cb(frac) kalles med andel ferdig (0–1)."""
    prepared: list[tuple[dict, float, float]] = []
    for h in hits:
        h2 = dict(h)
        try:  # kjøres funksjonen på nytt, er Whisper-tidene allerede lagret
            ws = float(h2.get("whisper_start", h2.get("start", 0.0)))
            we = float(h2.get("whisper_end", h2.get("end", ws)))
        except (TypeError, ValueError):
            ws = we = 0.0
        h2["whisper_start"], h2["whisper_end"] = ws, we
        h2["align_score"] = None
        prepared.append((h2, ws, we))

    def done(k: int) -> None:
        if progress_cb:
            try:
                progress_cb(k / len(prepared) if prepared else 1.0)
            except Exception:
                pass

    if not prepared:
        done(0)
        return []

    aligner = get_aligner()
    reader = None
    if aligner is not None:
        try:
            reader = WavReader(Path(wav16k))
        except Exception as e:
            log.warning("Kan ikke lese %s for forced alignment: %s", wav16k, e)
    if aligner is None or reader is None:
        out = [_fallback(h2, ws, we) for h2, ws, we in prepared]
        done(len(prepared))
        return out

    words = flatten_words(transcript)
    out: list[dict] = []
    try:
        for k, (h2, ws, we) in enumerate(prepared):
            res: AlignResult | None = None
            try:
                i = find_hit_word(words, h2, ws)
                if i is not None:
                    res = align_hit(aligner, reader, words, i)
                else:
                    log.warning("Fant ikke treffet «%s» (%.2f s) i transkripsjonen", h2.get("word"), ws)
            except Exception as e:
                log.warning("Forced alignment feilet for «%s» ved %.2f s: %s", h2.get("word"), ws, e)
                res = None
            if res is not None and res.ok:
                h2["start"], h2["end"], h2["aligned"] = res.start, res.end, True
            else:
                if res is not None:
                    log.info("Beholder Whisper-tid for «%s» ved %.2f s: %s",
                             h2.get("word"), ws, res.reason)
                _fallback(h2, ws, we)
            if res is not None:
                h2["align_score"] = round(res.word_prob, 3)
            out.append(h2)
            done(k + 1)
    finally:
        reader.close()
    return out
