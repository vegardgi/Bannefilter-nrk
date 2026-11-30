#!/usr/bin/env python3
"""Uavhengig kontroll av Whisper-tidskoder med CTC forced alignment (WhisperX-stil).

For hvert treff tvangsjusteres segmentteksten mot lyden med
NbAiLab/nb-wav2vec2-300m-bokmaal, og avviket mellom Whisper- og
wav2vec2-grensene for banneordet rapporteres.

Bruk: python poc/align_check.py <wav> <transcript.json> <hits.json>
"""
import json
import re
import statistics
import sys
import wave

import numpy as np
import torch
import torchaudio.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL = "NbAiLab/nb-wav2vec2-300m-bokmaal"
PAD = 0.5  # sekunder ekstra lyd rundt segmentet


def main(wav_path, tr_path, hits_path):
    with wave.open(wav_path) as f:
        sr = f.getframerate()
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    tr = json.load(open(tr_path))
    hits = json.load(open(hits_path))
    proc = Wav2Vec2Processor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id
    sep = vocab.get("|")

    rows = []
    for h in hits:
        seg = tr["segments"][h["segment"]]
        t0 = max(0.0, seg["start"] - PAD)
        t1 = min(len(audio) / sr, seg["end"] + PAD)
        chunk = audio[int(t0 * sr):int(t1 * sr)]
        words = [re.sub(r"[^a-zæøå]", "", w["w"].lower()) for w in seg["words"]]
        idx = [i for i, w in enumerate(seg["words"])
               if abs(w["start"] - h["start"]) < 1e-3 and w["w"] == h["word"]]
        if not idx or not all(words):
            words_f = [(i, w) for i, w in enumerate(words) if w]
        else:
            words_f = list(enumerate(words))
        if not idx:
            continue
        tokens, spans = [], {}
        for i, w in words_f:
            ids = [vocab[c] for c in w if c in vocab]
            if not ids:
                continue
            if tokens and sep is not None:
                tokens.append(sep)
            spans[i] = (len(tokens), len(tokens) + len(ids))
            tokens += ids
        if idx[0] not in spans:
            continue
        with torch.no_grad():
            inp = proc(chunk, sampling_rate=sr, return_tensors="pt")
            logp = torch.log_softmax(model(inp.input_values).logits, dim=-1)
        if logp.shape[1] < len(tokens):
            continue
        ali, _ = F.forced_align(logp, torch.tensor([tokens]), blank=blank)
        ali = ali[0].tolist()
        frame = (len(chunk) / sr) / logp.shape[1]
        # finn rammene der tokenene i banneordet ligger
        a, b = spans[idx[0]]
        pos, tok_i, prev = [], -1, blank
        frames_for = {}
        for fi, t in enumerate(ali):
            if t != blank and t != prev:
                tok_i += 1
            if t != blank:
                frames_for.setdefault(tok_i, []).append(fi)
            prev = t
        fs = [f for k in range(a, b) for f in frames_for.get(k, [])]
        if not fs:
            continue
        s_al = t0 + min(fs) * frame
        e_al = t0 + (max(fs) + 1) * frame
        rows.append({"word": h["word"], "w_start": h["start"], "w_end": h["end"],
                     "a_start": round(s_al, 3), "a_end": round(e_al, 3),
                     "d_start": round(h["start"] - s_al, 3), "d_end": round(h["end"] - e_al, 3)})

    for r in rows:
        print(f"{r['word']:<14} whisper {r['w_start']:8.2f}-{r['w_end']:8.2f}  "
              f"ctc {r['a_start']:8.2f}-{r['a_end']:8.2f}  Δstart {r['d_start']*1000:+5.0f} ms  Δslutt {r['d_end']*1000:+5.0f} ms")
    if rows:
        ds = [abs(r["d_start"]) for r in rows]
        de = [abs(r["d_end"]) for r in rows]
        # Dekker dempingen (Whisper-intervall ± 80 ms) hele det justerte ordet?
        cov = sum(1 for r in rows if r["w_start"] - 0.08 <= r["a_start"] and r["w_end"] + 0.08 >= r["a_end"])
        print(f"\nn={len(rows)}  median |Δstart| {statistics.median(ds)*1000:.0f} ms, "
              f"median |Δslutt| {statistics.median(de)*1000:.0f} ms, "
              f"maks {max(ds+de)*1000:.0f} ms")
        print(f"Whisper-intervall ±80 ms dekker hele ordet i {cov}/{len(rows)} tilfeller")
    json.dump(rows, open(hits_path.replace(".hits.json", ".align.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
