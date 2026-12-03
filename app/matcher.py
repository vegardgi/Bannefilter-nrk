"""Søk etter banneord i en ordnivå-transkripsjon."""
from __future__ import annotations

import re

# match: "stem"  – treffer hvor som helst i ordet (bøyninger og sammensetninger)
#        "exact" – kun hele ordet (korte/tvetydige ord)
#        "allow" – unntak: ord som inneholder en stamme, men ikke er banning
_STEMS = ["faen", "fanken", "jævl", "jævel", "helvete", "hælvete", "helsike", "satan",
          "fitte", "kukk", "mørkuk", "hestkuk", "pikk", "dritt", "drit", "ræv", "rasshøl",
          "forbann", "fuck", "føkk", "fakk", "shit", "bitch", "hore", "kødd", "pokker"]
_EXACT = ["fan", "fæn", "kuk", "kuken", "hora", "pule", "pult", "piss", "søren"]
_ALLOW = ["pikkolo", "skritt", "pissoar"]

# Type per ord (brukes når erstatning velges «per type»). Unntak har ingen type.
_CATEGORIES = {
    "Djevelen": ["faen", "fanken", "fan", "fæn", "jævl", "jævel", "helvete", "hælvete", "helsike",
                 "satan", "pokker", "søren"],
    "Kropp": ["fitte", "kukk", "kuk", "kuken", "mørkuk", "hestkuk", "pikk", "ræv", "rasshøl",
              "pule", "pult", "hore", "hora"],
    "Skitt": ["dritt", "drit", "piss"],
    "Engelsk": ["fuck", "føkk", "fakk", "shit", "bitch"],
    "Annet": ["forbann", "kødd"],
}
_CATEGORY_OF = {w: c for c, ws in _CATEGORIES.items() for w in ws}

DEFAULT_WORDLIST: list[dict] = (
    [{"word": w, "match": "stem", "category": _CATEGORY_OF.get(w)} for w in _STEMS]
    + [{"word": w, "match": "exact", "category": _CATEGORY_OF.get(w)} for w in _EXACT]
    + [{"word": w, "match": "allow"} for w in _ALLOW]
)


def normalize(word: str) -> str:
    return re.sub(r"[^a-zæøåäöé]", "", word.lower())


def find_hits(transcript: dict, wordlist: list[dict]) -> list[dict]:
    """Returnerer [{word, norm, rule, start, end, p, segment, context}]."""
    wl = [(normalize(w["word"]), w.get("match", "stem")) for w in wordlist
          if w.get("enabled", True)]
    allow = {w for w, m in wl if m == "allow" and w}
    exact = {w for w, m in wl if m == "exact" and w}
    # lengste stamme først, så "mørkuk" vinner over "kuk"
    stems = sorted((w for w, m in wl if m == "stem" and w), key=len, reverse=True)
    hits = []
    for si, seg in enumerate(transcript.get("segments", [])):
        words = seg.get("words", [])
        for wi, w in enumerate(words):
            n = normalize(w["w"])
            if not n or n in allow:
                continue
            rule = n if n in exact else next((s for s in stems if s in n), None)
            if rule is None:
                continue
            hits.append({"word": w["w"], "norm": n, "rule": rule,
                         "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3),
                         "p": round(float(w.get("p", 1.0)), 3),
                         "segment": si,
                         # noen ord før og etter, ikke hele (ofte lange) segmentet
                         "context": " ".join(x["w"] for x in words[max(0, wi - 7):wi + 8])})
    return hits
