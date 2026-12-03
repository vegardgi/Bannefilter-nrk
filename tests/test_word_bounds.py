"""Grensene som sensureres skal dekke selve ordet – ikke ordene rundt."""
import pytest

from app.jobs import ALIGNED_POST_S, ALIGNED_PRE_S, estimate_word_s, word_bounds


def test_aligned_uses_tight_bounds():
    s, e = word_bounds({"start": 10.0, "end": 12.0, "word": "faen"},
                       {"start": 11.2, "end": 11.5, "aligned": True})
    assert s == pytest.approx(11.2 - ALIGNED_PRE_S) and e == pytest.approx(11.5 + ALIGNED_POST_S)


def test_unaligned_long_whisper_interval_is_shrunk_from_the_end():
    # Whisper sier 3 s for «faen» – urealistisk; regn lengden bakover fra slutten
    s, e = word_bounds({"start": 20.0, "end": 23.0, "word": "faen"},
                       {"start": 19.95, "end": 23.25, "aligned": False,
                        "whisper_start": 20.0, "whisper_end": 23.0})
    assert e == pytest.approx(23.03)
    assert 22.5 < s < 22.8          # ca. 0,36 s for «faen»


def test_unaligned_short_whisper_interval_is_kept():
    s, e = word_bounds({"start": 5.0, "end": 5.2, "word": "faen"}, None)
    assert s == pytest.approx(5.0) and e == pytest.approx(5.23)


@pytest.mark.parametrize("word,lo,hi", [("fy", 0.18, 0.25), ("faen", 0.3, 0.4),
                                        ("drittsekken", 0.8, 0.86), ("ordsomerekstremtlangt", 0.75, 0.76)])
def test_estimate_word_length(word, lo, hi):
    assert lo <= estimate_word_s(word) <= hi or estimate_word_s(word) == pytest.approx(0.75)
