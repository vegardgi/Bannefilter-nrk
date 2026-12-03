"""Bakgrunnspipeline: hent info → last ned lyd → transkriber → match/finjuster → sensurplan.

Ingen video lagres: avspilling strømmes fra NRK via app.stream, som sensurerer
bitene med banneord underveis. Lydsporet (16 kHz) ligger bare midlertidig på disk
til transkripsjon og finjustering er ferdig.

Én arbeidertråd behandler én jobb om gangen fra en kø. Transkripsjonen lagres,
så ombygging (ny ordliste, av/på-valg) ikke krever ny transkribering.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .db import Database

log = logging.getLogger("bannefilter.jobs")

# Andel av total fremdrift per steg (start, slutt).
STAGES = {
    "fetching": (0.0, 0.02),
    "downloading": (0.02, 0.20),
    "transcribing": (0.20, 0.90),
    "matching": (0.90, 0.92),
    "building": (0.92, 1.0),
}


class Modules:
    """Lat import av pipeline-modulene. Kan overstyres (tester) med et oppslag
    {navn: modul-lignende objekt}."""

    NAMES = ("nrk", "transcribe", "matcher", "audio", "align", "stream")

    def __init__(self, overrides: Mapping[str, Any] | None = None):
        self._overrides = dict(overrides or {})

    @property
    def overrides(self) -> dict:
        return self._overrides

    @property
    def has_overrides(self) -> bool:
        return bool(self._overrides)

    def __getattr__(self, name: str) -> Any:
        if name not in self.NAMES:
            raise AttributeError(name)
        if name in self._overrides:
            return self._overrides[name]
        return importlib.import_module(f"app.{name}")


class Cancelled(Exception):
    pass


def program_dir(data_dir: Path, pid: str) -> Path:
    return Path(data_dir) / "programs" / pid


def recording_path(data_dir: Path, rec_id: int) -> Path:
    return Path(data_dir) / "recordings" / f"{rec_id}.wav"


def word_key(word: str) -> str:
    """Nøkkel for oppslag fra Hit.rule til ordliste-ord (tåler matcherens normalisering)."""
    return re.sub(r"[^\w]", "", (word or "").lower())


def _stable_index(program_id: str, start: float, word: str, n: int) -> int:
    """Deterministisk (på tvers av kall og prosesser) valg blant n kandidater."""
    key = f"{program_id}|{round(float(start), 2):.2f}|{(word or '').strip().lower()}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % n


def _cat_key(c: str | None) -> str:
    return (c or "").strip().casefold()


ALIGN_CACHE_VERSION = 2
# Justerte grenser ligger tett på ordet; forced alignment setter ofte starten litt
# sent (særlig ved «sj»/«f»-lyder) og slutten litt tidlig.
ALIGNED_PRE_S, ALIGNED_POST_S = 0.04, 0.02


def estimate_word_s(word: str) -> float:
    """Omtrentlig talelengde for et ord (brukes når finjusteringen ikke lyktes)."""
    n = len(re.sub(r"[^\wæøå]", "", (word or "").lower()))
    return min(max(0.07 * n + 0.08, 0.18), 0.75)


def word_bounds(hit: dict, cached: dict | None) -> tuple[float, float]:
    """Grensene som sensureres: bare selve ordet.

    Finjustert: justerte grenser med litt slakk. Ikke finjustert: Whispers ordslutt
    er ganske presis, mens starten ofte er altfor tidlig og ordet altfor langt (til
    og med flere sekunder) – da regnes en realistisk lengde bakover fra slutten."""
    if cached and cached.get("aligned"):
        return (round(max(0.0, cached["start"] - ALIGNED_PRE_S), 3),
                round(cached["end"] + ALIGNED_POST_S, 3))
    ws = float((cached or {}).get("whisper_start", hit["start"]))
    we = float((cached or {}).get("whisper_end", hit["end"]))
    est = estimate_word_s(hit.get("word") or hit.get("norm") or "")
    start = max(ws, we - est)
    return round(max(0.0, start), 3), round(we + 0.03, 3)


def resolve_replacement(hit: dict, words_by_name: Mapping[str, dict], data_dir: Path,
                        mode: str = "word", recordings: Sequence[dict] | None = None,
                        program_id: str | None = None) -> dict:
    """Erstatning for et treff.

    mode "word": ordliste-ordet som traff (hit.rule) bestemmer (pip/stillhet/opptak).
    mode "category": et opptak med samme type som ordet; flere i typen velges stabilt tilfeldig.
    mode "random": et stabilt tilfeldig av alle opptakene.
    Finnes ingen aktuelle opptak (med fil), brukes ordets egen erstatning."""
    word = words_by_name.get(word_key(hit.get("rule") or hit.get("word") or ""))
    rec_id = None
    if mode in ("category", "random") and recordings:
        usable = sorted((r for r in recordings if recording_path(data_dir, r["id"]).exists()),
                        key=lambda r: r["id"])
        if mode == "category":
            cat = _cat_key(word.get("category") if word else None)
            usable = [r for r in usable if cat and _cat_key(r.get("category")) == cat]
        if usable:
            pid = program_id if program_id is not None else (hit.get("program_id") or "")
            pick = usable[_stable_index(pid, hit["start"], hit.get("word") or "", len(usable))]
            rec_id = pick["id"]
            return {"replacement": "recording", "recording_id": rec_id,
                    "recording_path": recording_path(data_dir, rec_id)}
    replacement = word["replacement"] if word else "beep"
    rec_id = word["recording_id"] if word else None
    rec_path = None
    if replacement == "recording":
        rec_path = recording_path(data_dir, rec_id) if rec_id is not None else None
        if rec_path is None or not rec_path.exists():
            replacement, rec_path = "beep", None
    return {"replacement": replacement, "recording_id": rec_id if replacement == "recording" else None,
            "recording_path": rec_path}


def words_index(words: list[dict]) -> dict[str, dict]:
    return {word_key(w["word"]): w for w in words}


def is_nrk_error(e: BaseException) -> bool:
    """NrkError gjenkjennes på klassenavn, slik at nrk-modulen kan importeres lat."""
    return any(c.__name__ == "NrkError" for c in type(e).__mro__)


class JobRunner:
    def __init__(self, db: Database, data_dir: Path, modules: Modules | None = None):
        self.db = db
        self.data_dir = Path(data_dir)
        self.m = modules or Modules()
        self._q: queue.Queue[str | None] = queue.Queue()
        self._pending: dict[str, str] = {}  # pid -> "process" | "rebuild"
        self._lock = threading.Lock()
        self._current: str | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------ kø
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="bannefilter-worker", daemon=True)
        self._thread.start()
        # Programmer som sto midt i en jobb ved forrige avslutning legges i kø igjen.
        for pid in self.db.busy_program_ids():
            self.enqueue(pid, "process")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout)

    def enqueue(self, pid: str, kind: str = "process") -> None:
        with self._lock:
            prev = self._pending.get(pid)
            if prev is not None:
                if prev == "rebuild" and kind == "process":
                    self._pending[pid] = "process"
                return
            self._pending[pid] = kind
        self._q.put(pid)

    def is_active(self, pid: str) -> bool:
        with self._lock:
            return pid == self._current or pid in self._pending

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Hjelper for tester: vent til køen er tom og ingen jobb kjører."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if not self._pending and self._current is None:
                    return True
            time.sleep(0.01)
        return False

    def _run(self) -> None:
        while not self._stop.is_set():
            pid = self._q.get()
            if pid is None:
                break
            with self._lock:
                kind = self._pending.pop(pid, None)
                if kind is None:
                    continue
                self._current = pid
            try:
                if kind == "rebuild":
                    self.rebuild(pid)
                else:
                    self.process(pid)
            except Exception:  # pragma: no cover - siste skanse
                log.exception("Uventet feil i arbeider for %s", pid)
            finally:
                with self._lock:
                    self._current = None

    # ------------------------------------------------------ hjelpere
    def _check(self, pid: str) -> dict:
        p = self.db.get_program(pid)
        if p is None:
            raise Cancelled(pid)
        return p

    def _stage(self, pid: str, stage: str, frac: float = 0.0) -> None:
        self._check(pid)
        lo, hi = STAGES[stage]
        self.db.update_program(pid, status=stage, progress=lo + (hi - lo) * frac, error=None)

    def _progress_cb(self, pid: str, stage: str) -> Callable[[float], None]:
        lo, hi = STAGES[stage]
        state = {"t": 0.0, "v": -1.0}

        def cb(frac: float) -> None:
            try:
                f = min(max(float(frac), 0.0), 1.0)
            except (TypeError, ValueError):
                return
            now = time.monotonic()
            if f < 1.0 and now - state["t"] < 0.5 and f - state["v"] < 0.01:
                return
            state["t"], state["v"] = now, f
            self.db.update_program(pid, progress=lo + (hi - lo) * f)

        return cb

    def _fail(self, pid: str, msg: str, **extra: Any) -> None:
        if self.db.get_program(pid) is not None:
            self.db.update_program(pid, status="error", error=msg, **extra)
        else:  # slettet underveis – rydd opp filer jobben kan ha laget
            shutil.rmtree(program_dir(self.data_dir, pid), ignore_errors=True)

    # ------------------------------------------------------ pipeline
    def process(self, pid: str) -> None:
        try:
            self._process(pid)
        except Cancelled:
            log.info("Jobb for %s avbrutt (program slettet)", pid)
            shutil.rmtree(program_dir(self.data_dir, pid), ignore_errors=True)
        except Exception as e:
            if is_nrk_error(e):  # str(e) er allerede en norsk melding til bruker
                log.warning("NRK-feil for %s: %s", pid, e)
                self._fail(pid, str(e))
            else:
                log.exception("Feil under behandling av %s", pid)
                self._fail(pid, f"Noe gikk galt under behandlingen: {e}")

    def _process(self, pid: str) -> None:
        p = self._check(pid)
        pdir = program_dir(self.data_dir, pid)
        pdir.mkdir(parents=True, exist_ok=True)
        wav = pdir / "audio16k.wav"
        have_transcript = self.db.has_transcript(pid)

        # 1) fetching – manifestet hentes på nytt (HLS-lenker kan endre seg).
        self._stage(pid, "fetching")
        if not have_transcript or not p.get("title"):
            manifest = self.m.nrk.fetch_manifest(pid)
            self.db.update_program(
                pid,
                title=manifest.get("title") or p.get("title"),
                duration_s=manifest.get("duration_s") or p.get("duration_s"),
                hls_url=manifest.get("hls_url"),
            )
            p = self._check(pid)

        build = time.time_ns()
        if not have_transcript and self._progressive_ok():
            # 2+3) last ned og transkriber fortløpende; avspilling kan starte underveis
            self._progressive(pid, p, wav, build)
        else:
            # 2) downloading – kun lydsporet, som 16 kHz mono (video lagres aldri).
            self._stage(pid, "downloading")
            if not have_transcript and not wav.exists():
                self._download_audio(pid, p, wav, progress=True)

            # 3) transcribing
            self._stage(pid, "transcribing")
            if not have_transcript:
                transcript = self.m.transcribe.transcribe(wav, progress_cb=self._progress_cb(pid, "transcribing"))
                self._check(pid)
                transcript["complete"] = True
                self.db.save_transcript(pid, transcript)
                if p.get("duration_s") is None and transcript.get("duration"):
                    self.db.update_program(pid, duration_s=float(transcript["duration"]))

        # 4+5) matching + building
        self._match_and_build(pid, build=build)

    # ------------------------------------------------- fortløpende behandling
    FIRST_CHUNK_S = 30.0    # kort første vindu, så avspilling kan starte raskt
    CHUNK_S = 120.0         # deretter lange vinduer (korte vinduer er mye tregere per sekund lyd)
    COMMIT_MARGIN_S = 4.0   # segmenter så nær vindusslutten transkriberes på nytt i neste vindu

    MIN_UPDATE_S = 8.0      # oppdater avspillingsgrensen minst så mange sekunder om gangen

    def _window_by_groups(self, pid: str, transcript: dict, audio, pos: float, end: float,
                          final: bool, progress) -> float:
        """Transkriberer vinduet [pos, end) gruppe for gruppe og flytter grensen etter
        hver ferdige gruppe. En siste gruppe som når helt ut til vinduets slutt kan
        være kuttet midt i tale; den tas på nytt i neste vindu. Returnerer ny posisjon."""
        last_update = pos
        for g in self.m.transcribe.transcribe_groups(audio, pos):
            self._check(pid)
            cut = g["last"] and not final and g["end"] >= end - 0.3
            if cut and g["start"] > pos + 1.0:
                progress(g["start"])              # alt før gruppen er ferdig (pause)
                return g["start"]                 # gruppen tas på nytt i neste vindu
            transcript["segments"] += g["segments"]
            if g["last"]:
                break
            if g["end"] - last_update >= self.MIN_UPDATE_S:
                progress(g["end"])
                last_update = g["end"]
        progress(end)                             # resten av vinduet er ferdig (eller stille)
        return end

    def _progressive_ok(self) -> bool:
        return (hasattr(self.m.transcribe, "transcribe_window")
                and hasattr(self.m.nrk, "AudioDownload"))

    def _progressive(self, pid: str, p: dict, wav: Path, build: int) -> None:
        """Laster ned lyd og transkriberer i vinduer på CHUNK_S sekunder. Etter hvert
        vindu oppdateres treff og sensurplan, slik at alt fram til `safe_until` kan
        strømmes mens resten behandles."""
        prev = self.db.get_transcript(pid) or {}
        transcript = {"segments": list(prev.get("segments", [])), "complete": False,
                      "transcribed_until": float(prev.get("transcribed_until", 0.0))}
        wav.unlink(missing_ok=True)
        self._stage(pid, "transcribing")
        dl = self.m.nrk.AudioDownload(p["hls_url"], wav, p.get("duration_s")).start()
        total = float(p.get("duration_s") or 0.0)
        pos = transcript["transcribed_until"]
        t_start, pos_start = None, pos   # fartsmåling starter etter første vindu (modellasting)
        first = True
        try:
            while True:
                self._check(pid)
                chunk = self.FIRST_CHUNK_S if first else self.CHUNK_S
                avail = dl.wait_for(pos + chunk)
                end = min(pos + chunk, avail)
                final = dl.done and end >= dl.available_s - 0.05
                if final and end - pos < 0.3:
                    break
                audio = self.m.transcribe.read_wav_window(wav, pos, end)
                t_win = time.monotonic()
                if hasattr(self.m.transcribe, "transcribe_groups"):
                    # Gruppe for gruppe: avspillingsgrensen flyttes etter hvert taleavsnitt
                    # (maks 30 s tale) i stedet for etter hele vinduet.
                    def progress(committed: float) -> None:
                        nonlocal t_start, pos_start, first
                        transcript["transcribed_until"] = committed
                        self.db.save_transcript(pid, transcript)
                        rate = None
                        if t_start is None:
                            t_start, pos_start = time.monotonic(), committed
                        elif time.monotonic() > t_start:
                            rate = (committed - pos_start) / (time.monotonic() - t_start)
                        first = False
                        if total:
                            lo, hi = STAGES["transcribing"]
                            self.db.update_program(pid, progress=lo + (hi - lo) * min(1.0, committed / total))
                        self._match_and_build(pid, build=build, safe_until=committed, rate=rate)

                    pos = self._window_by_groups(pid, transcript, audio, pos, end, final, progress)
                    log.info("%s: transkriberte til %.0f s (vindu på %.1f s)", pid, pos,
                             time.monotonic() - t_win)
                    if final:
                        break
                    continue
                segs = self.m.transcribe.transcribe_window(audio, pos)
                log.info("%s: transkriberte %.0f–%.0f s på %.1f s", pid, pos, end, time.monotonic() - t_win)
                if final:
                    keep, new_pos = segs, end
                else:
                    keep = [x for x in segs if x["end"] <= end - self.COMMIT_MARGIN_S]
                    if keep:
                        last = keep[-1]["words"][-1]["end"] if keep[-1].get("words") else keep[-1]["end"]
                        new_pos = max(last, pos + 1.0)
                    elif not segs:
                        new_pos = max(end - self.COMMIT_MARGIN_S, pos + 1.0)
                    elif segs[0]["start"] >= pos + 1.0:
                        # Talen starter sent i vinduet: ta den i neste vindu, ingenting går tapt.
                        new_pos = min(end - self.COMMIT_MARGIN_S, segs[0]["start"])
                    else:
                        # Ett langt segment over hele vinduet: behold alt.
                        keep, new_pos = segs, end
                transcript["segments"] += keep
                transcript["transcribed_until"] = new_pos
                pos = new_pos
                if final:
                    break
                self.db.save_transcript(pid, transcript)
                rate = None
                if t_start is None:
                    t_start, pos_start = time.monotonic(), pos
                else:
                    elapsed = time.monotonic() - t_start
                    rate = (pos - pos_start) / elapsed if elapsed > 0 else None
                first = False
                if total:
                    lo, hi = STAGES["transcribing"]
                    self.db.update_program(pid, progress=lo + (hi - lo) * min(1.0, pos / total))
                self._match_and_build(pid, build=build, safe_until=pos, rate=rate)
        finally:
            dl.stop()
        transcript["complete"] = True
        transcript["duration"] = dl.available_s
        self._check(pid)
        self.db.save_transcript(pid, transcript)
        if not p.get("duration_s"):
            self.db.update_program(pid, duration_s=dl.available_s)

    def _download_audio(self, pid: str, p: dict, wav: Path, progress: bool = False) -> None:
        tmp = wav.with_name("audio16k.part.wav")
        tmp.unlink(missing_ok=True)
        try:
            self.m.nrk.download_audio16k(
                p["hls_url"], tmp, duration_s=p.get("duration_s"),
                progress_cb=self._progress_cb(pid, "downloading") if progress else None)
            self._check(pid)
            os.replace(tmp, wav)
        finally:
            tmp.unlink(missing_ok=True)

    def rebuild(self, pid: str) -> None:
        """Match på nytt fra lagret transkripsjon og oppdater sensurplanen. Ingen ny transkribering."""
        p = self.db.get_program(pid)
        if p is None:
            return
        if not self.db.has_transcript(pid):
            # Mangler grunnlag – kjør hele (gjenopptakbare) pipelinen.
            self.process(pid)
            return
        try:
            self._match_and_build(pid)
        except Cancelled:
            shutil.rmtree(program_dir(self.data_dir, pid), ignore_errors=True)
        except Exception as e:
            if is_nrk_error(e):
                self._fail(pid, str(e), dirty=True)
            else:
                log.exception("Feil under ny bygging av %s", pid)
                self._fail(pid, f"Klarte ikke å bygge på nytt: {e}", dirty=True)

    def _refine(self, pid: str, transcript: dict, found: list[dict]) -> list[dict]:
        """Finjusterer tidskodene med forced alignment. Resultatet caches per treff
        (Whisper-start + ord), så ombygging ikke justerer de samme treffene på nytt
        og treffene beholder stabile tider/id-er. Lyden som trengs, hentes ved behov
        og slettes etterpå."""
        if self.m.has_overrides and "align" not in self.m.overrides:
            return found  # tester med falske moduler
        pdir = program_dir(self.data_dir, pid)
        cache_file = pdir / "align.json"
        try:
            doc = json.loads(cache_file.read_text())
            # Eldre format (uten versjon) lagret ferdig utvidede tider – forkastes.
            cache = doc.get("hits", {}) if doc.get("version") == ALIGN_CACHE_VERSION else {}
        except (OSError, ValueError, AttributeError):
            cache = {}
        key = lambda h: f"{float(h['start']):.3f}|{h.get('norm') or h.get('word')}"
        todo = [h for h in found if key(h) not in cache]
        if todo:
            try:
                wav = pdir / "audio16k.wav"
                if not wav.exists():
                    self._stage(pid, "downloading")
                    m = self.m.nrk.fetch_manifest(pid)  # strømadressen kan ha endret seg
                    self.db.update_program(pid, hls_url=m["hls_url"])
                    self._download_audio(pid, self._check(pid), wav)
                    self._stage(pid, "matching")
                refined = self.m.align.refine_hits(wav, transcript, todo)
                for h, r in zip(todo, refined):
                    cache[key(h)] = {"start": r["start"], "end": r["end"],
                                     "aligned": bool(r.get("aligned")),
                                     "whisper_start": r.get("whisper_start", h["start"]),
                                     "whisper_end": r.get("whisper_end", h["end"])}
                cache_file.write_text(json.dumps({"version": ALIGN_CACHE_VERSION, "hits": cache}))
            except Exception:
                log.exception("Finjustering av tidskoder feilet for %s – bruker Whisper-tidene", pid)
        out = []
        for h in found:
            c = cache.get(key(h))
            start, end = word_bounds(h, c)
            out.append({**h, "start": start, "end": end})
        return out

    def _match_and_build(self, pid: str, build: int | None = None,
                         safe_until: float | None = None, rate: float | None = None) -> None:
        """Matcher, finjusterer og skriver sensurplanen. Med safe_until er det en
        delvis plan under fortløpende behandling (status endres ikke, lyden beholdes)."""
        partial = safe_until is not None
        pdir = program_dir(self.data_dir, pid)
        pdir.mkdir(parents=True, exist_ok=True)

        # matching – dirty nullstilles her: endringer gjort etter dette tidspunktet
        # er ikke med i bygget og skal gi dirty=true igjen.
        if not partial:
            self._stage(pid, "matching")
            self.db.update_program(pid, dirty=False)
        transcript = self.db.get_transcript(pid)
        words = self.db.list_words()
        wordlist = [{"word": w["word"], "match": w["match"]} for w in words if w["enabled"]]
        found = self.m.matcher.find_hits(transcript, wordlist)
        try:
            found = self._refine(pid, transcript, found)
        finally:
            if not partial:
                # Lyden trengs ikke lenger – ingenting av programmet blir liggende.
                (pdir / "audio16k.wav").unlink(missing_ok=True)
        self._check(pid)
        hits = self.db.replace_hits(pid, found)

        # building – sensurplanen som strømmingen bruker (bare tider og valg, ingen lyd).
        if not partial:
            self._stage(pid, "building")
        idx = words_index(words)
        mode = self.db.get_replacement_mode()
        recs = self.db.list_recordings()
        plan = []
        for h in hits:
            if not h["enabled"]:
                continue
            r = resolve_replacement(h, idx, self.data_dir, mode, recs, pid)
            plan.append({"start": h["start"], "end": h["end"], "word": h["word"],
                         "replacement": r["replacement"],
                         "recording_path": str(r["recording_path"]) if r["recording_path"] else None})
        if build is None:
            build = time.time_ns()
        backend = None
        if hasattr(self.m.transcribe, "backend"):
            try:
                backend = "Apple-GPU" if self.m.transcribe.backend() == "mlx" else "CPU"
            except Exception:  # noqa: BLE001
                backend = None
        doc = {"hits": plan, "build": build, "safe_until": safe_until, "rate": rate,
               "backend": backend,
               "updated": time.time()}
        tmp = pdir / "censor.part.json"
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, pdir / "censor.json")
        if partial:
            return
        self.db.update_program(pid, status="ready", progress=1.0, error=None, built_at=time.time())
