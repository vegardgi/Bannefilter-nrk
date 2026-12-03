"""FastAPI-app for Bannefilter for NRK TV.

Start: uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
Datamappe: miljøvariabel BANNEFILTER_DATA (standard ./data).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Mapping

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from .db import MATCH_TYPES, REPLACEMENT_MODES, REPLACEMENTS, Database, clean_category
from .jobs import (JobRunner, Modules, is_nrk_error, program_dir, recording_path, resolve_replacement,
                   words_index)

log = logging.getLogger("bannefilter")

STATIC_DIR = Path(__file__).parent / "static"


def default_data_dir() -> Path:
    return Path(os.environ.get("BANNEFILTER_DATA", "./data")).expanduser().resolve()


def keep_days() -> float:
    """Programmer (transkripsjon + treff) slettes automatisk så mange dager etter at
    de sist ble sett eller endret. 0 = aldri. Video/lyd lagres uansett ikke."""
    try:
        return float(os.environ.get("BANNEFILTER_KEEP_DAYS", "7"))
    except ValueError:
        return 7.0


MIN_PLAYABLE_S = 20.0   # så mye må være behandlet før avspilling kan starte

LEGACY_MEDIA = ("source.mp4", "video.mp4", "source.part.mp4", "video.part.mp4",
                "censored.part.m4a", "audio16k.part.wav")


# ------------------------------------------------------------------ modeller
class ProgramIn(BaseModel):
    url: str


class HitPatch(BaseModel):
    enabled: bool


class WordIn(BaseModel):
    word: str
    match: Literal["stem", "exact", "allow"] = "stem"
    replacement: Literal["beep", "silence", "recording"] = "beep"
    recording_id: int | None = None
    enabled: bool = True
    category: str | None = None


class WordPatch(BaseModel):
    word: str | None = None
    match: Literal["stem", "exact", "allow"] | None = None
    replacement: Literal["beep", "silence", "recording"] | None = None
    recording_id: int | None = None
    enabled: bool | None = None
    category: str | None = None


class RecordingPatch(BaseModel):
    name: str | None = None
    category: str | None = None


class SettingsPatch(BaseModel):
    replacement_mode: str | None = None


def create_app(data_dir: Path | str | None = None,
               modules: Mapping[str, Any] | None = None,
               start_worker: bool = True) -> FastAPI:
    """Lager appen. `modules` kan overstyre nrk/transcribe/matcher/audio (tester)."""
    mods = Modules(modules)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
        for noisy in ("httpx", "httpx2", "huggingface_hub", "faster_whisper"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        ddir = Path(data_dir).resolve() if data_dir else default_data_dir()
        (ddir / "programs").mkdir(parents=True, exist_ok=True)
        (ddir / "recordings").mkdir(parents=True, exist_ok=True)
        db = Database(ddir / "bannefilter.db")
        _seed_wordlist(db, mods)
        runner = JobRunner(db, ddir, mods)
        app.state.data_dir, app.state.db, app.state.runner, app.state.mods = ddir, db, runner, mods
        app.state.streamer = mods.stream.Streamer()
        stop = threading.Event()
        if start_worker:
            cleanup(db, runner, ddir, app.state.streamer)
            runner.start()
            if os.environ.get("BANNEFILTER_WARMUP", "1") != "0" and not modules:
                threading.Thread(target=_warm_up, name="bannefilter-oppvarming", daemon=True).start()
            threading.Thread(target=_cleanup_loop, args=(stop, db, runner, ddir, app.state.streamer),
                             name="bannefilter-cleanup", daemon=True).start()
        log.info("Bannefilter klar. Datamappe: %s", ddir)
        try:
            yield
        finally:
            stop.set()
            runner.stop(timeout=2.0)
            db.close()

    app = FastAPI(title="Bannefilter for NRK TV", lifespan=lifespan)

    # ----------------------------------------------------------- hjelpere
    def st(request: Request) -> tuple[Database, JobRunner, Path]:
        s = request.app.state
        return s.db, s.runner, s.data_dir

    def read_censor(ddir: Path, pid: str) -> dict | None:
        try:
            return json.loads((program_dir(ddir, pid) / "censor.json").read_text())
        except (OSError, ValueError):
            return None

    def program_out(p: dict, ddir: Path) -> dict:
        doc = read_censor(ddir, p["id"])
        video_url = playable_until = wait_s = None
        if doc is not None:
            safe = doc.get("safe_until")
            dur = float(p["duration_s"] or 0)
            if safe is None:
                playable_until = dur or None
            else:
                playable_until = max(0.0, float(safe) - 3.0)
                rate = doc.get("rate")
                if rate and dur:
                    # Hvor lenge bør man vente før man starter fra begynnelsen, for at
                    # avspillingen ikke skal ta igjen behandlingen? (30 s slakk)
                    left = max(0.0, dur - float(safe)) / float(rate)
                    wait_s = max(0.0, left - dur + 30.0)
            if safe is None or playable_until >= MIN_PLAYABLE_S:
                video_url = f"/hls/{p['id']}/master.m3u8?v={doc.get('build') or 0}"
        return {
            "id": p["id"], "url": p["url"], "title": p["title"], "duration_s": p["duration_s"],
            "status": p["status"], "progress": round(float(p["progress"] or 0), 4),
            "error": p["error"], "dirty": p["dirty"],
            "hits_total": p.get("hits_total", 0), "hits_enabled": p.get("hits_enabled", 0),
            "video_url": video_url, "created_at": p["created_at"],
            "playable_until": playable_until, "wait_s": None if wait_s is None else round(wait_s),
            "speed": (doc or {}).get("rate") if doc and doc.get("safe_until") is not None else None,
            "backend": (doc or {}).get("backend"),
        }

    def repl_ctx(db: Database) -> tuple[dict, str, list[dict]]:
        """Alt resolve_replacement trenger – samme valg som sensurplanen."""
        return words_index(db.list_words()), db.get_replacement_mode(), db.list_recordings()

    def resolve(h: dict, ctx: tuple[dict, str, list[dict]], ddir: Path) -> dict:
        idx, mode, recs = ctx
        return resolve_replacement(h, idx, ddir, mode, recs, h["program_id"])

    def hit_out(h: dict, ctx: tuple[dict, str, list[dict]], ddir: Path) -> dict:
        r = resolve(h, ctx, ddir)
        return {
            "id": h["id"], "program_id": h["program_id"], "word": h["word"], "rule": h["rule"],
            "start": h["start"], "end": h["end"], "enabled": h["enabled"], "context": h["context"],
            "replacement": r["replacement"], "recording_id": r["recording_id"],
        }

    def word_out(w: dict) -> dict:
        return {k: w[k] for k in ("id", "word", "match", "replacement", "recording_id", "enabled", "category")}

    def recording_out(r: dict) -> dict:
        return {"id": r["id"], "name": r["name"], "duration_s": r["duration_s"],
                "category": r.get("category"),
                "url": f"/media/recordings/{r['id']}.wav"}

    def get_program_or_404(db: Database, pid: str) -> dict:
        p = db.get_program(pid)
        if not p:
            raise HTTPException(404, "Fant ikke programmet.")
        return p

    def validate_word(db: Database, replacement: str | None, recording_id: int | None) -> None:
        if replacement == "recording":
            if recording_id is None:
                raise HTTPException(400, "Velg et opptak når erstatningen er «eget opptak».")
            if not db.get_recording(recording_id):
                raise HTTPException(400, "Fant ikke opptaket.")

    # ----------------------------------------------------------- programmer
    @app.post("/api/programs")
    def create_program(body: ProgramIn, request: Request) -> dict:
        db, runner, ddir = st(request)
        url = body.url.strip()
        if not url:
            raise HTTPException(400, "Lim inn en lenke til et program på NRK TV.")
        try:
            pid = request.app.state.mods.nrk.resolve_program_id(url)
        except Exception as e:
            if is_nrk_error(e):
                raise HTTPException(400, str(e))
            log.exception("resolve_program_id feilet")
            raise HTTPException(400, "Fant ikke noe NRK TV-program i lenken.")
        p = db.get_program(pid)
        if p is None:
            p = db.add_program(pid, url)
            runner.enqueue(pid, "process")
        elif p["status"] == "error" and not runner.is_active(pid):
            # Nytt forsøk på et program som feilet; fullført arbeid gjenbrukes.
            db.update_program(pid, status="queued", progress=0, error=None, url=url)
            runner.enqueue(pid, "process")
            p = db.get_program(pid)
        return program_out(p, ddir)

    @app.get("/api/programs")
    def list_programs(request: Request) -> list[dict]:
        db, _, ddir = st(request)
        return [program_out(p, ddir) for p in db.list_programs()]

    @app.get("/api/programs/{pid}")
    def get_program(pid: str, request: Request) -> dict:
        db, _, ddir = st(request)
        return program_out(get_program_or_404(db, pid), ddir)

    @app.delete("/api/programs/{pid}")
    def delete_program(pid: str, request: Request) -> dict:
        db, _, ddir = st(request)
        get_program_or_404(db, pid)
        db.delete_program(pid)
        request.app.state.streamer.forget(pid)
        # En eventuell pågående jobb oppdager slettingen ved neste steg og rydder selv.
        shutil.rmtree(program_dir(ddir, pid), ignore_errors=True)
        return {"ok": True}

    @app.post("/api/programs/{pid}/rebuild")
    def rebuild_program(pid: str, request: Request) -> dict:
        db, runner, ddir = st(request)
        p = get_program_or_404(db, pid)
        if not runner.is_active(pid):
            db.update_program(pid, status="queued", error=None,
                              progress=0.9 if db.has_transcript(pid) else 0)
        runner.enqueue(pid, "rebuild")
        return program_out(db.get_program(pid) or p, ddir)

    # ----------------------------------------------------------- treff
    @app.get("/api/programs/{pid}/hits")
    def list_hits(pid: str, request: Request) -> list[dict]:
        db, _, ddir = st(request)
        get_program_or_404(db, pid)
        ctx = repl_ctx(db)
        return [hit_out(h, ctx, ddir) for h in db.list_hits(pid)]

    @app.patch("/api/hits/{hit_id}")
    def patch_hit(hit_id: int, body: HitPatch, request: Request) -> dict:
        db, _, ddir = st(request)
        h = db.set_hit_enabled(hit_id, body.enabled)
        if not h:
            raise HTTPException(404, "Fant ikke treffet.")
        return hit_out(h, repl_ctx(db), ddir)

    @app.get("/api/programs/{pid}/hits/{hit_id}/preview")
    def preview_hit(pid: str, hit_id: int, request: Request, censored: int = 1) -> FileResponse:
        db, _, ddir = st(request)
        h = db.get_hit(hit_id)
        if not h or h["program_id"] != pid:
            raise HTTPException(404, "Fant ikke treffet.")
        r = resolve(h, repl_ctx(db), ddir)
        hit = {"start": h["start"], "end": h["end"], "replacement": r["replacement"],
               "recording_path": r["recording_path"]}
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="preview-")
        os.close(fd)
        try:
            src = stream_source(request, pid)
            request.app.state.mods.stream.render_preview(src, hit, Path(tmp), censored=bool(censored))
        except HTTPException:
            os.unlink(tmp)
            raise
        except Exception as e:
            os.unlink(tmp)
            log.exception("Forhåndsvisning feilet")
            raise HTTPException(502, f"Klarte ikke å lage lydprøve: {e}")
        return FileResponse(tmp, media_type="audio/wav",
                            background=BackgroundTask(os.unlink, tmp),
                            headers={"Cache-Control": "no-store"})

    # ----------------------------------------------------------- innstillinger
    @app.get("/api/settings")
    def get_settings(request: Request) -> dict:
        db, _, _ = st(request)
        return {"replacement_mode": db.get_replacement_mode()}

    @app.patch("/api/settings")
    def patch_settings(body: SettingsPatch, request: Request) -> dict:
        db, _, _ = st(request)
        if body.replacement_mode is not None:
            if body.replacement_mode not in REPLACEMENT_MODES:
                raise HTTPException(400, "Ugyldig erstatningsmodus. Velg «word» (per ord), "
                                         "«category» (per type) eller «random» (tilfeldig).")
            if body.replacement_mode != db.get_replacement_mode():
                db.set_replacement_mode(body.replacement_mode)
                db.mark_all_dirty()
        return {"replacement_mode": db.get_replacement_mode()}

    @app.get("/api/categories")
    def list_categories(request: Request) -> list[str]:
        db, _, _ = st(request)
        return db.categories()

    # ----------------------------------------------------------- ordliste
    @app.get("/api/wordlist")
    def list_words(request: Request) -> list[dict]:
        db, _, _ = st(request)
        return [word_out(w) for w in db.list_words()]

    @app.post("/api/wordlist")
    def add_word(body: WordIn, request: Request) -> dict:
        db, _, _ = st(request)
        word = body.word.strip()
        if not word:
            raise HTTPException(400, "Ordet kan ikke være tomt.")
        validate_word(db, body.replacement, body.recording_id)
        if db.find_word(word):
            raise HTTPException(409, f"«{word}» står allerede i ordlisten.")
        w = db.add_word(word, body.match, body.replacement,
                        body.recording_id if body.replacement == "recording" else None, body.enabled,
                        body.category)
        db.mark_all_dirty()
        return word_out(w)

    @app.patch("/api/wordlist/{word_id}")
    def patch_word(word_id: int, body: WordPatch, request: Request) -> dict:
        db, _, _ = st(request)
        cur = db.get_word(word_id)
        if not cur:
            raise HTTPException(404, "Fant ikke ordet.")
        fields = body.model_dump(exclude_unset=True)
        if "category" in fields:
            fields["category"] = clean_category(fields["category"])
        if "word" in fields:
            fields["word"] = (fields["word"] or "").strip()
            if not fields["word"]:
                raise HTTPException(400, "Ordet kan ikke være tomt.")
            other = db.find_word(fields["word"])
            if other and other["id"] != word_id:
                raise HTTPException(409, f"«{fields['word']}» står allerede i ordlisten.")
        for k in ("match", "replacement", "enabled"):
            if k in fields and fields[k] is None:
                del fields[k]
        replacement = fields.get("replacement", cur["replacement"])
        rec_id = fields.get("recording_id", cur["recording_id"])
        validate_word(db, replacement, rec_id)
        if replacement != "recording":
            fields["recording_id"] = None
        w = db.update_word(word_id, **fields)
        db.mark_all_dirty()
        return word_out(w)

    @app.delete("/api/wordlist/{word_id}")
    def delete_word(word_id: int, request: Request) -> dict:
        db, _, _ = st(request)
        if not db.delete_word(word_id):
            raise HTTPException(404, "Fant ikke ordet.")
        db.mark_all_dirty()
        return {"ok": True}

    # ----------------------------------------------------------- opptak
    @app.get("/api/recordings")
    def list_recordings(request: Request) -> list[dict]:
        db, _, _ = st(request)
        return [recording_out(r) for r in db.list_recordings()]

    @app.post("/api/recordings")
    def add_recording(request: Request, file: UploadFile = File(...), name: str = Form(""),
                      category: str = Form("")) -> dict:
        db, _, ddir = st(request)
        name = name.strip() or "Opptak"
        rec_id = db.add_recording(name, category)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in (".webm", ".mp4", ".m4a", ".ogg", ".wav", ".mp3", ".aac", ".caf"):
            suffix = ".webm" if "webm" in (file.content_type or "") else ".mp4"
        rec_dir = ddir / "recordings"
        upload = rec_dir / f"{rec_id}.upload{suffix}"
        out = recording_path(ddir, rec_id)
        try:
            with open(upload, "wb") as f:
                shutil.copyfileobj(file.file, f)
            if upload.stat().st_size == 0:
                raise ValueError("tom fil")
            duration = request.app.state.mods.audio.trim_recording(upload, out)
        except Exception as e:
            log.exception("Kunne ikke behandle opptak")
            db.delete_recording(rec_id)
            out.unlink(missing_ok=True)
            raise HTTPException(400, f"Klarte ikke å lese opptaket: {e}")
        finally:
            upload.unlink(missing_ok=True)
        db.set_recording_duration(rec_id, duration)
        if db.get_replacement_mode() != "word":
            db.mark_all_dirty()  # nytt opptak kan endre hvilke som velges
        return recording_out(db.get_recording(rec_id))

    @app.patch("/api/recordings/{rec_id}")
    def patch_recording(rec_id: int, body: RecordingPatch, request: Request) -> dict:
        db, _, _ = st(request)
        cur = db.get_recording(rec_id)
        if not cur:
            raise HTTPException(404, "Fant ikke opptaket.")
        fields = body.model_dump(exclude_unset=True)
        if "name" in fields:
            fields["name"] = (fields["name"] or "").strip()
            if not fields["name"]:
                raise HTTPException(400, "Opptaket må ha et navn.")
        if "category" in fields:
            fields["category"] = clean_category(fields["category"])
        r = db.update_recording(rec_id, **fields)
        if "category" in fields and fields["category"] != cur.get("category") \
                and db.get_replacement_mode() == "category":
            db.mark_all_dirty()
        return recording_out(r)

    @app.delete("/api/recordings/{rec_id}")
    def delete_recording(rec_id: int, request: Request) -> dict:
        db, _, ddir = st(request)
        used = any(w["recording_id"] == rec_id for w in db.list_words())
        if not db.delete_recording(rec_id):
            raise HTTPException(404, "Fant ikke opptaket.")
        recording_path(ddir, rec_id).unlink(missing_ok=True)
        if used or db.get_replacement_mode() != "word":
            db.mark_all_dirty()
        return {"ok": True}

    # ----------------------------------------------------------- media
    @app.api_route("/media/recordings/{rec_id}.wav", methods=["GET", "HEAD"])
    def recording_file(rec_id: int, request: Request) -> FileResponse:
        _, _, ddir = st(request)
        path = recording_path(ddir, rec_id)
        if not path.exists():
            raise HTTPException(404, "Fant ikke opptaket.")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-cache"})

    # ----------------------------------------------------------- strømming (HLS)
    def stream_source(request: Request, pid: str):
        """NRK-kilden for et program. Henter ny strømadresse fra NRK hvis den gamle
        ikke virker lenger."""
        db, _, _ = st(request)
        p = get_program_or_404(db, pid)
        streamer, mods = request.app.state.streamer, request.app.state.mods

        def fresh_url() -> str:
            m = mods.nrk.fetch_manifest(pid)
            db.update_program(pid, hls_url=m["hls_url"])
            return m["hls_url"]

        try:
            try:
                return streamer.source(pid, lambda: p.get("hls_url") or fresh_url())
            except mods.stream.StreamError:
                streamer.forget(pid)
                return streamer.source(pid, fresh_url)
        except Exception as e:
            if is_nrk_error(e) or isinstance(e, mods.stream.StreamError):
                raise HTTPException(502, str(e))
            raise

    def stream_plan(request: Request, pid: str):
        db, _, ddir = st(request)
        get_program_or_404(db, pid)
        f = program_dir(ddir, pid) / "censor.json"
        try:
            version = str(f.stat().st_mtime_ns)
        except OSError:
            raise HTTPException(409, "Programmet er ikke ferdig behandlet ennå.")
        streamer = request.app.state.streamer
        plan = streamer.plan(pid)
        if plan is None or plan.version != version:
            doc = json.loads(f.read_text())
            plan = request.app.state.mods.stream.CensorPlan(doc["hits"], version,
                                                            safe_until=doc.get("safe_until"))
            streamer.set_plan(pid, plan)
        return plan

    playlist_headers = {"Cache-Control": "no-cache"}

    @app.get("/hls/{pid}/master.m3u8")
    def hls_master(pid: str, request: Request) -> Response:
        _, _, ddir = st(request)
        stream_plan(request, pid)
        src = stream_source(request, pid)
        try:  # sist sett – brukes av automatisk sletting
            (program_dir(ddir, pid) / "viewed").touch()
        except OSError:
            pass
        return Response(src.master_playlist(), media_type="application/vnd.apple.mpegurl",
                        headers=playlist_headers)

    @app.get("/hls/{pid}/v{n}.m3u8")
    def hls_media(pid: str, n: int, request: Request) -> Response:
        plan = stream_plan(request, pid)
        src = stream_source(request, pid)
        try:
            text = src.media_playlist(n, safe_until=plan.safe_until)
        except request.app.state.mods.stream.StreamError as e:
            raise HTTPException(404, str(e))
        return Response(text, media_type="application/vnd.apple.mpegurl", headers=playlist_headers)

    @app.get("/hls/{pid}/v{n}/{i}.ts")
    def hls_segment(pid: str, n: int, i: int, request: Request) -> Response:
        plan = stream_plan(request, pid)
        src = stream_source(request, pid)
        try:
            data = request.app.state.streamer.segment(pid, src, n, i, plan)
        except (request.app.state.mods.stream.NotFound, request.app.state.mods.stream.NotReady) as e:
            raise HTTPException(404, str(e))
        except request.app.state.mods.stream.StreamError as e:
            log.warning("Bit %s/%s/%s feilet: %s", pid, n, i, e)
            raise HTTPException(502, str(e))
        return Response(data, media_type="video/mp2t", headers={"Cache-Control": "no-cache"})

    # ----------------------------------------------------------- frontend
    @app.get("/", include_in_schema=False)
    def index() -> Any:
        index_html = STATIC_DIR / "index.html"
        if index_html.exists():
            return FileResponse(index_html, media_type="text/html",
                                headers={"Cache-Control": "no-cache"})
        return HTMLResponse("<!doctype html><meta charset=utf-8><title>Bannefilter</title>"
                            "<p>Frontend mangler (app/static/index.html).</p>")

    app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")
    return app


def _warm_up() -> None:
    """Laster tale- og justeringsmodellene i bakgrunnen ved oppstart, så det første
    programmet kommer raskt i gang."""
    from . import align, transcribe
    t = time.monotonic()
    transcribe.warm_up()
    try:
        align.get_aligner()
    except Exception:  # noqa: BLE001
        log.exception("Kunne ikke forhåndslaste justeringsmodellen")
    log.info("Modellene er lastet (%.0f s)", time.monotonic() - t)


def cleanup(db: Database, runner: JobRunner, ddir: Path, streamer=None) -> None:
    """Fjerner mediefiler fra eldre versjoner (video ble lagret før) og sletter
    programmer som ikke er sett eller endret på BANNEFILTER_KEEP_DAYS dager."""
    days = keep_days()
    now = time.time()
    for p in db.list_programs():
        pid = p["id"]
        if runner.is_active(pid):
            continue
        pdir = program_dir(ddir, pid)
        for name in LEGACY_MEDIA:
            (pdir / name).unlink(missing_ok=True)
        if p["status"] in ("ready", "error"):
            (pdir / "audio16k.wav").unlink(missing_ok=True)
        if days <= 0:
            continue
        last = p.get("created_at") or 0
        for f in ("viewed", "censor.json"):
            try:
                last = max(last, (pdir / f).stat().st_mtime)
            except OSError:
                pass
        if now - last > days * 86400:
            log.info("Sletter %s automatisk (ikke brukt på %.0f dager)", pid, days)
            db.delete_program(pid)
            if streamer is not None:
                streamer.forget(pid)
            shutil.rmtree(pdir, ignore_errors=True)


def _cleanup_loop(stop: threading.Event, db, runner, ddir, streamer) -> None:
    while not stop.wait(3600):
        try:
            cleanup(db, runner, ddir, streamer)
        except Exception:
            log.exception("Automatisk opprydding feilet")


def _seed_wordlist(db: Database, mods: Modules) -> None:
    """Fyller ordlisten fra matcher.DEFAULT_WORDLIST ved første oppstart."""
    if db.get_meta("wordlist_seeded"):
        _fill_categories(db, mods)
        return
    try:
        entries = list(mods.matcher.DEFAULT_WORDLIST)
    except Exception:
        log.warning("Kunne ikke laste standard-ordlisten; prøver igjen ved neste oppstart.",
                    exc_info=True)
        return
    db.seed_words(entries)
    db.set_meta("wordlist_seeded", "1")
    db.set_meta("categories_seeded", "1")


def _fill_categories(db: Database, mods: Modules) -> None:
    """Migrering: ord i en eldre database uten type får standardtypen (én gang)."""
    if db.get_meta("categories_seeded"):
        return
    try:
        entries = list(mods.matcher.DEFAULT_WORDLIST)
    except Exception:
        log.warning("Kunne ikke laste standard-ordlisten for typer.", exc_info=True)
        return
    db.fill_missing_categories(entries)
    db.set_meta("categories_seeded", "1")


app = create_app()
