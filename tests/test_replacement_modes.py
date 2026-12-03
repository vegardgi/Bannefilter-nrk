"""Erstatningsmodus (per ord / per type / tilfeldig), typer og migrering."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app import matcher
from app.db import Database
from app.jobs import recording_path, resolve_replacement, words_index
from test_api import PID, add_program, env, plan_hits, wait  # noqa: F401  (fixture env)


# ------------------------------------------------------------------ hjelpere
def upload(env, name, category=None, data=b"lyd"):
    form = {"name": name}
    if category is not None:
        form["category"] = category
    r = env.client.post("/api/recordings", data=form, files={"file": ("a.webm", data, "audio/webm")})
    assert r.status_code == 200, r.text
    return r.json()


def word(env, name):
    return next(w for w in env.client.get("/api/wordlist").json() if w["word"] == name)


def set_mode(env, mode):
    r = env.client.patch("/api/settings", json={"replacement_mode": mode})
    assert r.status_code == 200, r.text


def rebuild(env):
    env.client.post(f"/api/programs/{PID}/rebuild")
    wait(env)


def hit_rec_ids(env):
    return [h["recording_id"] for h in env.client.get(f"/api/programs/{PID}/hits").json()]


def plan_rec_ids(env):
    return [Path(h["recording_path"]).stem if h["recording_path"] else None for h in plan_hits(env)]


# --------------------------------------------------------------- migrering
def test_migrates_old_database_without_category_columns(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE recordings (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            duration_s REAL NOT NULL DEFAULT 0, created_at REAL NOT NULL);
        CREATE TABLE words (id INTEGER PRIMARY KEY AUTOINCREMENT, word TEXT NOT NULL UNIQUE COLLATE NOCASE,
            match TEXT NOT NULL DEFAULT 'stem', replacement TEXT NOT NULL DEFAULT 'beep',
            recording_id INTEGER REFERENCES recordings(id) ON DELETE SET NULL,
            enabled INTEGER NOT NULL DEFAULT 1);
        INSERT INTO words(word, match) VALUES('faen','stem'),('egetord','stem');
        INSERT INTO recordings(name, created_at) VALUES('gammel', 1.0);
    """)
    con.commit()
    con.close()
    db = Database(path)
    try:
        assert db.find_word("faen")["category"] is None
        assert db.get_recording(1)["category"] is None
        Database(path).close()  # idempotent
    finally:
        db.close()


def test_startup_fills_categories_for_existing_words_only_once(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from types import SimpleNamespace

    path = tmp_path / "bannefilter.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE recordings (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            duration_s REAL NOT NULL DEFAULT 0, created_at REAL NOT NULL);
        CREATE TABLE words (id INTEGER PRIMARY KEY AUTOINCREMENT, word TEXT NOT NULL UNIQUE COLLATE NOCASE,
            match TEXT NOT NULL DEFAULT 'stem', replacement TEXT NOT NULL DEFAULT 'beep',
            recording_id INTEGER, enabled INTEGER NOT NULL DEFAULT 1);
        INSERT INTO meta VALUES('wordlist_seeded','1');
        INSERT INTO words(word, match) VALUES('faen','stem'),('Dritt','stem'),('egetord','stem');
    """)
    con.commit()
    con.close()
    mods = {"matcher": SimpleNamespace(DEFAULT_WORDLIST=matcher.DEFAULT_WORDLIST,
                                       find_hits=matcher.find_hits)}
    app = create_app(data_dir=tmp_path, modules=mods, start_worker=False)
    with TestClient(app) as c:
        cats = {w["word"]: w["category"] for w in c.get("/api/wordlist").json()}
        assert cats == {"faen": "Djevelen", "Dritt": "Skitt", "egetord": None}
        # brukeren fjerner typen – den fylles ikke inn igjen ved neste oppstart
        wid = next(w["id"] for w in c.get("/api/wordlist").json() if w["word"] == "faen")
        assert c.patch(f"/api/wordlist/{wid}", json={"category": ""}).json()["category"] is None
    with TestClient(create_app(data_dir=tmp_path, modules=mods, start_worker=False)) as c:
        assert next(w for w in c.get("/api/wordlist").json() if w["word"] == "faen")["category"] is None


def test_default_wordlist_has_categories():
    cats = {w["word"]: w.get("category") for w in matcher.DEFAULT_WORDLIST}
    assert cats["faen"] == cats["fan"] == cats["søren"] == "Djevelen"
    assert cats["kuk"] == cats["rasshøl"] == cats["hora"] == "Kropp"
    assert cats["dritt"] == cats["piss"] == "Skitt"
    assert cats["fuck"] == cats["bitch"] == "Engelsk"
    assert cats["forbann"] == cats["kødd"] == "Annet"
    assert all(w.get("category") for w in matcher.DEFAULT_WORDLIST if w["match"] != "allow")


def test_seed_new_database_includes_category(tmp_path):
    db = Database(tmp_path / "x.db")
    db.seed_words(matcher.DEFAULT_WORDLIST)
    assert db.find_word("faen")["category"] == "Djevelen"
    assert db.find_word("pikkolo")["category"] is None
    assert "Djevelen" in db.categories()
    db.close()


# ------------------------------------------------------------ innstillinger
def test_settings_endpoints(env):
    assert env.client.get("/api/settings").json() == {"replacement_mode": "word"}
    add_program(env)
    assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is False
    r = env.client.patch("/api/settings", json={"replacement_mode": "bogus"})
    assert r.status_code == 400 and "modus" in r.json()["detail"]
    assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is False
    for mode in ("category", "random", "word"):
        rebuild(env)
        assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is False
        set_mode(env, mode)
        assert env.client.get("/api/settings").json() == {"replacement_mode": mode}
        assert env.client.get(f"/api/programs/{PID}").json()["dirty"] is True


def test_categories_endpoint_and_category_fields(env):
    assert env.client.get("/api/categories").json() == []
    r = env.client.post("/api/wordlist", json={"word": "dritt", "category": " Skitt "})
    assert r.json()["category"] == "Skitt"
    faen = word(env, "faen")
    assert faen["category"] is None
    assert env.client.patch(f"/api/wordlist/{faen['id']}", json={"category": "Djevelen"}).json()["category"] == "Djevelen"
    rec = upload(env, "R", "Annet")
    assert rec["category"] == "Annet"
    upload(env, "S", "skitt")  # samme type uten hensyn til store/små bokstaver
    assert env.client.get("/api/categories").json() == ["Annet", "Djevelen", "Skitt"]
    # tom streng = null
    r = env.client.patch(f"/api/recordings/{rec['id']}", json={"category": ""})
    assert r.status_code == 200 and r.json()["category"] is None
    assert env.client.patch("/api/recordings/9999", json={"category": "x"}).status_code == 404
    assert [x["category"] for x in env.client.get("/api/recordings").json()] == [None, "skitt"]


def test_category_changes_mark_dirty(env):
    add_program(env)
    faen = word(env, "faen")
    rec = upload(env, "R")
    dirty = lambda: env.client.get(f"/api/programs/{PID}").json()["dirty"]
    assert dirty() is False                       # i modus «word» påvirker opptaket ingenting
    env.client.patch(f"/api/wordlist/{faen['id']}", json={"category": "Djevelen"})
    assert dirty() is True
    rebuild(env)
    set_mode(env, "category")
    rebuild(env)
    assert dirty() is False
    env.client.patch(f"/api/recordings/{rec['id']}", json={"category": "Djevelen"})
    assert dirty() is True
    rebuild(env)
    env.client.patch(f"/api/recordings/{rec['id']}", json={"category": "Djevelen"})   # uendret
    assert dirty() is False
    upload(env, "Ny")
    assert dirty() is True
    rebuild(env)
    env.client.delete(f"/api/recordings/{rec['id']}")
    assert dirty() is True


# -------------------------------------------------------------- modusene
def test_word_mode_is_default_and_ignores_recording_types(env):
    upload(env, "R", "Djevelen")
    env.client.patch(f"/api/wordlist/{word(env, 'faen')['id']}", json={"category": "Djevelen"})
    add_program(env)
    assert hit_rec_ids(env) == [None] * 3
    assert [h["replacement"] for h in plan_hits(env)] == ["beep"] * 3


def test_category_mode_end_to_end_with_fallback(env):
    a = upload(env, "Fy flate", "Djevelen")
    b = upload(env, "Annen", "Skitt")
    env.client.post("/api/wordlist", json={"word": "dritt", "category": "Skitt"})
    env.client.patch(f"/api/wordlist/{word(env, 'faen')['id']}", json={"category": "Djevelen"})
    # «helvete»/«helvetes» har ingen type -> faller tilbake til eget valg (stillhet)
    env.client.patch(f"/api/wordlist/{word(env, 'helvete')['id']}", json={"replacement": "silence"})
    env.client.patch(f"/api/wordlist/{word(env, 'helvetes')['id']}", json={"replacement": "silence"})
    set_mode(env, "category")
    add_program(env)
    # Faen, helvetes, dritt, faen
    assert hit_rec_ids(env) == [a["id"], None, b["id"], a["id"]]
    assert [h["replacement"] for h in env.client.get(f"/api/programs/{PID}/hits").json()] == [
        "recording", "silence", "recording", "recording"]
    plan = plan_hits(env)
    assert [h["replacement"] for h in plan] == ["recording", "silence", "recording", "recording"]
    assert plan_rec_ids(env) == [str(a["id"]), None, str(b["id"]), str(a["id"])]


def test_category_mode_falls_back_when_type_has_no_recordings(env):
    upload(env, "R", "Skitt")
    env.client.patch(f"/api/wordlist/{word(env, 'faen')['id']}", json={"category": "Djevelen"})
    set_mode(env, "category")
    add_program(env)
    assert hit_rec_ids(env) == [None] * 3
    assert [h["replacement"] for h in plan_hits(env)] == ["beep"] * 3


def test_category_mode_multiple_recordings_in_type_are_used_stably(env):
    recs = [upload(env, f"R{i}", "Djevelen") for i in range(3)]
    env.client.patch(f"/api/wordlist/{word(env, 'faen')['id']}", json={"category": "Djevelen"})
    set_mode(env, "category")
    add_program(env)
    first = hit_rec_ids(env)
    assert all(i in {r["id"] for r in recs} for i in first[:1] + first[3:])
    rebuild(env)
    assert hit_rec_ids(env) == first
    assert plan_rec_ids(env) == [None if i is None else str(i) for i in first]


def test_random_mode_uses_any_recording_and_falls_back_without_files(env):
    r1 = upload(env, "A", "Skitt")
    r2 = upload(env, "B")
    set_mode(env, "random")
    add_program(env)
    ids = hit_rec_ids(env)
    assert all(i in (r1["id"], r2["id"]) for i in ids)
    assert plan_rec_ids(env) == [str(i) for i in ids]
    assert [h["replacement"] for h in env.client.get(f"/api/programs/{PID}/hits").json()] == ["recording"] * 3
    # filene forsvinner -> faller tilbake til ordets eget valg
    for r in (r1, r2):
        recording_path(env.data, r["id"]).unlink()
    assert hit_rec_ids(env) == [None] * 3
    rebuild(env)
    assert [h["replacement"] for h in plan_hits(env)] == ["beep"] * 3


def test_random_mode_own_choice_without_recordings(env):
    env.client.patch(f"/api/wordlist/{word(env, 'faen')['id']}", json={"replacement": "silence"})
    set_mode(env, "random")
    add_program(env)
    expected = ["silence", "beep", "silence"]   # Faen, helvetes, faen (dritt finnes ikke i listen)
    assert [h["replacement"] for h in plan_hits(env)] == expected
    assert [h["replacement"] for h in env.client.get(f"/api/programs/{PID}/hits").json()] == expected


def test_hit_api_plan_and_preview_agree(env, monkeypatch):
    for i in range(3):
        upload(env, f"R{i}")
    set_mode(env, "random")
    add_program(env)
    hits = env.client.get(f"/api/programs/{PID}/hits").json()
    plan = plan_hits(env)
    assert [h["recording_id"] for h in hits] == [int(Path(p["recording_path"]).stem) for p in plan]

    seen = {}

    def fake_render(src, hit, out, censored=True):
        seen[Path(hit["recording_path"]).stem if hit["recording_path"] else None] = hit
        Path(out).write_bytes(b"RIFF")

    monkeypatch.setattr("app.stream.render_preview", fake_render)
    for h, p in zip(hits, plan):
        r = env.client.get(f"/api/programs/{PID}/hits/{h['id']}/preview")
        assert r.status_code == 200, r.text
        assert str(h["recording_id"]) in seen
        assert seen[str(h["recording_id"])]["replacement"] == p["replacement"] == "recording"


# ------------------------------------------------ ren funksjon: stabilitet
def make_recs(tmp_path, specs):
    (tmp_path / "recordings").mkdir(exist_ok=True)
    recs = []
    for i, cat in specs:
        recording_path(tmp_path, i).write_bytes(b"x")
        recs.append({"id": i, "name": f"r{i}", "category": cat})
    return recs


def test_resolve_replacement_is_backward_compatible(tmp_path):
    idx = words_index([{"word": "faen", "replacement": "silence", "recording_id": None}])
    r = resolve_replacement({"rule": "faen", "start": 1.0}, idx, tmp_path)
    assert r == {"replacement": "silence", "recording_id": None, "recording_path": None}


def test_random_choice_spreads_and_is_deterministic(tmp_path):
    recs = make_recs(tmp_path, [(1, None), (2, None), (3, "x")])
    idx = words_index([{"word": "faen", "replacement": "beep", "recording_id": None, "category": None}])
    picks = [resolve_replacement({"word": "Faen", "rule": "faen", "start": 0.37 * i}, idx, tmp_path,
                                 "random", recs, "PROG")["recording_id"] for i in range(60)]
    assert set(picks) == {1, 2, 3}
    again = [resolve_replacement({"word": "Faen", "rule": "faen", "start": 0.37 * i}, idx, tmp_path,
                                 "random", list(reversed(recs)), "PROG")["recording_id"] for i in range(60)]
    assert picks == again          # rekkefølgen på listen spiller ingen rolle
    other = [resolve_replacement({"word": "Faen", "rule": "faen", "start": 0.37 * i}, idx, tmp_path,
                                 "random", recs, "ANNET")["recording_id"] for i in range(60)]
    assert other != picks          # program-id inngår i valget
    # start avrundes til 0,01 s
    a = resolve_replacement({"word": "faen", "rule": "faen", "start": 1.2341}, idx, tmp_path, "random", recs, "P")
    b = resolve_replacement({"word": "faen", "rule": "faen", "start": 1.2349}, idx, tmp_path, "random", recs, "P")
    assert a == b


def test_random_choice_is_identical_across_processes(tmp_path):
    make_recs(tmp_path, [(1, None), (2, None), (3, None), (4, None)])
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from app.jobs import resolve_replacement, words_index\n"
        "d=Path(sys.argv[1]); recs=[{'id':i,'category':None} for i in (1,2,3,4)]\n"
        "idx=words_index([{'word':'faen','replacement':'beep','recording_id':None}])\n"
        "print(json.dumps([resolve_replacement({'word':'faen','rule':'faen','start':i*1.7},idx,d,'random',recs,'MUHH1')['recording_id'] for i in range(40)]))\n"
    )
    root = Path(__file__).resolve().parent.parent
    outs = []
    for seed in ("1", "2", "random"):
        env = {"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}
        o = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True,
                           cwd=root, env=env, check=True)
        outs.append(json.loads(o.stdout))
    assert outs[0] == outs[1] == outs[2]
    assert len(set(outs[0])) > 1


def test_category_match_is_case_insensitive_and_needs_category(tmp_path):
    recs = make_recs(tmp_path, [(1, "djevelen"), (2, None)])
    idx = words_index([
        {"word": "faen", "replacement": "beep", "recording_id": None, "category": "Djevelen"},
        {"word": "dritt", "replacement": "silence", "recording_id": None, "category": None},
    ])
    hit = lambda w: {"word": w, "rule": w, "start": 1.0}
    assert resolve_replacement(hit("faen"), idx, tmp_path, "category", recs, "P")["recording_id"] == 1
    assert resolve_replacement(hit("dritt"), idx, tmp_path, "category", recs, "P")["replacement"] == "silence"
