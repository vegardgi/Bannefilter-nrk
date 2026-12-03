// Bannefilter for NRK TV – frontend (ren vanilla JS, ingen byggesteg)

const $ = (id) => document.getElementById(id);

const STEPS = [
  ["fetching", "Henter info"],
  ["downloading", "Henter lyd"],
  ["transcribing", "Transkriberer"],
  ["matching", "Søker etter banneord"],
  ["building", "Klargjør avspilling"],
  ["ready", "Ferdig"],
];
const STATUS_LABEL = {
  queued: "I kø", fetching: "Henter info", downloading: "Henter lyd", transcribing: "Transkriberer",
  matching: "Søker etter banneord", building: "Klargjør avspilling", ready: "Ferdig", error: "Feil",
};
const MATCH_LABEL = { stem: "Stamme", exact: "Eksakt", allow: "Unntak" };
const REPL_LABEL = { beep: "Pip", silence: "Stillhet", recording: "Eget opptak" };

const state = {
  program: null,      // aktivt program
  hits: [],
  words: [],
  recordings: [],
  mode: "word",       // global erstatningsmodus: word | category | random
  pollTimer: null,
};

// ---------- hjelpere ----------
function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.json);
  }
  if (opts.body) init.body = opts.body;
  let res;
  try {
    res = await fetch(path, init);
  } catch {
    throw new Error("Får ikke kontakt med serveren. Kjører Bannefilter?");
  }
  if (!res.ok) {
    let msg = `Noe gikk galt (${res.status}).`;
    try {
      const j = await res.json();
      if (j && j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* ikke JSON */ }
    throw new Error(msg);
  }
  if (res.status === 204) return null;
  const ct = res.headers.get("content-type") || "";
  return ct.includes("json") ? res.json() : null;
}

let toastTimer;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 4000);
}

function fmtTime(s) {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? h + ":" : "") + mm + ":" + String(sec).padStart(2, "0");
}

function showError(msg) {
  const e = $("error");
  e.textContent = msg || "";
  e.hidden = !msg;
}

function tryStore(k, v) { try { localStorage.setItem(k, v); } catch { /* ignorer */ } }
function tryLoad(k) { try { return localStorage.getItem(k); } catch { return null; } }

// ---------- programmer: start, polling, visning ----------
const isBusy = (p) => p && !["ready", "error"].includes(p.status);

async function startProgram(url) {
  showError("");
  $("btn-go").disabled = true;
  try {
    const p = await api("/api/programs", { method: "POST", json: { url } });
    await openProgram(p);
  } catch (e) {
    showError(e.message);
  } finally {
    $("btn-go").disabled = false;
  }
}

async function openProgram(p) {
  stopPolling();
  stopPreview();
  state.program = p;
  state.hits = [];
  showError("");
  renderProgress();
  renderProgram();
  tryStore("lastProgram", p.id);
  if (isBusy(p)) startPolling();
  else await onProgramSettled(p, true);
  renderHistory();
}

function startPolling() {
  stopPolling();
  const id = state.program.id;
  state.pollTimer = setInterval(async () => {
    try {
      const p = await api(`/api/programs/${encodeURIComponent(id)}`);
      if (!state.program || state.program.id !== id) return;
      const prevHits = state.program.hits_total, hadVideo = !!state.program.video_url;
      state.program = p;
      renderProgress();
      renderDirty();
      if (isBusy(p) && p.video_url) {
        // Fortløpende behandling: vis spilleren og nye treff etter hvert.
        if (p.hits_total !== prevHits || !hadVideo) {
          try { state.hits = await api(`/api/programs/${encodeURIComponent(id)}/hits`); } catch (e) { /* prøver igjen */ }
        }
        renderProgram();
      }
      if (!isBusy(p)) {
        stopPolling();
        await onProgramSettled(p, false);
        loadHistory();
      }
    } catch (e) {
      stopPolling();
      showError(e.message);
    }
  }, 1000);
}

function stopPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

async function onProgramSettled(p, fresh) {
  renderProgress();
  if (p.status === "error") {
    showError(p.error || "Behandlingen feilet.");
    renderProgram();
    return;
  }
  showError("");
  try {
    state.hits = await api(`/api/programs/${encodeURIComponent(p.id)}/hits`);
  } catch (e) {
    showError(e.message);
  }
  renderProgram();
}

function renderProgress() {
  const p = state.program;
  const box = $("progress");
  if (!p || (p.status === "ready" && !box.dataset.active)) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  if (p.status === "ready" || p.status === "error") delete box.dataset.active;
  else box.dataset.active = "1";

  const idx = STEPS.findIndex(([k]) => k === p.status);
  const steps = $("steps");
  steps.replaceChildren(
    ...STEPS.map(([k, label], i) =>
      el("span", { class: p.status === "error" ? "" : i < idx ? "done" : i === idx ? "now" : "", text: (i < idx ? "✓ " : "") + label })
    )
  );
  const pct = p.status === "ready" ? 100 : Math.round((p.progress || 0) * 100);
  const bar = box.querySelector(".bar");
  bar.setAttribute("aria-valuenow", String(pct));
  $("bar-fill").style.width = pct + "%";
  let text = p.status === "error" ? "Stoppet." : `${STATUS_LABEL[p.status] || p.status} – ${pct} %`;
  if (isBusy(p) && p.video_url && p.playable_until) {
    text += ` · Klar til avspilling fram til ${fmtTime(p.playable_until)}`;
    if (p.speed) text += ` · fart ${p.speed.toFixed(1).replace(".", ",")}× avspilling${p.backend ? " (" + p.backend + ")" : ""}`;
    if (p.wait_s > 0) text += ` – vent ca. ${Math.ceil(p.wait_s / 60)} min før du starter, så slipper du stopp`;
    else if (p.wait_s === 0) text += " – du kan starte nå";
    else text += " – du kan starte nå (resten behandles mens du ser)";
  }
  $("progress-text").textContent = text;
  if (p.status === "ready") setTimeout(() => { if (state.program?.status === "ready") box.hidden = true; }, 1500);
}

function renderProgram() {
  const p = state.program;
  const sec = $("sec-program");
  if (!p || p.status === "error" || isBusy(p) && !p.video_url) {
    sec.hidden = true;
    $("acc-hits").hidden = true;
    return;
  }
  sec.hidden = false;
  $("acc-hits").hidden = false;
  $("h-program").textContent = p.title || p.id;
  $("prog-meta").textContent = p.duration_s ? `${fmtTime(p.duration_s)} · ${p.hits_enabled ?? 0} av ${p.hits_total ?? 0} treff aktive` : "";
  renderDirty();

  const v = $("video");
  if (p.video_url) {
    const want = p.video_url; // backend legger selv på ?v=<mtime>, som endres ved ombygging
    if (v.dataset.base !== want) {
      const t = v.dataset.pid === p.id ? v.currentTime : 0;
      const wasPlaying = !v.paused;
      v.dataset.base = want;
      v.dataset.pid = p.id;
      setVideoSrc(v, want);
      if (t > 0) v.addEventListener("loadedmetadata", () => { v.currentTime = t; if (wasPlaying) v.play().catch(() => {}); }, { once: true });
    }
  }
  renderHits();
}

// Strømmen er HLS. Safari (og AirPlay) spiller den direkte; andre nettlesere får hls.js.
const HLS_JS = "https://cdn.jsdelivr.net/npm/hls.js@1.5.15/dist/hls.min.js";
let hlsLoader = null, hls = null;
function loadHlsJs() {
  if (!hlsLoader) {
    hlsLoader = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = HLS_JS;
      s.onload = () => resolve(window.Hls);
      s.onerror = () => reject(new Error("Klarte ikke å laste avspilleren (hls.js)."));
      document.head.append(s);
    });
  }
  return hlsLoader;
}
// Safari (Mac/iPhone) spiller HLS selv – og må gjøre det for at AirPlay skal virke.
// Andre nettlesere (Chrome m.fl.) får hls.js, også om de påstår at de kan HLS: Chromes
// egen HLS-støtte takler ikke en spilleliste som vokser mens programmet behandles.
const IS_SAFARI = /^((?!chrome|chromium|crios|edg|android|firefox).)*safari/i.test(navigator.userAgent);
function setVideoSrc(v, url) {
  if (hls) { hls.destroy(); hls = null; }
  if (IS_SAFARI && v.canPlayType("application/vnd.apple.mpegurl")) { v.src = url; return; }
  loadHlsJs().then((Hls) => {
    if (!Hls || !Hls.isSupported()) { toast("Nettleseren kan ikke spille av strømmen. Bruk Safari."); return; }
    hls = new Hls({ startPosition: 0, maxBufferLength: 60 });
    hls.on(Hls.Events.ERROR, (_e, d) => {
      console.warn("hls.js", d);
      if (d.fatal) {
        toast(`Avspillingsfeil: ${d.details || d.type}`);
        if (d.type === Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
        else if (d.type === Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
      }
    });
    hls.loadSource(url);
    hls.attachMedia(v);
  }).catch((e) => toast(e.message));
}

function renderDirty() {
  const p = state.program;
  $("dirty-banner").hidden = !(p && p.dirty && p.status === "ready");
  $("btn-rebuild").disabled = false;
}

async function rebuild() {
  const p = state.program;
  if (!p) return;
  $("btn-rebuild").disabled = true;
  try {
    const np = await api(`/api/programs/${encodeURIComponent(p.id)}/rebuild`, { method: "POST" });
    state.program = np;
    renderProgress();
    renderDirty();
    if (isBusy(np)) startPolling();
    else await onProgramSettled(np, false);
  } catch (e) {
    toast(e.message);
    $("btn-rebuild").disabled = false;
  }
}

// ---------- treff ----------
let previewAudio = null;
let previewBtn = null;

function stopPreview() {
  if (previewAudio) { previewAudio.pause(); previewAudio = null; }
  if (previewBtn) { previewBtn.classList.remove("playing"); previewBtn = null; }
}

function playPreview(hit, censored, btn) {
  const same = previewBtn === btn;
  stopPreview();
  if (same) return;
  $("video").pause();
  const a = new Audio(`/api/programs/${encodeURIComponent(hit.program_id)}/hits/${hit.id}/preview?censored=${censored ? 1 : 0}&t=${Date.now()}`);
  previewAudio = a;
  previewBtn = btn;
  btn.classList.add("playing");
  a.addEventListener("ended", () => { if (previewAudio === a) stopPreview(); });
  a.addEventListener("error", () => { if (previewAudio === a) { stopPreview(); toast("Kunne ikke spille av forhåndslyttingen."); } });
  a.play().catch(() => { if (previewAudio === a) { stopPreview(); toast("Kunne ikke spille av forhåndslyttingen."); } });
}

function highlight(context, word) {
  const out = document.createDocumentFragment();
  if (!context) return out;
  let i = -1;
  if (word) {
    // utdraget er sentrert rundt treffet: velg forekomsten nærmest midten
    const lc = context.toLowerCase(), w = word.toLowerCase(), mid = context.length / 2;
    for (let k = lc.indexOf(w); k >= 0; k = lc.indexOf(w, k + 1))
      if (i < 0 || Math.abs(k + w.length / 2 - mid) < Math.abs(i + w.length / 2 - mid)) i = k;
  }
  if (i < 0) { out.append(context); return out; }
  out.append(context.slice(0, i), el("mark", { text: context.slice(i, i + word.length) }), context.slice(i + word.length));
  return out;
}

function toggle(checked, label, onchange) {
  const input = el("input", { type: "checkbox", "aria-label": label });
  input.checked = checked;
  input.addEventListener("change", () => onchange(input));
  return el("label", { class: "switch" }, input, el("span", { class: "track" }));
}

function renderHits() {
  stopPreview();
  const list = $("hits");
  const hits = state.hits;
  $("hit-count").textContent = hits.length ? `${hits.filter((h) => h.enabled).length} / ${hits.length}` : "";
  $("hits-empty").hidden = hits.length > 0;
  list.replaceChildren(
    ...hits.map((h) => {
      const li = el("li", { class: "hit" + (h.enabled ? "" : " off"), "data-id": h.id });
      const tc = el("button", {
        class: "tc", type: "button", title: "Hopp til dette punktet i videoen", text: fmtTime(h.start),
        onclick: () => {
          const v = $("video");
          v.currentTime = Math.max(0, h.start - 2);
          v.play().catch(() => {});
          v.scrollIntoView({ block: "nearest", behavior: "smooth" });
        },
      });
      const sw = toggle(h.enabled, `Sensurer «${h.word}» ved ${fmtTime(h.start)}`, async (input) => {
        input.disabled = true;
        try {
          const upd = await api(`/api/hits/${h.id}`, { method: "PATCH", json: { enabled: input.checked } });
          Object.assign(h, upd);
          li.classList.toggle("off", !h.enabled);
          $("hit-count").textContent = `${state.hits.filter((x) => x.enabled).length} / ${state.hits.length}`;
          await refreshProgram();
        } catch (e) {
          input.checked = !input.checked;
          toast(e.message);
        } finally {
          input.disabled = false;
        }
      });
      const actions = el("div", { class: "hit-actions" });
      const b1 = el("button", { class: "btn small", type: "button", text: "▶ Original" });
      const b2 = el("button", { class: "btn small", type: "button", text: "▶ Sensurert" });
      b1.addEventListener("click", () => playPreview(h, false, b1));
      b2.addEventListener("click", () => playPreview(h, true, b2));
      actions.append(b1, b2);
      if (h.replacement === "recording") {
        const r = state.recordings.find((x) => x.id === h.recording_id);
        actions.append(el("span", { class: "repl-note", text: `Erstattes med opptaket «${r ? r.name : "ukjent"}»` }));
      }
      li.append(tc, el("span", { class: "hit-word", text: h.word }), sw, el("p", { class: "ctx" }, highlight(h.context, h.word)), actions);
      return li;
    })
  );
}

async function reloadHits() {
  const p = state.program;
  if (!p || isBusy(p) || p.status === "error") return;
  try {
    const hits = await api(`/api/programs/${encodeURIComponent(p.id)}/hits`);
    if (state.program && state.program.id === p.id) { state.hits = hits; renderHits(); }
  } catch { /* ikke kritisk */ }
}

async function refreshProgram() {
  const p = state.program;
  if (!p) return;
  try {
    const np = await api(`/api/programs/${encodeURIComponent(p.id)}`);
    if (state.program && state.program.id === np.id) {
      state.program = np;
      $("prog-meta").textContent = np.duration_s ? `${fmtTime(np.duration_s)} · ${np.hits_enabled ?? 0} av ${np.hits_total ?? 0} treff aktive` : "";
      renderDirty();
    }
  } catch { /* ikke kritisk */ }
}

// ---------- ordliste ----------
async function loadWords() {
  try {
    state.words = await api("/api/wordlist");
    renderWords();
  } catch (e) { toast(e.message); }
}

function fillSelect(sel, map, value) {
  sel.replaceChildren(...Object.entries(map).map(([k, l]) => el("option", { value: k, text: l })));
  if (value) sel.value = value;
}

function recOptions(sel, value) {
  sel.replaceChildren(
    ...(state.recordings.length ? [] : [el("option", { value: "", text: "(ingen opptak)" })]),
    ...state.recordings.map((r) => el("option", { value: r.id, text: r.name }))
  );
  if (value != null) sel.value = String(value);
}

async function wordChanged() {
  await loadWords();
  loadCategories();
  refreshProgram();
  reloadHits();
}

async function loadCategories() {
  try {
    const cats = await api("/api/categories");
    $("categories").replaceChildren(...cats.map((c) => el("option", { value: c })));
  } catch { /* ikke kritisk */ }
}

// ---------- erstatningsmodus ----------
async function loadSettings() {
  try {
    state.mode = (await api("/api/settings")).replacement_mode;
  } catch (e) { toast(e.message); }
  for (const r of document.querySelectorAll("#mode-group input[name=mode]")) r.checked = r.value === state.mode;
}

function setupMode() {
  for (const r of document.querySelectorAll("#mode-group input[name=mode]")) {
    r.addEventListener("change", async () => {
      if (!r.checked) return;
      try {
        const s = await api("/api/settings", { method: "PATCH", json: { replacement_mode: r.value } });
        state.mode = s.replacement_mode;
        await refreshProgram();
        reloadHits();
      } catch (e) {
        toast(e.message);
        loadSettings();
      }
    });
  }
}

function renderWords() {
  const list = $("words");
  const active = state.words.filter((w) => w.enabled && w.match !== "allow").length;
  $("word-count").textContent = `${active} ord`;
  list.replaceChildren(
    ...state.words.map((w) => {
      const li = el("li", { class: "word" + (w.enabled ? "" : " off") });
      const patch = async (body) => {
        try {
          await api(`/api/wordlist/${w.id}`, { method: "PATCH", json: body });
          await wordChanged();
        } catch (e) { toast(e.message); loadWords(); }
      };
      const match = el("select", { "aria-label": `Matchtype for ${w.word}` });
      fillSelect(match, MATCH_LABEL, w.match);
      match.addEventListener("change", () => patch({ match: match.value }));
      const repl = el("select", { "aria-label": `Erstatning for ${w.word}` });
      fillSelect(repl, REPL_LABEL, w.replacement);
      repl.addEventListener("change", () => {
        if (repl.value === "recording") {
          const rid = state.recordings[0]?.id;
          if (rid == null) { toast("Ta opp et eget opptak først."); repl.value = w.replacement; return; }
          patch({ replacement: "recording", recording_id: rid });
        } else patch({ replacement: repl.value, recording_id: null });
      });
      li.append(el("span", { class: "w", text: w.word }), match);
      if (w.match !== "allow") {
        const cat = el("input", {
          type: "text", class: "cat", list: "categories", placeholder: "Type", value: w.category || "",
          autocomplete: "off", "aria-label": `Type for ${w.word}`,
        });
        cat.addEventListener("change", () => {
          if (cat.value.trim() !== (w.category || "")) patch({ category: cat.value.trim() });
        });
        li.append(cat, repl);
        if (w.replacement === "recording") {
          const rec = el("select", { "aria-label": `Opptak for ${w.word}` });
          recOptions(rec, w.recording_id);
          rec.addEventListener("change", () => patch({ recording_id: Number(rec.value) || rec.value }));
          li.append(rec);
        }
      }
      li.append(
        toggle(w.enabled, `Aktiver «${w.word}»`, (i) => patch({ enabled: i.checked })),
        el("button", {
          class: "btn small danger", type: "button", text: "Slett", "aria-label": `Slett ${w.word}`,
          onclick: async () => {
            if (!confirm(`Slette «${w.word}» fra ordlisten?`)) return;
            try { await api(`/api/wordlist/${w.id}`, { method: "DELETE" }); await wordChanged(); } catch (e) { toast(e.message); }
          },
        })
      );
      return li;
    })
  );
}

function setupWordForm() {
  const match = $("word-match"), repl = $("word-repl"), rec = $("word-rec"), cat = $("word-cat");
  fillSelect(match, MATCH_LABEL, "stem");
  fillSelect(repl, REPL_LABEL, "beep");
  const sync = () => {
    repl.hidden = match.value === "allow";
    cat.hidden = repl.hidden;
    rec.hidden = repl.hidden || repl.value !== "recording";
    if (!rec.hidden) recOptions(rec);
  };
  match.addEventListener("change", sync);
  repl.addEventListener("change", sync);
  sync();
  $("form-word").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const word = $("word-new").value.trim();
    if (!word) return;
    const replacement = match.value === "allow" ? "beep" : repl.value;
    let recording_id = null;
    if (replacement === "recording") {
      recording_id = rec.value || null;
      if (recording_id == null) return toast("Ta opp et eget opptak først.");
    }
    try {
      await api("/api/wordlist", { method: "POST", json: { word, match: match.value, replacement, recording_id, category: cat.value.trim() || null } });
      $("word-new").value = "";
      await wordChanged();
    } catch (e) { toast(e.message); }
  });
  state.syncWordForm = sync;
}

// ---------- opptak ----------
const rec = { stream: null, mr: null, chunks: [], blob: null, mime: "", t0: 0, tick: null };

function pickMime() {
  if (!window.MediaRecorder) return null;
  const cands = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"];
  for (const c of cands) if (MediaRecorder.isTypeSupported(c)) return c;
  return "";
}

function micProblem() {
  if (!window.isSecureContext) return "Mikrofon krever sikker tilkobling. Åpne siden via http://localhost:8000 på den samme maskinen, eller via https. Fra en annen enhet på nettverket (http://192.168…) blokkerer nettleseren mikrofonen.";
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return "Nettleseren din støtter ikke mikrofonopptak.";
  if (!window.MediaRecorder) return "Nettleseren din støtter ikke MediaRecorder, så opptak i nettleseren er ikke mulig.";
  return "";
}

function setupRecording() {
  const problem = micProblem();
  if (problem) {
    $("rec-unsupported").textContent = problem;
    $("rec-unsupported").hidden = false;
    $("rec-start").disabled = true;
  }
  $("rec-start").addEventListener("click", startRecording);
  $("rec-stop").addEventListener("click", () => rec.mr && rec.mr.state !== "inactive" && rec.mr.stop());
  $("rec-discard").addEventListener("click", discardRecording);
  $("rec-save").addEventListener("submit", uploadRecording);
}

async function startRecording() {
  discardRecording();
  try {
    rec.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
    const none = e && e.name === "NotFoundError";
    $("rec-unsupported").textContent = denied
      ? "Mikrofontilgang ble avslått. Gi nettleseren tilgang til mikrofonen i innstillingene for nettstedet, og prøv igjen."
      : none ? "Fant ingen mikrofon." : "Kunne ikke starte mikrofonen: " + (e && e.message || e);
    $("rec-unsupported").hidden = false;
    return;
  }
  $("rec-unsupported").hidden = true;
  const mime = pickMime();
  rec.mr = mime ? new MediaRecorder(rec.stream, { mimeType: mime }) : new MediaRecorder(rec.stream);
  rec.mime = rec.mr.mimeType || mime || "audio/webm";
  rec.chunks = [];
  rec.mr.ondataavailable = (e) => e.data && e.data.size && rec.chunks.push(e.data);
  rec.mr.onstop = () => {
    clearInterval(rec.tick);
    rec.stream.getTracks().forEach((t) => t.stop());
    $("rec-stop").hidden = true;
    $("rec-timer").hidden = true;
    $("rec-start").hidden = false;
    rec.blob = new Blob(rec.chunks, { type: rec.mime });
    if (!rec.blob.size) return toast("Opptaket ble tomt. Prøv igjen.");
    $("rec-preview").src = URL.createObjectURL(rec.blob);
    $("rec-save").hidden = false;
    $("rec-name").focus();
  };
  rec.mr.start();
  rec.t0 = Date.now();
  $("rec-start").hidden = true;
  $("rec-stop").hidden = false;
  $("rec-timer").hidden = false;
  rec.tick = setInterval(() => ($("rec-timer").textContent = fmtTime((Date.now() - rec.t0) / 1000)), 250);
  $("rec-timer").textContent = "0:00";
}

function discardRecording() {
  if (rec.mr && rec.mr.state !== "inactive") { rec.mr.onstop = null; rec.mr.stop(); rec.stream?.getTracks().forEach((t) => t.stop()); }
  clearInterval(rec.tick);
  rec.blob = null;
  const a = $("rec-preview");
  if (a.src) { URL.revokeObjectURL(a.src); a.removeAttribute("src"); }
  $("rec-save").hidden = true;
  $("rec-stop").hidden = true;
  $("rec-timer").hidden = true;
  $("rec-start").hidden = false;
  $("rec-name").value = "";
}

async function uploadRecording(ev) {
  ev.preventDefault();
  if (!rec.blob) return;
  const ext = rec.mime.includes("mp4") ? "m4a" : rec.mime.includes("ogg") ? "ogg" : "webm";
  const fd = new FormData();
  fd.append("name", $("rec-name").value.trim());
  fd.append("category", $("rec-cat").value.trim());
  fd.append("file", rec.blob, `opptak.${ext}`);
  const btn = ev.submitter;
  if (btn) btn.disabled = true;
  try {
    await api("/api/recordings", { method: "POST", body: fd });
    discardRecording();
    toast("Opptaket er lagret.");
    await loadRecordings();
    loadCategories();
    await wordChanged();
  } catch (e) { toast(e.message); }
  finally { if (btn) btn.disabled = false; }
}

function recCategoryInput(r) {
  const cat = el("input", {
    type: "text", class: "cat", list: "categories", placeholder: "Type", value: r.category || "",
    autocomplete: "off", "aria-label": `Type for opptaket ${r.name}`,
    title: "Brukes når erstatning er satt til «Per type»",
  });
  cat.addEventListener("change", async () => {
    const v = cat.value.trim();
    if (v === (r.category || "")) return;
    try {
      const upd = await api(`/api/recordings/${r.id}`, { method: "PATCH", json: { category: v } });
      r.category = upd.category;
      await loadCategories();
      await refreshProgram();
      reloadHits();
    } catch (e) { toast(e.message); cat.value = r.category || ""; }
  });
  return cat;
}

async function loadRecordings() {
  try {
    state.recordings = await api("/api/recordings");
  } catch (e) { toast(e.message); return; }
  $("recs").replaceChildren(
    ...state.recordings.map((r) =>
      el("li", { class: "rec" },
        el("span", { class: "n", text: r.name }),
        el("span", { class: "muted small", text: r.duration_s ? (r.duration_s < 10 ? r.duration_s.toFixed(1).replace(".", ",") + " s" : fmtTime(r.duration_s)) : "" }),
        recCategoryInput(r),
        el("audio", { controls: true, preload: "none", src: r.url }),
        el("button", {
          class: "btn small danger", type: "button", text: "Slett", "aria-label": `Slett opptaket ${r.name}`,
          onclick: async () => {
            if (!confirm(`Slette opptaket «${r.name}»?`)) return;
            try { await api(`/api/recordings/${r.id}`, { method: "DELETE" }); await loadRecordings(); await wordChanged(); }
            catch (e) { toast(e.message); }
          },
        })
      )
    )
  );
  renderWords();
  state.syncWordForm && state.syncWordForm();
}

// ---------- historikk ----------
async function loadHistory() {
  try {
    state.programs = await api("/api/programs");
  } catch (e) { toast(e.message); return; }
  renderHistory();
}

function renderHistory() {
  const progs = state.programs || [];
  $("hist-empty").hidden = progs.length > 0;
  $("history").replaceChildren(
    ...progs.map((p) =>
      el("li", { class: "hist" },
        el("div", { class: "t" }, el("b", { text: p.title || p.id }),
          el("span", { class: "muted small", text: p.duration_s ? fmtTime(p.duration_s) + " · " : "" }),
          el("span", { class: "pill " + p.status, text: STATUS_LABEL[p.status] || p.status }),
          p.status === "ready" ? el("span", { class: "muted small", text: ` · ${p.hits_enabled}/${p.hits_total} treff` }) : null),
        el("button", { class: "btn small", type: "button", text: "Åpne", onclick: () => { openProgram(p); window.scrollTo({ top: 0, behavior: "smooth" }); } }),
        el("button", {
          class: "btn small danger", type: "button", text: "Slett", "aria-label": `Slett ${p.title || p.id}`,
          onclick: async () => {
            if (!confirm(`Slette «${p.title || p.id}» og alle filene?`)) return;
            try {
              await api(`/api/programs/${encodeURIComponent(p.id)}`, { method: "DELETE" });
              if (state.program && state.program.id === p.id) {
                stopPolling(); state.program = null; state.hits = [];
                const v = $("video"); v.pause(); if (hls) { hls.destroy(); hls = null; } v.removeAttribute("src"); delete v.dataset.base; v.load();
                renderProgram(); renderProgress();
              }
              await loadHistory();
            } catch (e) { toast(e.message); }
          },
        })
      )
    )
  );
}

// ---------- oppstart ----------
function init() {
  $("form-new").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const url = $("url").value.trim();
    if (url) startProgram(url);
  });
  $("btn-rebuild").addEventListener("click", rebuild);
  setupWordForm();
  setupMode();
  setupRecording();
  $("video").addEventListener("play", stopPreview);
// Når avspillingen tar igjen behandlingen: si fra at den fortsetter av seg selv.
$("video").addEventListener("waiting", () => {
  const p = state.program, v = $("video");
  if (p && isBusy(p) && p.playable_until && v.currentTime >= p.playable_until - 8) {
    $("catchup").hidden = false;
  }
});
$("video").addEventListener("playing", () => { $("catchup").hidden = true; });
$("video").addEventListener("error", () => {
  const e = $("video").error;
  if (e) toast(`Videoen kan ikke spilles (feil ${e.code}${e.message ? ": " + e.message : ""})`);
});
if (["localhost", "127.0.0.1", "::1"].includes(location.hostname)) $("airplay-hint").hidden = false;

  Promise.all([loadRecordings(), loadWords(), loadHistory(), loadSettings(), loadCategories()]).then(async () => {
    // Gjenåpne sist åpnede program, eller et som fortsatt behandles
    const last = tryLoad("lastProgram");
    const progs = state.programs || [];
    const pick = progs.find((p) => isBusy(p)) || progs.find((p) => p.id === last);
    if (pick) await openProgram(pick);
  });
}

init();
