// Participant flow: intro -> trials (2 videos A | B, pick the better one on 2 questions) -> done. Answers are saved per trial,
// so a reload resumes at the first unanswered trial. All URLs are relative, so the site works under any nginx prefix.
const $ = (s, r = document) => r.querySelector(s);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: no resume */ } },
};
const SLOTS = ["A", "B"];
const QNAME = {q1: "動作", q2: "真實感"};

let S = null;          // {pid, trials, answered:Set, answers: {i: {q1, q2}} (this browser's copy, for going back)}
let cur = -1;          // index into S.trials
let ans = {};          // {q1: "A" | "B" | null, q2: ...} for the current trial
let plays = 0, ended = {}, shownAt = 0, restartTimer = null;

// ---------------------------------------------------------------- videos (A left, B right)
const vids = SLOTS.map(slot => {
  const fig = document.createElement("figure");
  fig.className = "vid";
  fig.innerHTML = `<div class="vid-label">影片 ${slot}<span class="badges"></span></div>
    <div class="media-box"><video muted playsinline preload="auto"></video>
    <svg class="pokes overlay" viewBox="0 0 576 320" preserveAspectRatio="none" aria-hidden="true"></svg></div>`;
  $("#videos").appendChild(fig);
  const v = $("video", fig);
  v.addEventListener("ended", () => onEnded(slot));
  v.addEventListener("error", () => { $("#watch-hint").textContent = "影片載入失敗，請重新整理頁面。"; });
  return {slot, fig, v, badges: $(".badges", fig)};
});

function show(id) {
  document.querySelectorAll(".screen").forEach(s => (s.hidden = s.id !== id));
  window.scrollTo(0, 0);
}

function fail(msg) {
  $("#error-text").textContent = msg;
  show("error");
}

async function api(path, body) {
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const r = await fetch("api/" + path, {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
      });
      if (r.ok) return await r.json();
      if (r.status < 500) throw new Error("HTTP " + r.status);
    } catch (e) {
      if (attempt === 2) throw e;
    }
    await new Promise(res => setTimeout(res, 800 * (attempt + 1)));
  }
}

function progress() {
  const n = S.trials.length, done = S.answered.size;
  $("#progress-fill").style.width = (100 * done / n) + "%";
  $("#progress-text").textContent = cur >= 0 && cur < n ? `第 ${cur + 1} / ${n} 題` : "";
}

function nextUnanswered(from) {
  for (let i = from; i < S.trials.length; i++) if (!S.answered.has(i)) return i;
  return -1;
}

function preload(i) {
  if (i < 0 || i >= S.trials.length) return;
  const t = S.trials[i];
  new Image().src = t.image;
  for (const u of t.videos) {
    const l = document.createElement("link");
    l.rel = "prefetch"; l.href = u; l.as = "video";
    document.head.appendChild(l);
  }
}

// ---------------------------------------------------------------- choice
// each question: one of the two videos; clicking the other one switches the choice
function buildChoices() {
  document.querySelectorAll(".q").forEach(q => {
    const box = $(".choices", q);
    box.replaceChildren(...SLOTS.map(slot => {
      const b = document.createElement("button");
      b.className = "choice"; b.dataset.v = slot; b.disabled = true;
      b.textContent = `影片 ${slot} 比較好`;
      b.addEventListener("click", () => { ans[q.dataset.q] = slot; renderChoices(); });
      return b;
    }));
  });
}

function renderChoices() {
  document.querySelectorAll(".q").forEach(q => {
    q.querySelectorAll(".choice").forEach(b => b.classList.toggle("on", ans[q.dataset.q] === b.dataset.v));
  });
  for (const x of vids) {
    x.badges.textContent = ["q1", "q2"].filter(qk => ans[qk] === x.slot).map(qk => `✓ ${QNAME[qk]}`).join("・");
  }
  const noLocal = S.answered.has(cur) && !S.answers[cur];  // answered before this browser kept copies
  $("#next").disabled = !((ans.q1 && ans.q2) || (noLocal && !ans.q1 && !ans.q2));
  $("#prev").disabled = cur <= 0;
  $("#save-status").textContent = noLocal
    ? "這題已經作答過（這台裝置沒有記錄當時的選擇），可以重新選或直接看下一題。" : "";
}

function setChoicesEnabled(on) {
  document.querySelectorAll(".choice").forEach(b => (b.disabled = !on));
}

function updateWatchHint() {
  $("#watch-hint").textContent = "";
  setChoicesEnabled(true);  // no need to watch the videos to the end before answering
  renderChoices();
}

// ---------------------------------------------------------------- playback
function loadTrial(i) {
  cur = i;
  const t = S.trials[i];
  const prevAns = S.answers[i];
  ans = prevAns ? {q1: prevAns.q1, q2: prevAns.q2} : {q1: null, q2: null};
  plays = 0;
  clearTimeout(restartTimer);
  $("#save-status").textContent = "";
  $("#input-img").src = t.image;
  drawPokes($("#input-pokes"), t.pokes);
  showCredit(t.credit);
  document.querySelectorAll(".pokes.overlay").forEach(s => drawPokes(s, t.pokes));
  vids.forEach((x, k) => { x.v.src = t.videos[k]; });
  startAll();
  updateWatchHint();
  progress();
  show("trial");
  shownAt = performance.now();
  preload(i + 1);
}

// Wikimedia photos: title, author and license must be shown with the image and the videos made from it
function showCredit(c) {
  const el = $("#credit");
  el.textContent = "";
  el.hidden = !c;
  if (!c) return;
  const a = (href, text) => {
    const x = document.createElement("a");
    x.href = href; x.textContent = text; x.target = "_blank"; x.rel = "noopener";
    return x;
  };
  el.append("Photo: ", a(c.source, c.title), ` by ${c.author}, `, a(c.license_url, c.license),
            ", via Wikimedia Commons (videos generated from it).");
}

function startAll() {
  ended = {};
  for (const x of vids) { x.v.pause(); x.v.currentTime = 0; }
  // start together once both can play, so the two videos stay in sync
  let ready = 0;
  const go = () => { if (++ready === vids.length) vids.forEach(x => x.v.play().catch(() => {})); };
  for (const x of vids) {
    if (x.v.readyState >= 3) go();
    else x.v.addEventListener("canplay", go, {once: true});
  }
}

function onEnded(slot) {
  ended[slot] = true;
  if (SLOTS.every(s => ended[s])) {
    plays++;
    updateWatchHint();
    restartTimer = setTimeout(startAll, 700);  // short pause on the last frame, then loop both
  }
}

$("#replay").addEventListener("click", () => { clearTimeout(restartTimer); startAll(); });

// shared timeline: follows the longest of the videos (the loop restarts only after all of them ended)
function tick() {
  let lead = null;
  for (const x of vids) if (x.v.duration > 0 && (!lead || x.v.duration > lead.v.duration)) lead = x;
  if (cur >= 0 && lead) {
    const d = lead.v.duration, t = Math.min(lead.v.currentTime, d);
    $("#tl-fill").style.width = (100 * t / d) + "%";
    $("#tl-time").textContent = `${t.toFixed(1)} / ${d.toFixed(1)} 秒`;
  } else {
    $("#tl-fill").style.width = "0%";
    $("#tl-time").textContent = "";
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

const ov = $("#overlay-toggle");
ov.checked = store.get("overlay") !== "0";  // arrows on the videos by default; a participant may turn them off
const applyOverlay = () => document.body.classList.toggle("show-overlay", ov.checked);
ov.addEventListener("change", () => { store.set("overlay", ov.checked ? "1" : "0"); applyOverlay(); });
applyOverlay();

buildChoices();

// intro example: same rings as the trials, on the input and on both example videos
fetch("example/poke.json").then(r => r.json())
  .then(e => document.querySelectorAll(".ex-pokes").forEach(svg => drawPokes(svg, e.pokes)))
  .catch(() => {});

// answers of this session, kept in this browser so a participant can go back and see / change them
// (the server keeps the latest answer per trial; sessions started before this existed have no local copy)
const ansKey = () => "answers:" + S.pid;
function saveLocal() { store.set(ansKey(), JSON.stringify(S.answers)); }

$("#next").addEventListener("click", async () => {
  const btn = $("#next");
  const old = S.answers[cur];
  const unchanged = S.answered.has(cur) && (old ? old.q1 === ans.q1 && old.q2 === ans.q2 : !ans.q1 && !ans.q2);
  if (!unchanged) {  // unchanged (or an old answer just looked at): nothing to send
    btn.disabled = true;
    $("#save-status").textContent = "儲存中…";
    try {
      await api("answer", {pid: S.pid, i: cur, q1: ans.q1, q2: ans.q2,
                           rt_ms: Math.round(performance.now() - shownAt)});
    } catch (e) {
      $("#save-status").textContent = "儲存失敗，請再按一次。";
      btn.disabled = false;
      return;
    }
    S.answered.add(cur);
    S.answers[cur] = {q1: ans.q1, q2: ans.q2};
    saveLocal();
  }
  // answered trials come in order, so go on to the next one (it may be one already answered after going back)
  const n = cur + 1 < S.trials.length ? cur + 1 : nextUnanswered(0);
  if (n >= 0) loadTrial(n); else finish();
});

$("#prev").addEventListener("click", () => { if (cur > 0) loadTrial(cur - 1); });
$("#review").addEventListener("click", () => loadTrial(S.trials.length - 1));

function finish() {
  for (const x of vids) { x.v.pause(); x.v.removeAttribute("src"); }
  cur = -1;
  progress();
  show("done");
}

$("#send-feedback").addEventListener("click", async () => {
  const f = document.querySelector('input[name="familiar"]:checked');
  try {
    await api("finish", {pid: S.pid, familiar: f ? f.value : "", comment: $("#comment").value});
  } catch { /* optional anyway */ }
  $("#feedback").hidden = true;
  $("#feedback-thanks").hidden = false;
});

// a finished participant may fill out another session: forget this one and start fresh
$("#again").addEventListener("click", () => {
  store.set("pid", "");
  location.reload();
});

$("#start").addEventListener("click", () => {
  const i = nextUnanswered(0);
  if (i >= 0) loadTrial(i); else finish();
});

(async function init() {
  try {
    const r = await api("session", {pid: store.get("pid")});
    store.set("pid", r.pid);
    S = {pid: r.pid, trials: r.trials, answered: new Set(r.answered), answers: {}};
    try { S.answers = JSON.parse(store.get(ansKey()) || "{}"); } catch { S.answers = {}; }
  } catch (e) {
    return fail("無法連到伺服器（" + e.message + "），請稍後再試。");
  }
  progress();
  if (S.answered.size === S.trials.length) {
    show("done");
  } else {
    if (S.answered.size > 0) $("#start").textContent = `繼續（已完成 ${S.answered.size} / ${S.trials.length} 題）`;
    show("intro");
    preload(nextUnanswered(0));
  }
})();
