(() => {
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = v => Math.round(v * 100) + "%";
const store = { get(k) { try { return localStorage.getItem(k) } catch (e) { return null } }, set(k, v) { try { localStorage.setItem(k, v) } catch (e) {} } };

/* ---------- colour ramp (same stops as the notebook heat map) ---------- */
const STOPS = [[0, [25, 181, 160]], [.4, [246, 222, 139]], [.7, [245, 139, 60]], [1, [181, 18, 63]]];
function ramp(v) {
  v = Math.max(0, Math.min(1, v));
  for (let i = 1; i < STOPS.length; i++) if (v <= STOPS[i][0]) {
    const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (v - a) / (b - a);
    return `rgb(${ca.map((x, k) => Math.round(x + (cb[k] - x) * t)).join(",")})`;
  }
}
const riskWord = v => v < .35 ? ["Low risk", "good"] : v < .65 ? ["Medium risk", "warn"] : ["High risk", "bad"];
const riskColor = v => v < .35 ? "var(--good)" : v < .65 ? "var(--warn)" : "var(--bad)";
const dayLabel = d => d === 0 ? "today" : `in ${d} day${d === 1 ? "" : "s"}`;

const S = { meta: null, L: null, day: 0, sel: null, revised: new Set(), plan: { k: 5, h: 14 }, tab: "map", timer: null };
const eff = (it, d) => (S.revised.has(it.id) ? it.riskRev : it.risk)[d];

async function api(url, opts) {
  const r = await fetch(url, opts); const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || "Something went wrong. Please try again.");
  return j;
}

/* ---------- line chart helper (SVG) ---------- */
function lineChart(series, { marker = null, w = 420, h = 190, thr = true } = {}) {
  const m = { l: 34, r: 8, t: 8, b: 24 }, iw = w - m.l - m.r, ih = h - m.t - m.b;
  const X = d => m.l + (d / 60) * iw, Y = v => m.t + (1 - v) * ih;
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Forgetting risk over the next 60 days">`;
  [0, .5, 1].forEach(v => s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" ${v === .5 && thr ? 'stroke-dasharray="4 4"' : ""}/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`);
  [0, 15, 30, 45, 60].forEach(d => s += `<text x="${X(d)}" y="${h - 6}" text-anchor="middle">${d === 0 ? "today" : "+" + d}</text>`);
  series.forEach(se => {
    const pts = se.data.map((v, d) => `${X(d).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
    s += `<polyline points="${pts}" fill="none" stroke="${se.color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" ${se.dash ? 'stroke-dasharray="6 5"' : ""}/>`;
  });
  if (marker !== null) {
    s += `<line x1="${X(marker)}" x2="${X(marker)}" y1="${m.t}" y2="${m.t + ih}" stroke="var(--fg)" stroke-width="1.5" opacity=".6"/>`;
    series.forEach(se => s += `<circle cx="${X(marker)}" cy="${Y(se.data[marker])}" r="4.5" fill="${se.color}" stroke="var(--surface)" stroke-width="2"/>`);
  }
  return s + "</svg>";
}
const keyHTML = items => `<div class="key">${items.map(i => `<span><i style="background:${i[1]}"></i>${i[0]}</span>`).join("")}</div>`;

/* ---------- routing ---------- */
function setTab(t) {
  if (!["map", "check", "plan", "model"].includes(t)) t = "map";
  S.tab = t;
  $$(".tabpane").forEach(p => p.hidden = p.id !== "tab-" + t);
  $$(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === t));
  $("#learnerbar").hidden = !(t === "map" || t === "plan");
  stop();
  if (t === "map") renderMap(); if (t === "plan") renderPlan(); if (t === "check") runCheck(); if (t === "model") renderModel();
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => { location.hash = b.dataset.tab; }));
addEventListener("hashchange", () => setTab(location.hash.slice(1)));

/* ---------- learner loading ---------- */
async function loadLearner(id) {
  S.L = await api("/api/learner/" + encodeURIComponent(id));
  afterLearner();
}
function afterLearner() {
  S.revised = new Set(); S.day = 0; $("#day").value = 0;
  const top = [...S.L.items].sort((a, b) => b.risk[0] - a.risk[0])[0]; S.sel = top.id;
  $("#learnerNote").textContent = S.L.notes.join(" ") || (S.L.id === "My data" ? `${S.L.items.length} concepts scored from your file.` : "A held-out learner the model never saw during training.");
  if (S.tab === "map") renderMap(); if (S.tab === "plan") renderPlan();
}

/* ---------- KNOWLEDGE MAP ---------- */
function renderMap() {
  if (!S.L) return;
  const items = S.L.items, d = S.day, n = items.length;
  const risks = items.map(i => eff(i, d));
  const gone = risks.filter(r => r >= .5).length, avg = risks.reduce((a, b) => a + b, 0) / n;
  const now = items.filter(i => i.risk[0] >= .5).length;
  $("#mapHeadline").textContent = d === 0 ? `${gone} of ${n} concepts are already fading` : `${gone} of ${n} concepts forgotten ${dayLabel(d)}`;
  $("#mapSub").innerHTML = d === 0
    ? `Right now, <b>${gone}</b> concept${gone === 1 ? " has" : "s have"} a 50% or higher chance of being forgotten. Drag the slider to see what happens if you stop studying.`
    : `If you don't study, the average chance of forgetting a concept rises to <b>${pct(avg)}</b> (from ${pct(items.reduce((a, i) => a + eff(i, 0), 0) / n)} today).`;
  drawSpark();

  // tiles grouped by subject
  const groups = new Map(); items.forEach(i => { if (!groups.has(i.subject)) groups.set(i.subject, []); groups.get(i.subject).push(i); });
  const host = $("#tiles");
  if (!host.dataset.built || host.dataset.learner !== S.L.id + items.length) {
    host.dataset.built = 1; host.dataset.learner = S.L.id + items.length;
    host.innerHTML = [...groups].map(([sub, list]) => `<div class="subject"><h3>${esc(sub)}</h3><div class="tiles">${list.map(i =>
      `<button class="tile" data-id="${esc(i.id)}" aria-pressed="false"><span class="n">${esc(i.name)}</span><span class="p num"></span><span class="ck" hidden>✓</span></button>`).join("")}</div></div>`).join("");
    $$(".tile", host).forEach(t => t.addEventListener("click", () => { S.sel = t.dataset.id; renderMap(); }));
  }
  items.forEach(i => {
    const t = $(`.tile[data-id="${CSS.escape(i.id)}"]`, host), r = eff(i, d);
    t.style.backgroundColor = ramp(r); t.classList.toggle("dark", r > .82);
    $(".p", t).textContent = pct(r); $(".ck", t).hidden = !S.revised.has(i.id);
    t.setAttribute("aria-pressed", S.sel === i.id);
    t.setAttribute("aria-label", `${i.name}, ${pct(r)} chance of being forgotten${S.revised.has(i.id) ? ", marked as revised" : ""}`);
  });
  renderDetail(); renderRevise();
}
function drawSpark() {
  const items = S.L.items, n = items.length;
  const counts = Array.from({ length: 61 }, (_, d) => items.filter(i => eff(i, d) >= .5).length);
  const mx = Math.max(n * .25, ...counts, 1), X = d => d / 60 * 240, Y = c => 58 - (c / mx) * 52;
  const pts = counts.map((c, d) => `${X(d).toFixed(1)},${Y(c).toFixed(1)}`).join(" ");
  $("#spark").innerHTML = `<polygon points="0,58 ${pts} 240,58" fill="var(--accent)" opacity=".16"/><polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="${X(S.day)}" x2="${X(S.day)}" y1="0" y2="58" stroke="var(--fg)" stroke-width="1.5"/><circle cx="${X(S.day)}" cy="${Y(counts[S.day])}" r="4.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
    <text x="${Math.min(X(S.day) + 6, 200)}" y="12" font-size="12" font-weight="700" fill="var(--fg)">${counts[S.day]}</text>`;
}
function renderDetail() {
  const it = S.L.items.find(i => i.id === S.sel); if (!it) return;
  const d = S.day, rev = S.revised.has(it.id), r = eff(it, d), [w, cls] = riskWord(r);
  const series = [{ data: it.risk, color: "var(--bad)" }, { data: it.riskRev, color: "var(--good)", dash: true }];
  $("#detail").className = "panel detail";
  $("#detail").innerHTML = `<h2>${esc(it.name)}</h2><div class="muted small">${esc(it.subject)}</div>
    <div class="pills"><span class="pill">${esc(it.difficulty)}</span><span class="pill">${esc(it.mode)}</span><span class="pill">avg score ${pct(it.avgScore)}</span><span class="pill">${it.revisions} revision${it.revisions === 1 ? "" : "s"}</span></div>
    <div class="bigrisk"><b class="num" style="color:${riskColor(r)}">${pct(r)}</b><span class="pill ${cls}">${w}</span><span class="muted small">${dayLabel(d)}${rev ? ", after revising" : ""}</span></div>
    ${keyHTML([["If you do nothing", "var(--bad)"], ["If you revise today", "var(--good)"]])}
    ${lineChart(series, { marker: d, w: 320, h: 170 })}
    <p class="why">${it.reasons.length ? "Main reasons: " + esc(it.reasons.join(" · ")) + "." : "No single weak spot stands out."} Last revised ${it.daysRevised} days ago.</p>
    <div class="actions" style="margin-top:12px"><button id="toggleRev" class="btn ${rev ? "ghost" : ""}">${rev ? "Undo revision" : "Mark as revised today"}</button></div>`;
  $("#toggleRev").addEventListener("click", () => { rev ? S.revised.delete(it.id) : S.revised.add(it.id); renderMap(); });
}
function renderRevise() {
  const d = S.day, list = [...S.L.items].sort((a, b) => eff(b, d) - eff(a, d)).slice(0, 8);
  $("#reviseSub").textContent = `Highest chance of being forgotten ${dayLabel(d)}.`;
  $("#reviseList").innerHTML = list.map(i => { const r = eff(i, d); return `<li><button data-id="${esc(i.id)}"><span><span class="nm">${esc(i.name)}</span><br><span class="sj">${esc(i.subject)}${S.revised.has(i.id) ? " · revised ✓" : ""}</span></span><span class="pc num" style="color:${riskColor(r)}">${pct(r)}</span><span class="bar"><i style="width:${r * 100}%;background:${ramp(r)}"></i></span></button></li>`; }).join("");
  $$("#reviseList button").forEach(b => b.addEventListener("click", () => { S.sel = b.dataset.id; renderMap(); }));
}
const stop = () => { if (S.timer) { clearInterval(S.timer); S.timer = null; } $("#play").textContent = "▶ Play"; };
$("#play").addEventListener("click", () => {
  if (S.timer) return stop();
  if (S.day >= 60) { S.day = 0; $("#day").value = 0; }
  $("#play").textContent = "❚❚ Pause";
  S.timer = setInterval(() => { if (S.day >= 60) return stop(); S.day++; $("#day").value = S.day; renderMap(); }, 110);
});
$("#day").addEventListener("input", e => { S.day = +e.target.value; renderMap(); });
$("#day").addEventListener("pointerdown", stop);

/* ---------- CHECK A CONCEPT ---------- */
const F = { diff: "Medium", mode: "Practice", rev: 0 };
function seg(id, key, onchange) {
  const el = $(id);
  const set = v => { F[key] = v; $$("button", el).forEach(b => b.setAttribute("aria-checked", b.dataset.v === v)); };
  $$("button", el).forEach(b => b.addEventListener("click", () => { set(b.dataset.v); onchange && onchange(); }));
  return set;
}
let setDiff, setMode, checkTimer;
function initCheck() {
  const by = {}; S.meta.concepts.forEach(c => (by[c.subject] ||= []).push(c));
  $("#f_concept").innerHTML = Object.entries(by).map(([s, l]) => `<optgroup label="${esc(s)}">${l.map(c => `<option value="${c.concept_id}">${esc(c.concept_name)}</option>`).join("")}</optgroup>`).join("");
  $("#f_concept").value = "C13";
  setDiff = seg("#f_diff", "diff", runCheck); setMode = seg("#f_mode", "mode", runCheck);
  const pick = () => { const c = S.meta.concepts.find(c => c.concept_id === $("#f_concept").value); setDiff(c.difficulty_level); };
  $("#f_concept").addEventListener("change", () => { pick(); runCheck(); });
  pick(); setMode("Video");
  const link = () => {
    const dl = +$("#f_dl").value; $("#f_lr").max = dl;
    if (F.rev === 0) $("#f_lr").value = dl; else if (+$("#f_lr").value > dl) $("#f_lr").value = dl;
    $("#lrField").classList.toggle("disabled", F.rev === 0); $("#f_lr").disabled = F.rev === 0;
    $("#o_score").textContent = $("#f_score").value + "%"; $("#o_dl").textContent = dl + " days"; $("#o_lr").textContent = F.rev === 0 ? "never revised" : $("#f_lr").value + " days";
    $("#o_att").textContent = $("#f_att").value; $("#o_hint").textContent = $("#f_hint").value; $("#o_rev").textContent = F.rev;
  };
  ["#f_score", "#f_dl", "#f_lr", "#f_att", "#f_hint"].forEach(s => $(s).addEventListener("input", () => { link(); runCheck(); }));
  $("#revDown").addEventListener("click", () => { F.rev = Math.max(0, F.rev - 1); if (F.rev === 0) $("#f_lr").value = $("#f_dl").value; else if (+$("#f_lr").value === +$("#f_dl").value) $("#f_lr").value = Math.min(7, $("#f_dl").value); link(); runCheck(); });
  $("#revUp").addEventListener("click", () => { F.rev = Math.min(15, F.rev + 1); if (F.rev === 1) $("#f_lr").value = Math.min(+$("#f_dl").value, 10); link(); runCheck(); });
  $("#f_score").value = 60; $("#f_dl").value = 20; link();
}
function runCheck() {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    const body = { concept_id: $("#f_concept").value, difficulty_level: F.diff, study_mode: F.mode, avg_score: +$("#f_score").value / 100,
      n_revisions: F.rev, days_since_learning: +$("#f_dl").value, days_since_last_revision: +$("#f_lr").value, n_attempts: +$("#f_att").value, hint_count: +$("#f_hint").value };
    try { showCheck(await api("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })); }
    catch (e) { $("#checkResult").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }, 120);
}
function showCheck(r) {
  const [w, cls] = riskWord(r.now), C = 2 * Math.PI * 54, col = riskColor(r.now);
  const when = r.day50 === null ? "Not within 60 days" : r.day50 === 0 ? "Already past it" : `In ${r.day50} day${r.day50 === 1 ? "" : "s"}`;
  const whenRev = r.day50Rev === null ? "Not within 60 days" : `In ${r.day50Rev} days`;
  const advice = r.now >= .65 ? "Revise this today. A short practice session will make the biggest difference."
    : r.now >= .35 ? "Plan a quick revision in the next few days before it slips further." : "You're in good shape. A light refresh later will keep it that way.";
  $("#checkResult").innerHTML = `<div class="verdict">
      <div class="ring"><svg viewBox="0 0 132 132" width="132" height="132"><circle cx="66" cy="66" r="54" fill="none" stroke="var(--sunk)" stroke-width="14"/><circle cx="66" cy="66" r="54" fill="none" stroke="${ramp(r.now)}" stroke-width="14" stroke-linecap="round" stroke-dasharray="${C * r.now} ${C}" transform="rotate(-90 66 66)"/></svg><b class="num" style="color:${col}">${pct(r.now)}</b></div>
      <div><span class="pill ${cls}">${w}</span><h2 style="margin-top:6px">${r.now >= .65 ? "You're likely to forget this" : r.now >= .35 ? "This is starting to fade" : "You'll probably remember this"}</h2><p class="muted" style="max-width:40ch;margin-top:4px">${advice}</p></div></div>
    <div>${keyHTML([["If you do nothing", "var(--bad)"], ["If you revise today", "var(--good)"]])}${lineChart([{ data: r.risk, color: "var(--bad)" }, { data: r.riskRev, color: "var(--good)", dash: true }], { w: 560, h: 220, marker: 0 })}</div>
    <dl class="facts" style="margin:0">
      <div><dt>Chance of forgetting in a week</dt><dd class="num">${pct(r.week)} <small>→ ${pct(r.weekRev)} if revised</small></dd></div>
      <div><dt>Passes 50% risk</dt><dd>${when}</dd><dd><small>${r.day50Rev !== null || r.day50 !== null ? "if revised: " + whenRev : ""}</small></dd></div>
      <div><dt>Chance of forgetting in a month</dt><dd class="num">${pct(r.month)} <small>→ ${pct(r.monthRev)} if revised</small></dd></div>
    </dl>
    ${r.reasons.length ? `<p class="why">What pushes the risk up: <b>${esc(r.reasons.join(" · "))}</b>.</p>` : ""}
    <p class="muted small">The forecast is the model's estimate, extended forward in time. It was not checked against real future outcomes, and "if you revise" shows what the model associates with revising, not a proven effect.</p>`;
}

/* ---------- STUDY PLAN ---------- */
let planRows = [];
function renderPlan() {
  if (!S.L) return;
  const { k, h } = S.plan, items = S.L.items, n = items.length, kk = Math.min(k, n);
  $("#o_k").textContent = kk; $("#p_k").max = Math.min(10, n); $("#p_k").value = kk;
  $$("#p_h button").forEach(b => b.setAttribute("aria-checked", +b.dataset.v === h));
  $("#planSub").textContent = `Pick how many concepts you can revise today. Mindra chooses the ones most likely to be forgotten within ${h} days.`;
  const ranked = [...items].sort((a, b) => b.risk[h] - a.risk[h]), top = ranked.slice(0, kk);
  const E = items.reduce((s, i) => s + i.risk[h], 0), saved = top.reduce((s, i) => s + (i.risk[h] - i.riskRev[h]), 0);
  $("#planSummary").innerHTML = `<div class="grp"><span>Expected to forget within ${h} days</span><div class="big num">${E.toFixed(1)} of ${n}</div></div><div class="arrow">→</div>
    <div class="grp"><span>After revising your top ${kk} today</span><div class="big num">${(E - saved).toFixed(1)} of ${n}</div></div>
    <p>That is about <b>${saved.toFixed(1)} fewer concept${saved.toFixed(1) === "1.0" ? "" : "s"} forgotten</b> for ${kk} short revision${kk === 1 ? "" : "s"}.</p>`;
  planRows = top;
  $("#planList").innerHTML = `<div class="prow head"><span></span><span>Concept</span><span>Risk in ${h} days</span><span>If revised today</span><span>Why</span></div>` +
    top.map((i, x) => `<div class="prow"><span class="rk">${x + 1}</span><div class="nmc"><div class="nm">${esc(i.name)}</div><div class="muted small">${esc(i.subject)} · ${esc(i.difficulty)}</div></div>
      <div class="a"><span class="pc num" style="color:${riskColor(i.risk[h])}">${pct(i.risk[h])}</span><div class="bar"><i style="width:${i.risk[h] * 100}%;background:${ramp(i.risk[h])}"></i></div></div>
      <div class="b"><span class="pc num" style="color:${riskColor(i.riskRev[h])}">${pct(i.riskRev[h])}</span><div class="bar"><i style="width:${i.riskRev[h] * 100}%;background:${ramp(i.riskRev[h])}"></i></div></div>
      <div class="w small muted">${esc(i.reasons.join(" · ") || "Fading over time")}</div></div>`).join("");
  const cross = i => { const x = i.risk.findIndex(v => v >= .5); return x; };
  const lanes = [["Already at risk", i => cross(i) === 0], ["Within 7 days", i => cross(i) > 0 && cross(i) <= 7], ["Within 30 days", i => cross(i) > 7 && cross(i) <= 30], ["Later or safe", i => cross(i) === -1 || cross(i) > 30]];
  $("#lanes").innerHTML = lanes.map(([t, f]) => { const l = items.filter(f).sort((a, b) => (cross(a) < 0 ? 99 : cross(a)) - (cross(b) < 0 ? 99 : cross(b)));
    return `<div class="lane"><h3>${t} <span class="muted">(${l.length})</span></h3>${l.length ? l.map(i => `<div class="chip"><span>${esc(i.name)}</span><b>${cross(i) > 0 ? "+" + cross(i) + "d" : cross(i) === 0 ? "now" : "–"}</b></div>`).join("") : '<span class="muted small">Nothing here.</span>'}</div>`; }).join("");
}
$("#p_k").addEventListener("input", e => { S.plan.k = +e.target.value; renderPlan(); });
$$("#p_h button").forEach(b => b.addEventListener("click", () => { S.plan.h = +b.dataset.v; renderPlan(); }));
$("#printPlan").addEventListener("click", () => print());
$("#dlPlan").addEventListener("click", () => {
  const h = S.plan.h, q = s => `"${String(s).replace(/"/g, '""')}"`;
  const csv = ["rank,concept,subject,risk_in_" + h + "_days,risk_if_revised_today,reasons", ...planRows.map((i, x) => [x + 1, q(i.name), q(i.subject), i.risk[h], i.riskRev[h], q(i.reasons.join("; "))].join(","))].join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "mindra_study_plan.csv"; a.click();
});

/* ---------- HOW IT WORKS ---------- */
function renderModel() {
  const I = S.meta.info, R = I.results, G = R["Gradient Boosting"], T = I.targets, D = I.dataset, tk = I.topk.find(x => x.k === 5);
  $("#modelSub").textContent = `Tested on ${D.test_rows.toLocaleString()} concept records from ${D.test_students} students the model had never seen.`;
  const goals = [["Ranking quality (ROC-AUC)", G.auc, T.auc, I.ci.auc], ["Recall — forgotten concepts caught", G.recall, T.recall, I.ci.recall], ["F1-score", G.f1, T.f1, I.ci.f1]];
  const names = Object.keys(R), cols = { "Logistic Regression": "var(--good)", "Random Forest": "var(--warn)", "Gradient Boosting": "var(--accent)" };
  const maxImp = Math.max(...I.importance.map(x => x.value)), cm = I.confusion;
  const roc = `<svg class="chart" viewBox="0 0 340 312" role="img" aria-label="ROC curves of the three models"><line x1="40" y1="270" x2="330" y2="10" stroke="var(--line)" stroke-dasharray="4 4"/>` +
    [0, .5, 1].map(v => `<text x="34" y="${274 - v * 260}" text-anchor="end">${v}</text><text x="${40 + v * 290}" y="290" text-anchor="middle">${v}</text>`).join("") +
    names.map(n => `<polyline fill="none" stroke="${cols[n]}" stroke-width="${n === "Gradient Boosting" ? 3.4 : 2}" points="${I.roc[n].fpr.map((f, x) => `${(40 + f * 290).toFixed(1)},${(270 - I.roc[n].tpr[x] * 260).toFixed(1)}`).join(" ")}"/>`).join("") +
    `<text x="185" y="308" text-anchor="middle">false alarm rate (x) vs. concepts caught (y)</text></svg>`;
  const cal = I.calibration, W = 300, calSvg = `<svg class="chart" viewBox="0 0 340 300" role="img" aria-label="Calibration chart"><line x1="40" y1="270" x2="330" y2="10" stroke="var(--line)" stroke-dasharray="4 4"/>` +
    [0, .5, 1].map(v => `<text x="34" y="${274 - v * 260}" text-anchor="end">${v * 100}%</text><text x="${40 + v * 290}" y="290" text-anchor="middle">${v * 100}%</text>`).join("") +
    `<polyline fill="none" stroke="var(--accent)" stroke-width="3" points="${cal.predicted.map((p, x) => `${(40 + p * 290).toFixed(1)},${(270 - cal.observed[x] * 260).toFixed(1)}`).join(" ")}"/>` +
    cal.predicted.map((p, x) => `<circle cx="${40 + p * 290}" cy="${270 - cal.observed[x] * 260}" r="4" fill="var(--accent)"/>`).join("") + `</svg>`;
  $("#modelBody").innerHTML = `<div class="mgrid">
    <div class="panel"><h2>Did it meet its goals?</h2><p class="muted small">Targets were set before training. The ranges come from resampling students; recall and F1 clear their targets only narrowly.</p>${goals.map(([t, v, g, c]) => `<div class="goal"><span>${t}</span><b class="num" style="color:var(--good)">${v.toFixed(3)} ✓ <span class="muted" style="font-weight:500">target ${g.toFixed(2)} · 95% range ${c[0].toFixed(2)}–${c[1].toFixed(2)}</span></b><div class="bar" style="grid-column:1/-1"><i style="width:${v * 100}%;background:var(--good)"></i></div></div>`).join("")}
      <div class="compare"><div><div class="big num" style="color:var(--accent)">${pct(tk.prec_model)}</div><span class="muted small">of the 5 concepts Mindra flags per student were truly forgotten</span></div><div><div class="big num muted">${pct(tk.prec_random)}</div><span class="muted small">when 5 concepts are picked at random</span></div></div></div>
    <div class="panel"><h2>Three models compared</h2><p class="muted small">Gradient Boosting is used in this app.</p><table><thead><tr><th>Model</th><th>AUC</th><th>Recall</th><th>F1</th><th>Accuracy</th></tr></thead><tbody>${names.map(n => `<tr class="${n === "Gradient Boosting" ? "best" : ""}"><td>${n}</td><td class="num">${R[n].auc.toFixed(3)}</td><td class="num">${R[n].recall.toFixed(3)}</td><td class="num">${R[n].f1.toFixed(3)}</td><td class="num">${R[n].accuracy.toFixed(3)}</td></tr>`).join("")}</tbody></table>
      <p class="muted small" style="margin-top:12px">The three models are within 0.003 AUC of each other, so the choice matters little. A single feature (time since last revision) already reaches AUC ${I.one_feature_auc.toFixed(2)}; the other signals add the rest.</p></div>
    <div class="panel"><h2>What drives forgetting</h2><p class="muted small">How much accuracy drops when each signal is scrambled.</p><div style="margin-top:8px">${I.importance.slice(0, 7).map(x => `<div class="impbar"><span>${esc(x.label)}</span><div class="bar"><i style="width:${x.value / maxImp * 100}%"></i></div><span class="num">${x.value.toFixed(3)}</span></div>`).join("")}</div></div>
    <div class="panel"><h2>Right and wrong calls</h2><p class="muted small">Held-out students, 50% threshold.</p><div class="cm" style="margin-top:12px"><span></span><span>Predicted remembered</span><span>Predicted forgotten</span>
      <span style="writing-mode:vertical-rl;transform:rotate(180deg);text-align:center">Truly remembered</span><div class="cell" style="background:var(--good-bg)">${cm[0][0]}<small>correct</small></div><div class="cell" style="background:var(--warn-bg)">${cm[0][1]}<small>false alarm</small></div>
      <span style="writing-mode:vertical-rl;transform:rotate(180deg);text-align:center">Truly forgotten</span><div class="cell" style="background:var(--bad-bg)">${cm[1][0]}<small>missed</small></div><div class="cell" style="background:var(--good-bg)">${cm[1][1]}<small>caught</small></div></div></div>
    <div class="panel"><h2>ROC curves</h2>${keyHTML(names.map(n => [n, cols[n]]))}${roc}</div>
    <div class="panel"><h2>Can you trust the percentages?</h2><p class="muted small">A "70% risk" should come true about 70% of the time. The average gap is ${(cal.gap * 100).toFixed(1)} points.</p>${calSvg}</div>
  </div>
  <div class="honest" style="margin-top:18px"><b>About the data.</b> The real ASSISTments and EdNet logs were not available, so Mindra is trained on ${D.rows.toLocaleString()} simulated records (${D.students} students × ${D.concepts} programming concepts) generated from an Ebbinghaus-style forgetting curve with noise. These numbers describe that simulation, not real learners. Swap in real logs with the same columns and re-run <code>python train.py</code>.</div>`;
}

/* ---------- upload ---------- */
$("#openUpload").addEventListener("click", () => { $("#upErr").textContent = ""; $("#uploadDlg").showModal(); });
$("#upGo").addEventListener("click", async () => {
  const f = $("#fileIn").files[0]; if (!f) { $("#upErr").textContent = "Choose a CSV file first."; return; }
  const fd = new FormData(); fd.append("file", f); $("#upGo").disabled = true; $("#upGo").textContent = "Scoring…";
  try {
    S.L = await api("/api/upload", { method: "POST", body: fd });
    if (!$("#learner option[value='__mine']")) $("#learner").insertAdjacentHTML("afterbegin", `<option value="__mine">My data</option>`);
    $("#learner").value = "__mine"; $("#uploadDlg").close(); afterLearner();
  } catch (e) { $("#upErr").textContent = e.message; }
  $("#upGo").disabled = false; $("#upGo").textContent = "Score my data";
});
$("#learner").addEventListener("change", e => { if (e.target.value !== "__mine") loadLearner(e.target.value); });

/* ---------- theme, help, boot ---------- */
$("#theme").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const nxt = cur === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = nxt; store.set("mindra-theme", nxt);
  if (S.tab === "map") renderMap();
});
$("#helpClose").addEventListener("click", () => { $("#help").hidden = true; store.set("mindra-help", "1"); });

(async function boot() {
  S.meta = await api("/api/meta");
  $("#learner").innerHTML = S.meta.students.map((s, i) => `<option value="${s}">Demo learner ${s}</option>`).join("");
  initCheck();
  $("#help").hidden = store.get("mindra-help") === "1";
  await loadLearner(S.meta.students[0]);
  setTab(location.hash.slice(1) || "map");
})();
})();
