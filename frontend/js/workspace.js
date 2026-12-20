"use strict";
const byId = id => document.getElementById(id);
const api = window.ZeroAuthAPI;
const draft = byId("draft"), toggle = byId("toggle");
let user, reference, active = false, locked = false, idle, busy = false;
const historyScores = new RiskHistory();
const windowData = new TimingWindow(assess, n => {
  byId("count").textContent = n + " / 50 keys";
  byId("progress").value = n;
});
function log(message) {
  const item = document.createElement("li");
  item.textContent = new Date().toLocaleTimeString() + "   " + message;
  const list = byId("events");
  list.prepend(item);
  if (list.children.length > 10) list.lastChild.remove();
}
function status(message) {
  byId("notice").textContent = message;
  log(message);
}
function stop(message, permanent = false) {
  active = false;
  byId("handover").disabled = true;
  locked ||= permanent;
  clearTimeout(idle);
  windowData.clear();
  toggle.disabled = locked || busy;
  toggle.textContent = "Enable monitoring";
  draft.disabled = true;
  byId("state").textContent = locked ? "Locked" : "Paused";
  if (locked) {
    draft.value = "";
    byId("terms").replaceChildren();
    byId("history").replaceChildren();
    byId("events").replaceChildren();
    for (const id of ["user", "rf", "svm", "drift", "score"]) byId(id).textContent = "-";
    byId("login").hidden = false;
  }
  status(message);
}
async function session() {
  const result = await api.fetchDashboardTelemetry();
  if (!result.session.reference || (reference && reference !== result.session.reference)) {
    throw Error("Session changed");
  }
  reference = result.session.reference;
  user = result.user.username;
  byId("user").textContent = user;
}
async function restrict() {
  stop("Workspace locked. Revoking the session...", true);
  try {
    await api.post("/api/session/restrict", {reference});
    api.clearSession();
    status("Session revoked after three high-risk windows. Sign in again.");
  } catch {
    status("Local lock only. Server revocation unconfirmed. Retrying...");
    setTimeout(async () => {
      try { await session(); await restrict(); }
      catch { status("Session unavailable. Server revocation unconfirmed. Sign in again."); }
    }, 5000);
  }
}
function showResult(data, label) {
  byId("state").textContent = active ? label : "Paused";
  byId("score").textContent = data.risk;
  const bar = document.createElement("i");
  bar.style.height = Math.max(3, data.risk) + "%";
  bar.className = data.risk >= 60 ? "high" : data.risk >= 30 ? "medium" : "";
  bar.title = String(data.risk);
  const chart = byId("history");
  chart.append(bar);
  if (chart.children.length > 24) chart.firstChild.remove();
  const points = data.model_points;
  byId("rf").textContent = Math.round(100 * data.rf_probability) + "% match \u00b7 +" + points.forest;
  byId("svm").textContent = (data.svm_inlier ? "Inlier" : "Outlier") + " \u00b7 +" + points.svm;
  byId("drift").textContent = data.drift + " \u00b7 +" + points.drift;
  const table = byId("terms");
  table.replaceChildren();
  for (const t of data.timings) {
    const row = table.insertRow();
    for (const value of [t.feature.replaceAll("_"," "), t.baseline_ms+" ms", t.current_ms+" ms", t.points])
      row.insertCell().textContent = value;
  }
  log(label + " risk \u00b7 " + data.risk + " / 100");
}
let trial = null;
let trialStart;
byId("handover").onclick = () => {
  windowData.clear();
  trial.handover_s = (performance.now() - trialStart) / 1000;
  trial.handover_keys = windowData.total;
  byId("handover").disabled = true;
  byId("download").disabled = true;
  byId("trialStatus").textContent = "Handover marked. Continue typing in the scratchpad.";
  draft.focus();
};
byId("download").onclick = () => {
  const link = document.createElement("a");
  link.download = "trial-" + crypto.randomUUID() + ".json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(trial)], {type:"application/json"}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
async function assess(features, span) {
  if (busy) return stop("Assessment delayed. Monitoring paused.");
  busy = true;
  const start = performance.now();
  try {
    const data = await api.post("/local/assess", {user_id:user, features});
    if (locked) return;
    const verdict = historyScores.add(data.risk);
    if (trial && span) {
      trial.windows.push({start_s:(span.start - trialStart)/1000, end_s:(span.end - trialStart)/1000,
        keys:span.keys, risk:data.risk, latency_ms:performance.now()-start});
      byId("download").disabled = false;
      byId("trialStatus").textContent = trial.windows.length + " windows recorded in this tab.";
    }
    showResult(data, verdict.label);
    if (verdict.restrict) await restrict();
    else if (active) byId("notice").textContent = data.risk >= 60 ?
      "Significant change detected. Checking the next window." : "Monitoring this field on your device.";
  } catch (error) {
    if (!locked) stop("Assessment unavailable. " + error.message);
  } finally {
    busy = false;
    toggle.disabled = locked;
  }
}
function resetIdle() {
  clearTimeout(idle);
  idle = setTimeout(() => stop("Paused after one minute without typing."), 60000);
}
toggle.onclick = async () => {
  if (active) return stop("Monitoring paused. The incomplete window was discarded.");
  toggle.disabled = true;
  try {
    await session();
    await api.fetchLocalProfileStatus(user);
    if (locked || document.hidden) return;
    windowData.clear();
    const record = byId("record");
    if (!record.disabled && record.checked) {
      trial = {handover_s:null, handover_keys:null, windows:[]};
      trialStart = performance.now();
    }
    record.disabled = true;
    byId("handover").disabled = !trial || trial.handover_s !== null;
    active = true;
    draft.disabled = false;
    draft.focus();
    toggle.textContent = "Pause";
    byId("state").textContent = "Collecting";
    status("Monitoring this field on your device.");
    resetIdle();
  } catch (error) {
    stop("Could not start. " + error.message);
  } finally { toggle.disabled = locked || busy; }
};
draft.addEventListener("keydown", e => {
  if (active) { resetIdle(); windowData.down(e, performance.now()); }
});
draft.addEventListener("keyup", e => { if (active) windowData.up(e, performance.now()); });
draft.addEventListener("blur", () => windowData.clear());
document.addEventListener("visibilitychange", () => {
  if (document.hidden && active) stop("Monitoring paused while the page is hidden.");
});
window.addEventListener("pagehide", () => {
  trial = null;
  byId("download").disabled = true;
  stop("Session view closed.", true);
});
window.addEventListener("pageshow", e => { if (e.persisted) location.reload(); });
async function check() {
  if (locked) return;
  try {
    await session();
    if (!locked && !active && toggle.disabled && !busy) {
      toggle.disabled = false;
      status("Monitoring is off. Enable it to start a temporary writing session.");
    }
  } catch { stop("Session unavailable. Please sign in again.", true); }
}
check();
setInterval(check, 15000);
