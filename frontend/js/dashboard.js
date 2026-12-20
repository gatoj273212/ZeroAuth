"use strict";
const el = id => document.getElementById(id);
const api = window.ZeroAuthAPI;
let audit = [], reference;

function renderAuditLogs() {
  const body = el("auditLogsTableBody");
  body.replaceChildren();
  for (const item of audit) {
    const row = body.insertRow();
    for (const field of [new Date(item.timestamp).toLocaleString(), item.event_type, item.result])
      row.insertCell().textContent = field;
  }
}

async function loadLiveData() {
  try {
    const {user, session, recent_audit_logs} = await api.fetchDashboardTelemetry();
    if (reference && session.reference !== reference) return location.reload();
    if (reference) return;
    reference = session.reference;
    el("dashUserAvatar").textContent = user.username[0].toUpperCase();
    el("dashUserName").textContent = user.username;
    el("dashUserEmail").textContent = user.email;
    el("schnorrPubKeyVal").textContent = user.public_key_preview;
    el("telemetryAuthStatus").textContent = "Active";
    el("telemetryCryptoStatus").textContent = session.method;
    try {
      const summary = JSON.parse(sessionStorage.getItem("zeroauth_summary"));
      if (summary?.reference === reference && session.method === "Schnorr") {
        el("telemetryConsensus").textContent = summary.trustScore + "%";
        el("telemetryAuthDuration").textContent = summary.duration + " ms";
      }
    } catch { /* No metrics in this tab. */ }
    audit = recent_audit_logs;
    renderAuditLogs();
    el("signIn").hidden = true;
    el("btnRevokeSession").disabled = false;
    el("verified").hidden = false;
    el("notice").textContent = "Session verified. Login measurements are shown when available in this tab.";
  } catch {
    el("verified").hidden = true;
    el("btnRevokeSession").disabled = true;
    el("notice").textContent = "Unable to verify your session. Check the backend or sign in again.";
    el("signIn").hidden = false;
    reference = null;
    audit = [];
  }
}
el("btnClearDemoLogs").onclick = () => { audit = []; renderAuditLogs(); };
el("btnExportTelemetry").onclick = () => {
  const link = document.createElement("a");
  link.download = "zeroauth-events.json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(audit, null, 2)], {type:"application/json"}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
el("btnRevokeSession").onclick = async () => {
  try { await api.logoutBackend(); location.replace("login.html"); }
  catch { el("notice").textContent = "Sign-out unconfirmed. Check the backend and retry."; }
};
window.addEventListener("pageshow", loadLiveData);
setInterval(loadLiveData, 30000);
