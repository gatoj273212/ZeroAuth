"""Run with python -m scripts.browser_smoke after installing Playwright and Edge.
Uses isolated local data, synthetic timings and a virtual passkey. Stop the demo first.
"""
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from flask import Flask
from playwright.sync_api import sync_playwright, expect
from werkzeug.serving import make_server

from backend.app import create_app
from local_agent.agent_api import create_agent_app
from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline


def check(browser, backend, pipeline):
    recording = bool(os.getenv("ZEROAUTH_VIDEO"))
    size = {"width": 1360, "height": 920}
    page = browser.new_page(viewport=size, **(
        {"record_video_dir": "artifacts", "record_video_size": size} if recording else {}))

    def caption(message, seconds=7):
        if not recording:
            return
        page.evaluate("""message => {
          const note = document.getElementById("caption") || document.createElement("div");
          note.id = "caption";
          note.style.cssText = "position:fixed;bottom:0;left:0;right:0;z-index:9999;padding:18px;background:#061526;color:#9affdd;text-align:center;font:600 19px Segoe UI,sans-serif;border-top:2px solid #68e5c0";
          note.textContent = "SYNTHETIC DEMO   /   " + message;
          document.body.append(note);
        }""", message)
        page.wait_for_timeout(seconds * 1000)

    def screenshot(name):
        if os.getenv("ZEROAUTH_SCREENSHOTS"):
            page.screenshot(path=f"docs/{name}.png", full_page=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(8000)
    page.route("https://**/*", lambda route: route.abort())
    dev = page.context.new_cdp_session(page)
    dev.send("WebAuthn.enable")
    dev.send("WebAuthn.addVirtualAuthenticator", {"options": {
        "protocol": "ctap2", "transport": "internal", "hasResidentKey": True,
        "hasUserVerification": True, "isUserVerified": True, "automaticPresenceSimulation": True}})
    url = "http://localhost:8080/"
    if not recording:
        page.goto(url + "index.html")
        page.locator("#previewTypingInput").press_sequentially("I love machine learning", delay=15)
        expect(page.locator("#metricTrust")).to_have_text("Complete")
        page.goto(url + "register.html")
        page.locator("#btnTarget5").click()
        page.locator("#regTypingInput").press_sequentially("zeroauth protects your digital identity", delay=15)
        expect(page.locator("#enrollmentProgressText")).to_contain_text("1 of 5")
    page.goto(url + "workspace.html")
    expect(page.locator("#login")).to_be_visible()
    samples = page.evaluate("""() => Array.from({length: 12}, (_, j) => {
      const presses = Array.from({length:50}, (_, i) => {
        const pressTime = i*(160+j), dwellMs = 80+j+i%4;
        return {pressTime, releaseTime:pressTime+dwellMs, dwellMs};
      });
      return new KeystrokeDynamicsCollector().extractTimings(presses).features;
    })""")
    page.evaluate("""async samples => {
      const api = window.ZeroAuthAPI;
      const name = 'smoketest';
      const enrolled = await api.enrollLocalUser(name, samples.map(features => ({features})));
      await api.registerUserWithBackend(name, "test@example.org", enrolled.public_key_hex);
      const ch = await api.requestChallenge(name);
      for(const features of samples) {
        const check = await api.verifyTypingWithLocalAgent(name, features);
        if(!check.auth_ticket) continue;
        const proof = await api.generateSchnorrProof(name, ch.nonce, ch.session_id, check.auth_ticket);
        const result = await api.authenticateWithBackend(name, ch.challenge_id,
          proof.commitment_R_hex, proof.response_s_hex, ch.session_id);
        if(result.session_token) throw Error("Token leaked");
        return;
      }
      throw Error("Synthetic login failed");
    }""", samples)
    issued = len(pipeline.active_tickets)
    assert issued == 1
    page.goto(url + "dashboard.html")
    expect(page.locator("#telemetryCryptoStatus")).to_have_text("Schnorr")
    caption("A local typing check authorized a Schnorr proof. The server verified it.")
    if not recording:
        page.locator("#checkDevice").click()
        expect(page.locator("#passkeyStatus")).to_contain_text("Built-in verification available")
    page.locator("#addPasskey").click()
    expect(page.locator("#passkeyStatus")).to_have_text("Passkey added.")
    caption("A virtual authenticator added a passkey for the next login.")
    page.locator("#btnRevokeSession").click()
    page.wait_for_url("**/login.html")
    page.locator("#loginUsername").fill("smoketest")
    caption("Choose the passkey option to let the device verify the user.")
    page.locator("#usePasskey").click()
    page.wait_for_url("**/dashboard.html")
    expect(page.locator("#telemetryCryptoStatus")).to_have_text("Passkey")
    screenshot("overview")
    caption("The same account is now signed in with a passkey.")
    page.locator(".action").click()
    expect(page.locator("#toggle")).to_be_enabled()
    caption("Monitoring starts only after consent and applies to this scratchpad.")
    if not recording:
        page.locator("summary").click()
        page.locator("#record").check()
    page.locator("#toggle").click()
    expect(page.locator("#draft")).to_be_enabled()
    page.evaluate("""() => {
      // Place the synthetic baseline in the past so that its last release
      // precedes the UI handover marker, even in the accelerated smoke run.
      const t = performance.now() - 9000;
      if (trial) trialStart = t;
      for(let i=0;i<50;i++){
        windowData.down({code:"KeyA"}, t+i*166);
        windowData.up({code:"KeyA"}, t+i*166+86+i%4);
      }
    }""")
    page.wait_for_function("!busy")
    assert int(page.locator("#score").inner_text()) < 30
    page.locator("#draft").fill("This is a controlled demonstration of local timing analysis.")
    caption("The first 50 synthetic key timings match the enrolled rhythm.")
    if not recording:
        page.locator("#handover").click()
    page.evaluate("windowData.clear()")
    # Feed controlled timing values through the same windowing and inference path.
    for start, count in [(0, 50), (50, 25), (75, 25)]:
        page.evaluate("""([start,count]) => {
          const t = trial ? trialStart + trial.handover_s*1000 + 1 : performance.now();
          for(let i=start; i<start+count; i++){
            const code = {code:"KeyA"};
            windowData.down(code, t+i*600);
            windowData.up(code, t+i*600+(i%2 ? 210 : 380));
          }
        }""", [start, count])
        page.wait_for_function("!busy")
        if start == 0:
            caption("Now the input rhythm changes. A single high score keeps the session open.")
        if start == 50:
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            caption("The timing table shows how each change contributes to the risk score.", 8)
            page.evaluate("window.scrollTo(0, 0)")
            screenshot("workspace")
    expect(page.locator("#notice")).to_contain_text("Session revoked")
    caption("Three consecutive high scores cleared the draft and revoked the server session.")
    assert page.request.get("http://localhost:5000/api/dashboard").status == 401
    if recording:
        page.goto(url + "dashboard.html")
        expect(page.locator("#signIn")).to_be_visible()
        caption("The dashboard requires a new login. Detection accuracy still needs human trials.", 8)
        video = page.video
        page.context.close()
        video.save_as("docs/zeroauth-demo.webm")
        video.delete()
    else:
        expect(page.locator("#download")).to_be_enabled()
        with page.expect_download() as download:
            page.locator("#download").click()
        import json
        metrics = json.loads(download.value.path().read_text())
        assert len(metrics["windows"]) == 4 and metrics["handover_keys"] == 50
        from scripts.evaluate_windows import evaluate
        report = evaluate([metrics])
        assert report["detected"] == 1 and report["median_keys_detected_only"] == 100
        assert report["genuine_windows"] == 1 and report["other_windows"] == 3
    assert not errors, errors
    assert len(pipeline.active_tickets) == issued
    print("PASS: synthetic enrollment, Schnorr login, virtual passkey registration, logout, passkey login, three synthetic windows and session lock")


def main():
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    with TemporaryDirectory() as folder, sync_playwright() as p:
        root = Path(folder)
        backend = create_app({"DATABASE_PATH": root / "test.db"})
        pipeline = LocalAuthPipeline(root / "models", root / "profiles",
                                     SecureKeyStore(root / "keys", use_dpapi=False))
        ui = Flask("smoke", static_folder=str(Path("frontend").resolve()), static_url_path="")
        servers = [make_server("127.0.0.1", port, app) for port, app in
                   [(5000, backend), (5001, create_agent_app(pipeline)), (8080, ui)]]
        for server in servers:
            Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = p.chromium.launch(channel="msedge", headless=True)
            try:
                check(browser, backend, pipeline)
            finally:
                browser.close()
        finally:
            for server in servers:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    main()
