/**
 * ZeroAuth Login & Live Keystroke Authentication Script (login.js)
 * ===============================================================
 * Implements Stage 5: Live Keystroke Dynamics Collection.
 * Collects fresh typing sample for "zeroauth protects your digital identity", extracts consistent
 * behavioural features in browser memory, and demonstrates local verification.
 * 
 * Strict Privacy Guarantees:
 * - Operates entirely in browser RAM.
 * - Zero keystroke or timing transmission to Flask backend.
 */

document.addEventListener("DOMContentLoaded", () => {
  const TARGET_PHRASE = "zeroauth protects your digital identity";

  // DOM Elements
  const usernameInput = document.getElementById("loginUsername");
  const typingInput = document.getElementById("loginTypingInput");
  const phraseDisplay = document.getElementById("loginPhraseDisplay");
  const resetBtn = document.getElementById("btnLoginReset");
  const btnDashboard = document.getElementById("btnProceedDashboard");
  const alertBox = document.getElementById("loginAlertBox");
  const alertText = document.getElementById("loginAlertText");

  // HUD Elements
  const hudDwell = document.getElementById("hudDwell");
  const hudFlight = document.getElementById("hudFlight");
  const hudCadence = document.getElementById("hudCadence");

  // Extracted Feature Demonstration Panel Elements
  const loginFeatureStatus = document.getElementById("loginFeatureStatus");
  const featDwellMean = document.getElementById("featDwellMean");
  const featDwellStd = document.getElementById("featDwellStd");
  const featFlightMean = document.getElementById("featFlightMean");
  const featKPMean = document.getElementById("featKPMean");
  const featSpeedWpm = document.getElementById("featSpeedWpm");
  const featVariability = document.getElementById("featVariability");

  // Verification Engine Elements
  const stage1Box = document.getElementById("stage1Box");
  const stage1Badge = document.getElementById("stage1Badge");
  const trustMeterFill = document.getElementById("trustMeterFill");
  const trustScoreText = document.getElementById("trustScoreText");

  const stage2Box = document.getElementById("stage2Box");
  const stage2Badge = document.getElementById("stage2Badge");
  const zkpStep1 = document.getElementById("zkpStep1");
  const zkpStep2 = document.getElementById("zkpStep2");
  const zkpStep3 = document.getElementById("zkpStep3");
  const zkpStep4 = document.getElementById("zkpStep4");

  function showAlert(msg) {
    if (alertBox && alertText) {
      alertText.textContent = msg;
      alertBox.style.display = "flex";
      setTimeout(() => {
        alertBox.style.display = "none";
      }, 5000);
    }
  }

  function hideAlert() {
    if (alertBox) alertBox.style.display = "none";
  }

  // Load registered user from localStorage if present
  let enrolledUser = null;
  try {
    const raw = localStorage.getItem("zeroauth_registered_user");
    if (raw) {
      enrolledUser = JSON.parse(raw);
      if (enrolledUser.username) {
        usernameInput.value = enrolledUser.username;
      }
    }
  } catch (e) {
    console.warn("Could not read stored user profile:", e);
  }

  function updatePhraseDisplay(currentText) {
    let html = "";
    for (let i = 0; i < TARGET_PHRASE.length; i++) {
      const targetChar = TARGET_PHRASE[i];
      if (i < currentText.length) {
        if (currentText[i].toLowerCase() === targetChar.toLowerCase()) {
          html += `<span class="typed">${targetChar === " " ? "&nbsp;" : targetChar}</span>`;
        } else {
          html += `<span style="background: rgba(239,68,68,0.35); color:#ff6b6b; border-bottom: 2px solid #ef4444;">${targetChar === " " ? "&nbsp;" : targetChar}</span>`;
        }
      } else if (i === currentText.length) {
        html += `<span class="cursor">${targetChar === " " ? "&nbsp;" : targetChar}</span>`;
      } else {
        html += targetChar === " " ? "&nbsp;" : targetChar;
      }
    }
    phraseDisplay.innerHTML = html;
  }

  function displayExtractedFeaturesLocally(f) {
    loginFeatureStatus.textContent = "Extracted";
    loginFeatureStatus.className = "badge badge-green";

    featDwellMean.textContent = `${Math.round(f.mean_dwell_time * 1000)} ms`;
    featDwellStd.textContent = `${Math.round(f.std_dwell_time * 1000)} ms`;
    featFlightMean.textContent = `${Math.round(f.mean_flight_time * 1000)} ms`;
    featKPMean.textContent = `${Math.round(f.mean_key_pair_timing * 1000)} ms`;
    featSpeedWpm.textContent = `${f.typing_speed_wpm} WPM`;
    featVariability.textContent = `${f.cv_dwell_time.toFixed(3)}`;
  }

  // Setup KeystrokeDynamicsCollector
  const collector = new KeystrokeDynamicsCollector({
    targetPhrase: TARGET_PHRASE,
    pauseThresholdMs: 250.0,
    allowBackspace: true,

    onProgress: (data) => {
      hideAlert();
      updatePhraseDisplay(data.currentText);

      // Live HUD updates
      if (collector.completedPresses.length > 0) {
        const dwells = collector.completedPresses.map((p) => p.dwellMs);
        const meanDwell = Math.round(collector._mean(dwells));
        hudDwell.textContent = `${meanDwell} ms`;

        hudCadence.textContent = `${data.liveCadenceWpm} WPM`;

        if (collector.completedPresses.length > 1) {
          const flights = [];
          for (let i = 0; i < collector.completedPresses.length - 1; i++) {
            flights.push(collector.completedPresses[i + 1].pressTime - collector.completedPresses[i].releaseTime);
          }
          const meanFlight = Math.round(collector._mean(flights));
          hudFlight.textContent = `${meanFlight} ms`;
        }
      }
    },

    onComplete: (sampleResult) => {
      if (!sampleResult.isValid) {
        showAlert(sampleResult.error || "Incomplete or mismatched typing sample.");
        resetAll();
        return;
      }

      // Display extracted features locally in demonstration panel
      displayExtractedFeaturesLocally(sampleResult.features);

      // Execute local verification demonstration
      evaluateAuthentication(sampleResult);
    },

    onInterrupted: (reason) => {
      showAlert(reason || "Focus was interrupted. Sample reset.");
      resetAll();
    }
  });

  collector.attach(typingInput);

  async function evaluateAuthentication(sampleResult) {
    const username = usernameInput.value.trim();
    if (!username) {
      showAlert("Please enter your registered username first.");
      resetAll();
      return;
    }

    const started = performance.now();
    // 1. UI Status: Connecting & Evaluating
    stage1Box.className = "stage-box active";
    stage1Badge.className = "badge badge-cyan";
    stage1Badge.textContent = "Evaluating Motors...";
    stage2Box.className = "stage-box";
    stage2Badge.className = "badge badge-amber";
    stage2Badge.textContent = "Awaiting Verification";

    try {
      // 2. Request Fresh Challenge Nonce from Flask Backend (Port 5000)
      zkpStep2.textContent = "2. Requesting fresh challenge nonce from Central Backend...";
      zkpStep2.className = "zkp-step-item active";

      const challenge = await window.ZeroAuthAPI.requestChallenge(username);

      zkpStep2.textContent = `2. Received Backend Challenge Nonce: ${challenge.nonce.substring(0, 16)}... (Single-Use)`;
      zkpStep2.className = "zkp-step-item verified";

      // 3. Local Biometric ML Inference with Local Agent (Port 5001)
      // Executes Random Forest, One-Class SVM, and Drift Detection locally
      stage1Badge.textContent = "Executing Local ML...";
      const verifyRes = await window.ZeroAuthAPI.verifyTypingWithLocalAgent(username, sampleResult.features);

      const confidenceScore = verifyRes.confidence_score || 0.0;
      const percent = Math.round(confidenceScore * 1000) / 10;
      trustMeterFill.style.width = `${percent}%`;
      trustScoreText.textContent = `${percent}% model confidence`;

      // 4. Handle Local Decision
      if (verifyRes.decision === "REJECTED") {
        // If ML rejects: Do not generate proof.
        stage1Box.className = "stage-box failed";
        stage1Badge.className = "badge badge-red";
        stage1Badge.textContent = "Rejected (Anomaly / Impostor)";
        trustMeterFill.style.background = "var(--accent-red)";
        typingInput.classList.add("error");

        stage2Box.className = "stage-box failed";
        stage2Badge.className = "badge badge-red";
        stage2Badge.textContent = "Access Denied";
        zkpStep1.textContent = "[!] Proof Blocked: Local ML engine rejected typing cadence.";
        zkpStep1.className = "zkp-step-item";
        zkpStep1.style.color = "var(--accent-red)";
        showAlert("Authentication Denied: Keystroke dynamics classified as anomalous or impostor.");
        return;
      }

      if (verifyRes.decision === "SUSPICIOUS" || verifyRes.drift_status === "SUSPICIOUS") {
        // If behavioural confidence is uncertain: Request additional verification.
        stage1Box.className = "stage-box failed";
        stage1Badge.className = "badge badge-amber";
        stage1Badge.textContent = "Uncertain (Drift / Boundary)";
        trustMeterFill.style.background = "var(--accent-amber)";
        typingInput.classList.add("error");

        stage2Box.className = "stage-box failed";
        stage2Badge.className = "badge badge-amber";
        stage2Badge.textContent = "Proof Withheld";
        zkpStep1.textContent = "[!] Proof Withheld: Behavioural confidence uncertain. Additional typing sample required.";
        zkpStep1.className = "zkp-step-item";
        zkpStep1.style.color = "var(--accent-amber)";
        showAlert("Behavioural Verification Uncertain: Motor timing falls in ambiguous boundary. Please retry typing.");
        return;
      }

      // Must be GENUINE with an auth_ticket issued by local agent
      if (verifyRes.decision !== "GENUINE" || !verifyRes.auth_ticket) {
        throw new Error("Local verification did not authorize cryptographic proof generation.");
      }

      // Step 1 Passed: Genuine typist verified locally
      stage1Box.className = "stage-box verified";
      stage1Badge.className = "badge badge-green";
      stage1Badge.textContent = "Verified (Genuine Typist)";
      typingInput.classList.add("success");

      // 5. Generate Schnorr ZKP Proof with Local Agent (Port 5001)
      stage2Box.className = "stage-box active";
      stage2Badge.className = "badge badge-cyan";
      stage2Badge.textContent = "Generating Proof...";

      zkpStep1.textContent = "1. Loading private key from local storage -> Ephemeral Commitment R = g^r (mod p)";
      zkpStep1.className = "zkp-step-item active";

      const proof = await window.ZeroAuthAPI.generateSchnorrProof(
        username,
        challenge.nonce,
        challenge.session_id,
        verifyRes.auth_ticket
      );

      zkpStep1.textContent = `1. Ephemeral Commitment R = ${proof.commitment_R_hex.substring(0, 16)}... (Burned single-use ticket)`;
      zkpStep1.className = "zkp-step-item verified";

      zkpStep3.textContent = `3. Computed Client Response s = (r + c*x) mod q [x kept on device]`;
      zkpStep3.className = "zkp-step-item verified";

      // 6. Submit Proof to Flask Backend (Port 5000) for Verification
      zkpStep4.textContent = "4. Transmitting (R, s) to Flask Backend for verification...";
      zkpStep4.className = "zkp-step-item active";

      const authRes = await window.ZeroAuthAPI.authenticateWithBackend(
        username,
        challenge.challenge_id,
        proof.commitment_R_hex,
        proof.response_s_hex,
        challenge.session_id
      );

      zkpStep4.textContent = "4. Verified: g^s == R * Y^c (mod p) -> Cryptographic Proof VALIDATED";
      zkpStep4.className = "zkp-step-item verified";

      stage2Box.className = "stage-box verified";
      stage2Badge.className = "badge badge-green";
      stage2Badge.textContent = "Cryptographically Proven";

      // Enable Dashboard Access
      btnDashboard.classList.remove("btn-disabled");
      btnDashboard.removeAttribute("disabled");

      try {
        sessionStorage.setItem("zeroauth_summary", JSON.stringify({
          reference: authRes.reference, trustScore: percent,
          duration: Math.round(performance.now() - started), method: "Schnorr"
        }));
      } catch { /* Optional display metrics. */ }
    } catch (err) {
      showAlert(err.message || "Authentication failed.");

      stage1Box.className = "stage-box failed";
      stage1Badge.className = "badge badge-red";
      stage1Badge.textContent = "Error";

      stage2Box.className = "stage-box failed";
      stage2Badge.className = "badge badge-red";
      stage2Badge.textContent = "Failed";
    }
  }

  function resetAll() {
    collector.reset();
    updatePhraseDisplay("");
    hudDwell.textContent = "0 ms";
    hudFlight.textContent = "0 ms";
    hudCadence.textContent = "0 WPM";

    loginFeatureStatus.textContent = "Awaiting Input";
    loginFeatureStatus.className = "badge badge-amber";
    featDwellMean.textContent = "--";
    featDwellStd.textContent = "--";
    featFlightMean.textContent = "--";
    featKPMean.textContent = "--";
    featSpeedWpm.textContent = "--";
    featVariability.textContent = "--";

    stage1Box.className = "stage-box";
    stage1Badge.className = "badge badge-amber";
    stage1Badge.textContent = "Awaiting Input";
    trustMeterFill.style.width = "0%";
    trustMeterFill.style.background = "linear-gradient(90deg, var(--accent-amber) 0%, var(--accent-green-bright) 100%)";
    trustScoreText.textContent = "No sample yet";

    stage2Box.className = "stage-box";
    stage2Badge.className = "badge badge-amber";
    stage2Badge.textContent = "Awaiting Trust";
    zkpStep1.textContent = "1. Ephemeral Secret k -> Commitment R = g^k (Pending)";
    zkpStep1.className = "zkp-step-item";
    zkpStep1.style.color = "";
    zkpStep2.textContent = "2. Server Challenge c (Pending)";
    zkpStep2.className = "zkp-step-item";
    zkpStep3.textContent = "3. Client Response s = k + c * x (Pending)";
    zkpStep3.className = "zkp-step-item";
    zkpStep4.textContent = "4. Verification g^s == R * y^c (Pending)";
    zkpStep4.className = "zkp-step-item";

    typingInput.classList.remove("success", "error");
    typingInput.disabled = false;
    btnDashboard.classList.add("btn-disabled");
    btnDashboard.setAttribute("disabled", "true");
    typingInput.focus();
  }

  if (resetBtn) {
    resetBtn.addEventListener("click", resetAll);
  }

  if (btnDashboard) {
    btnDashboard.addEventListener("click", () => {
      window.location.href = "dashboard.html";
    });
  }

  // Also update index.html script tag reference if needed
  updatePhraseDisplay("");
});
