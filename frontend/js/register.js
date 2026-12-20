/**
 * ZeroAuth User Registration & Keystroke Collection (register.js)
 * ===============================================================
 * Implements Stage 5: Keystroke Dynamics Data Collection.
 * Collects 10 authentic, verified samples, presenting a fresh, distinct
 * calibration sentence for every sample to build a rich neuro-motor baseline.
 * 
 * Strict Privacy Guarantees:
 * - Operates entirely in browser RAM.
 * - Raw characters and timings are never sent to Flask or remote servers.
 * - Stores calibrated baseline in local memory for the local client agent.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Pool of varied, high-character-coverage calibration sentences
  const pendingRegistrations = new Map();
  const ENROLLMENT_SENTENCES = [
    "zeroauth protects your digital identity",
    "continuous biometric verification is active",
    "zero knowledge proofs ensure privacy",
    "adaptive learning detects behavioral drift",
    "local machine learning models run securely",
    "private cryptographic keys never leave memory",
    "subconscious typing rhythms are unique",
    "high precision timing captures cadence",
    "discrete logarithm security guards access",
    "seamless passwordless authentication engine",
    "secure client keystore shields credentials",
    "fast neural inference verifies genuine users",
    "practice typing at a comfortable pace",
    "intelligent trust scoring stops impostors",
    "safe decentralized identity for everyone"
  ];

  let targetSamplesCount = 10; // Default target: 10 samples
  let sentenceOffset = 0; // Manual shuffle offset if user requests new sentence
  let collectedSamples = [];

  // DOM Elements
  const usernameInput = document.getElementById("regUsername");
  const emailInput = document.getElementById("regEmail");
  const typingInput = document.getElementById("regTypingInput");
  const phraseDisplay = document.getElementById("phraseDisplay");
  const phraseLabelSample = document.getElementById("phraseLabelSample");
  const phraseCharCount = document.getElementById("phraseCharCount");
  const btnShufflePhrase = document.getElementById("btnShufflePhrase");
  const resetBtn = document.getElementById("btnResetAttempt");
  const progressBar = document.getElementById("enrollmentProgressBar");
  const progressText = document.getElementById("enrollmentProgressText");
  const progressPercentText = document.getElementById("enrollmentPercent");
  const targetIndicator = document.getElementById("targetIndicator");
  const sampleListContainer = document.getElementById("sampleTrackerList");
  const registrationStatusBadge = document.getElementById("regStatusBadge");
  const btnFinalize = document.getElementById("btnFinalizeRegistration");
  const featuresPreviewBox = document.getElementById("featuresPreviewBox");
  const alertBox = document.getElementById("regAlertBox");
  const alertText = document.getElementById("regAlertText");
  const liveStatus = document.getElementById("liveCollectorStatus");

  // Local feature demonstration elements
  const liveFeatureBadge = document.getElementById("liveFeatureBadge");
  const statDwell = document.getElementById("statDwell");
  const statFlight = document.getElementById("statFlight");
  const statKP = document.getElementById("statKP");
  const statSpeed = document.getElementById("statSpeed");
  const statCV = document.getElementById("statCV");
  const statPauses = document.getElementById("statPauses");

  // Target toggle buttons
  const btnTarget5 = document.getElementById("btnTarget5");
  const btnTarget10 = document.getElementById("btnTarget10");
  const btnTarget20 = document.getElementById("btnTarget20");

  /**
   * Computes the sentence for a given sample index.
   */
  function getSentenceForSample(sampleIndex) {
    const idx = (sampleIndex + sentenceOffset) % ENROLLMENT_SENTENCES.length;
    return ENROLLMENT_SENTENCES[idx];
  }

  function getActiveSentence() {
    return getSentenceForSample(collectedSamples.length);
  }

  // Toggle Target Count (5, 10, or 20)
  function setTargetCount(count, activeBtn) {
    targetSamplesCount = count;
    [btnTarget5, btnTarget10, btnTarget20].forEach(btn => {
      if (btn) {
        if (btn === activeBtn) {
          btn.className = "btn btn-secondary btn-sm active-target";
        } else {
          btn.className = "btn btn-outline btn-sm";
        }
      }
    });
    if (targetIndicator) targetIndicator.textContent = `Target: ${targetSamplesCount} Samples`;
    renderProgressUI();
    updateActiveSentenceUI();
  }

  if (btnTarget5) btnTarget5.addEventListener("click", () => setTargetCount(5, btnTarget5));
  if (btnTarget10) btnTarget10.addEventListener("click", () => setTargetCount(10, btnTarget10));
  if (btnTarget20) btnTarget20.addEventListener("click", () => setTargetCount(20, btnTarget20));

  // Shuffle / Generate New Sentence Button
  if (btnShufflePhrase) {
    btnShufflePhrase.addEventListener("click", () => {
      sentenceOffset = (sentenceOffset + 1) % ENROLLMENT_SENTENCES.length;
      updateActiveSentenceUI();
      if (typingInput) typingInput.focus();
    });
  }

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

  /**
   * Updates dynamic character matching guide for whatever sentence is active.
   */
  function updatePhraseDisplay(currentText) {
    if (!phraseDisplay) return;
    const target = getActiveSentence();
    let html = "";
    for (let i = 0; i < target.length; i++) {
      const targetChar = target[i];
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

  /**
   * Updates active target sentence in UI and notifies the collector.
   */
  function updateActiveSentenceUI() {
    if (collectedSamples.length >= targetSamplesCount) {
      if (phraseLabelSample) phraseLabelSample.textContent = "All Samples Complete";
      if (phraseCharCount) phraseCharCount.textContent = "Done";
      if (phraseDisplay) phraseDisplay.innerHTML = `<span style="color: var(--accent-green-bright);">✓ Baseline Calibration Complete (${collectedSamples.length} Samples Captured)</span>`;
      if (typingInput) {
        typingInput.disabled = true;
        typingInput.value = "";
        typingInput.placeholder = "Enrollment complete. Click 'Train Profile & Generate Keys' below.";
      }
      return;
    }

    typingInput.disabled = false;
    const currentSentence = getActiveSentence();
    collector.setTargetPhrase(currentSentence);
    updatePhraseDisplay("");

    if (phraseLabelSample) {
      phraseLabelSample.textContent = `Sample ${collectedSamples.length + 1} of ${targetSamplesCount}`;
    }
    if (phraseCharCount) {
      phraseCharCount.textContent = `${currentSentence.length} Characters`;
    }
    if (typingInput) {
      typingInput.value = "";
      typingInput.placeholder = `Type: "${currentSentence}"`;
    }
  }

  // Render Collection Progress & Sample Tracker History
  function renderProgressUI() {
    if (!sampleListContainer) return;
    sampleListContainer.innerHTML = "";
    const totalToDisplay = Math.max(targetSamplesCount, collectedSamples.length);

    for (let i = 1; i <= totalToDisplay; i++) {
      const isDone = i <= collectedSamples.length;
      const isActive = i === collectedSamples.length + 1 && !isDone;

      const item = document.createElement("div");
      item.className = `sample-item ${isDone ? "completed" : ""} ${isActive ? "active" : ""}`;

      let sentencePreview = getSentenceForSample(i - 1);
      if (sentencePreview.length > 28) {
        sentencePreview = sentencePreview.slice(0, 26) + "...";
      }

      let metaText = "Pending";
      if (isDone) {
        const s = collectedSamples[i - 1];
        metaText = `${s.features.typing_speed_wpm} WPM • ${Math.round(s.features.mean_dwell_time * 1000)}ms dwell`;
      } else if (isActive) {
        metaText = "Current Target";
      }

      item.innerHTML = `
        <div class="sample-item-left">
          <div class="sample-dot"></div>
          <div>
            <div class="sample-title">Sample ${i} of ${targetSamplesCount}: "${sentencePreview}"</div>
            <div style="font-size: 0.75rem; color: var(--text-muted);">${isDone ? "✓ Motor Baseline Captured" : "Timing sample"}</div>
          </div>
        </div>
        <div class="sample-meta">${metaText}</div>
      `;
      sampleListContainer.appendChild(item);
    }

    // Scroll active item into view
    const activeItem = sampleListContainer.querySelector(".sample-item.active");
    if (activeItem) {
      activeItem.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    // Progress percentage
    const percent = Math.min(100, Math.round((collectedSamples.length / targetSamplesCount) * 100));
    if (progressBar) progressBar.style.width = `${percent}%`;
    if (progressText) progressText.textContent = `${collectedSamples.length} of ${targetSamplesCount} samples completed`;
    if (progressPercentText) progressPercentText.textContent = `${percent}%`;

    // Status Badges & Button States
    if (collectedSamples.length === 0) {
      registrationStatusBadge.className = "badge badge-amber";
      registrationStatusBadge.textContent = `Collecting (0/${targetSamplesCount})`;
      btnFinalize.classList.add("btn-disabled");
      btnFinalize.setAttribute("disabled", "true");
      btnFinalize.textContent = `Collect ${targetSamplesCount} Samples to Train Profile (0 / ${targetSamplesCount})`;
    } else if (collectedSamples.length < targetSamplesCount) {
      registrationStatusBadge.className = "badge badge-cyan";
      registrationStatusBadge.textContent = `Calibrating (${collectedSamples.length}/${targetSamplesCount})`;
      btnFinalize.classList.add("btn-disabled");
      btnFinalize.setAttribute("disabled", "true");
      btnFinalize.textContent = `Collect ${targetSamplesCount - collectedSamples.length} More Samples to Finalize`;
    } else {
      registrationStatusBadge.className = "badge badge-green";
      registrationStatusBadge.textContent = `Baseline Complete (${collectedSamples.length} Samples)`;
      btnFinalize.classList.remove("btn-disabled");
      btnFinalize.removeAttribute("disabled");
      btnFinalize.textContent = `Train Profile & Generate Keys (${collectedSamples.length} Samples)`;
      renderAggregatedProfile();
    }
  }

  // Update Local Feature Demonstration Card for Last Captured Sample
  function updateLastSampleDisplay(sample) {
    if (!sample || !sample.features) return;
    const f = sample.features;

    if (liveFeatureBadge) {
      liveFeatureBadge.textContent = `Sample ${collectedSamples.length} Captured`;
      liveFeatureBadge.className = "badge badge-green";
    }

    if (statDwell) statDwell.textContent = `${Math.round(f.mean_dwell_time * 1000)} ms`;
    if (statFlight) statFlight.textContent = `${Math.round(f.mean_flight_time * 1000)} ms`;
    if (statKP) statKP.textContent = `${Math.round(f.mean_key_pair_timing * 1000)} ms`;
    if (statSpeed) statSpeed.textContent = `${f.typing_speed_wpm} WPM`;
    if (statCV) statCV.textContent = `${f.cv_dwell_time.toFixed(3)}`;
    if (statPauses) statPauses.textContent = `${f.pause_count} (${Math.round(f.total_pause_duration * 1000)}ms)`;
  }

  // Render Aggregated Profile when target reached
  function renderAggregatedProfile() {
    if (collectedSamples.length === 0 || !featuresPreviewBox) return;

    const count = collectedSamples.length;
    const avgDwell = Math.round(
      (collectedSamples.reduce((acc, s) => acc + s.features.mean_dwell_time, 0) / count) * 1000
    );
    const avgFlight = Math.round(
      (collectedSamples.reduce((acc, s) => acc + s.features.mean_flight_time, 0) / count) * 1000
    );
    const avgKP = Math.round(
      (collectedSamples.reduce((acc, s) => acc + s.features.mean_key_pair_timing, 0) / count) * 1000
    );
    const avgWpm = (
      collectedSamples.reduce((acc, s) => acc + s.features.typing_speed_wpm, 0) / count
    ).toFixed(1);
    const avgCVDwell = (
      collectedSamples.reduce((acc, s) => acc + s.features.cv_dwell_time, 0) / count
    ).toFixed(3);
    const avgRollover = Math.round(
      (collectedSamples.reduce((acc, s) => acc + s.features.rollover_ratio, 0) / count) * 100
    );

    featuresPreviewBox.innerHTML = `
      <div style="font-size: 0.88rem; font-weight: 700; color: var(--accent-green-bright); margin-bottom: 0.6rem;">
        ✓ Calibrated Baseline Motor Profile (${count} samples):
      </div>
      <div class="feature-row">
        <span>Average Key Hold (Dwell):</span>
        <span class="val">${avgDwell} ms</span>
      </div>
      <div class="feature-row">
        <span>Average Flight Time:</span>
        <span class="val">${avgFlight} ms</span>
      </div>
      <div class="feature-row">
        <span>Average Key-Pair Latency (DD):</span>
        <span class="val">${avgKP} ms</span>
      </div>
      <div class="feature-row">
        <span>Mean Typing Speed:</span>
        <span class="val">${avgWpm} WPM</span>
      </div>
      <div class="feature-row">
        <span>Dwell Variability (CV):</span>
        <span class="val">${avgCVDwell}</span>
      </div>
      <div class="feature-row">
        <span>Key Rollover (Touch-Typing):</span>
        <span class="val">${avgRollover}%</span>
      </div>
    `;
    featuresPreviewBox.style.display = "block";
  }

  // Initialize KeystrokeDynamicsCollector from keystroke.js
  const initialSentence = getSentenceForSample(0);
  const collector = new KeystrokeDynamicsCollector({
    targetPhrase: initialSentence,
    pauseThresholdMs: 250.0,
    allowBackspace: true,
    strictErrorFree: false,

    onProgress: (data) => {
      hideAlert();
      updatePhraseDisplay(data.currentText);

      if (data.isTypoPresent) {
        liveStatus.textContent = "Mismatch detected. Please use backspace to correct.";
        liveStatus.style.color = "var(--accent-red)";
        typingInput.classList.add("error");
      } else {
        liveStatus.textContent = `Typing: ${data.correctCount}/${data.totalTargetLength} characters (${data.liveCadenceWpm} WPM)`;
        liveStatus.style.color = "var(--text-muted)";
        typingInput.classList.remove("error");
      }
    },

    onComplete: (sampleResult) => {
      if (!sampleResult.isValid) {
        showAlert(sampleResult.error || "Incomplete or invalid sample. Please re-type the sentence.");
        collector.reset();
        updatePhraseDisplay("");
        return;
      }

      collectedSamples.push({features: sampleResult.features});

      // Flash success animation on input and lock temporarily
      typingInput.classList.add("success");
      typingInput.readOnly = true;
      typingInput.value = "";
      updateLastSampleDisplay(sampleResult);

      setTimeout(() => {
        typingInput.readOnly = false;
        typingInput.classList.remove("success");
        collector.reset();
        renderProgressUI();

        if (collectedSamples.length < targetSamplesCount) {
          updateActiveSentenceUI();
          liveStatus.textContent = `Sample ${collectedSamples.length} captured! New sentence loaded above for Sample ${collectedSamples.length + 1}.`;
          liveStatus.style.color = "var(--accent-green-bright)";
          if (typingInput) typingInput.focus();
        } else {
          updateActiveSentenceUI();
          liveStatus.textContent = `Target achieved (${collectedSamples.length} valid samples). Ready to finalize!`;
          liveStatus.style.color = "var(--accent-green-bright)";
        }
      }, 350);
    },

    onInterrupted: (reason) => {
      showAlert(reason || "Sample was interrupted and reset. Please re-type without switching windows.");
      collector.reset();
      updatePhraseDisplay("");
      typingInput.classList.remove("success", "error");
      liveStatus.textContent = "Interrupted. Sensor reset.";
      liveStatus.style.color = "var(--accent-amber)";
    }
  });

  collector.attach(typingInput);

  // Reset Button Action
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      collector.reset();
      updatePhraseDisplay("");
      typingInput.classList.remove("success", "error");
      liveStatus.textContent = "Current sample reset. Ready to type.";
      liveStatus.style.color = "var(--text-muted)";
      typingInput.focus();
    });
  }

  // Finalize Registration Action
  if (btnFinalize) {
    btnFinalize.addEventListener("click", async () => {
      const username = usernameInput.value.trim();
      const email = emailInput.value.trim();

      if (!/^[a-zA-Z0-9_]{3,32}$/.test(username)) {
        alert("Use 3-32 letters, digits or underscores for the username.");
        usernameInput.focus();
        return;
      }
      if (!email) {
        alert("Please enter an email address.");
        emailInput.focus();
        return;
      }
      if (collectedSamples.length < 5) {
        alert(`A minimum of 5 valid samples is required for calibration (currently captured: ${collectedSamples.length}). Please type more samples.`);
        return;
      }

      // UI status: In Progress
      btnFinalize.disabled = true;
      btnFinalize.style.opacity = "0.7";
      btnFinalize.textContent = "1/2 Enrolling with Local Python Agent (training models)...";
      registrationStatusBadge.textContent = "Training Local Models...";
      registrationStatusBadge.className = "badge badge-cyan";

      try {
        // Step 1: Enroll with Local Python Agent (port 5001)
        // Trains RF & One-Class SVM models, generates Schnorr keypair, saves private key x in DPAPI
        // A backend retry must reuse the enrolled key instead of rotating it.
        if (!pendingRegistrations.has(username)) {
          const result = await window.ZeroAuthAPI.enrollLocalUser(
            username, collectedSamples.map(({ features }) => ({ features }))
          );
          pendingRegistrations.set(username, result.public_key_hex);
        }
        const publicKeyHex = pendingRegistrations.get(username);

        // Step 2: Register Public Key with Flask Backend (port 5000)
        btnFinalize.textContent = "2/2 Registering public key with Central Backend...";
        registrationStatusBadge.textContent = "Registering Public Key...";

        await window.ZeroAuthAPI.registerUserWithBackend(
          username,
          email,
          publicKeyHex
        );


        // Persist enrollment metadata in local browser storage
        const userProfile = { username };
        try {
          localStorage.setItem("zeroauth_registered_user", JSON.stringify(userProfile));
          localStorage.setItem("zeroauth_active_user", username);
        } catch (err) {
          console.warn("Storage write failed:", err);
        }

        registrationStatusBadge.textContent = "Fully Registered";
        registrationStatusBadge.className = "badge badge-green";
        btnFinalize.textContent = "✓ Registration Complete";

        alert(
          `🎉 Registration & Calibration Complete!\n\n` +
          `User: ${username}\n` +
          `Valid Samples Enrolled: ${collectedSamples.length} (Distinct Sentences)\n` +
          `Local Models Trained: User-Specific Random Forest & One-Class SVM\n` +
          `Private Key: Stored by the local agent\n` +
          `Public Key: Registered in Central Backend SQLite database\n\n` +
          `Proceeding to live authentication.`
        );

        window.location.href = "login.html";
      } catch (error) {
        console.error("[Register Error]", error);
        alert(`Registration Error: ${error.message}`);
        btnFinalize.disabled = false;
        btnFinalize.style.opacity = "1";
        btnFinalize.textContent = "Train Profile & Generate Keys";
        registrationStatusBadge.textContent = "Error - Retry";
        registrationStatusBadge.className = "badge badge-red";
      }
    });
  }

  // Initial render with first sentence
  updateActiveSentenceUI();
  renderProgressUI();
});
