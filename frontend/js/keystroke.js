/**
 * ZeroAuth Keystroke Dynamics Collection Engine (keystroke.js)
 * ============================================================
 * Client-side keystroke dynamics timing capture and
 * behavioural feature extraction using high-resolution performance.now().
 * 
 * Strict Privacy Guarantees:
 * - Operates entirely within local browser memory.
 * - The UI sends numeric timing summaries to the loopback agent only.
 * - Never exposes timing data in URLs or unencrypted query parameters.
 * 
 * Collected Feature Categories:
 * 1. Key hold duration (dwell time, H)
 * 2. Flight time (KeyUp -> KeyDown, UD; includes negative rollover)
 * 3. Key-pair timing (KeyDown -> KeyDown, DD)
 * 4. Pause characteristics (hesitations >= 250ms, mean, max, total)
 * 5. Typing speed (CPS, WPM, total duration)
 * 6. Timing variability (CV dwell, CV flight, CV key-pair, RMSSD)
 */

(function (root, factory) {
  if (typeof define === "function" && define.amd) {
    define([], factory);
  } else if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.KeystrokeDynamicsCollector = factory();
    // Maintain alias for compatibility
    root.KeystrokeCollector = root.KeystrokeDynamicsCollector;
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Standard target phrase for ZeroAuth live interaction
  const DEFAULT_TARGET_PHRASE = "I love machine learning";
  const DEFAULT_PAUSE_THRESHOLD_MS = 250.0; // 250 ms standard pause threshold
  const MIN_FEASIBLE_DWELL_MS = 1.0; // 1 ms minimum physical debounce
  const MAX_FEASIBLE_DWELL_MS = 5000.0; // 5 seconds maximum feasible key hold

  /**
   * Normalizes a phrase for robust comparison (trims outer whitespace, lowercases,
   * and strips trailing sentence punctuation like periods, commas, or question marks).
   */
  function normalizePhrase(str) {
    if (!str || typeof str !== "string") return "";
    return str.trim().toLowerCase().replace(/[\.\,\!\?]+$/, "");
  }

  /**
   * Core Keystroke Dynamics Collector Class
   */
  class KeystrokeDynamicsCollector {
    constructor(options = {}) {
      this.targetPhrase = options.targetPhrase || DEFAULT_TARGET_PHRASE;
      this.pauseThresholdMs = options.pauseThresholdMs || DEFAULT_PAUSE_THRESHOLD_MS;
      this.allowBackspace = options.allowBackspace !== false;
      this.strictErrorFree = options.strictErrorFree === true;

      // Event callbacks
      this.onProgress = options.onProgress || null;
      this.onComplete = options.onComplete || null;
      this.onError = options.onError || null;
      this.onInterrupted = options.onInterrupted || null;

      // Internal recording state
      this.inputElement = null;
      this.isRecording = false;
      this.isInterrupted = false;
      this.interruptionReason = null;
      this.startTime = null;
      this._isFinalizing = false;

      // Event queues
      this.pendingDowns = new Map(); // Key -> Array of { pressTime }
      this.completedPresses = []; // Array of completed { pressTime, releaseTime, dwellMs }
      this.backspaceCount = 0;

      // Bound listener references for clean cleanup
      this._boundKeyDown = this._handleKeyDown.bind(this);
      this._boundKeyUp = this._handleKeyUp.bind(this);
      this._boundInput = this._handleInput.bind(this);
      this._boundBlur = this._handleWindowBlur.bind(this);
      this._boundVisibilityChange = this._handleVisibilityChange.bind(this);
    }

    /**
     * Attaches event listeners to the specified HTML input or textarea element
     * and global window interruption handlers.
     */
    attach(inputElement) {
      if (!inputElement) {
        throw new Error("Invalid input element provided to KeystrokeDynamicsCollector.");
      }
      this.detach(); // Detach any existing attachment
      this.inputElement = inputElement;

      // Attach element listeners
      inputElement.addEventListener("keydown", this._boundKeyDown);
      inputElement.addEventListener("keyup", this._boundKeyUp);
      inputElement.addEventListener("input", this._boundInput);

      // Attach window interruption and focus change listeners
      window.addEventListener("blur", this._boundBlur);
      document.addEventListener("visibilitychange", this._boundVisibilityChange);
    }

    /**
     * Detaches all event listeners and clears element references.
     */
    detach() {
      if (this.inputElement) {
        this.inputElement.removeEventListener("keydown", this._boundKeyDown);
        this.inputElement.removeEventListener("keyup", this._boundKeyUp);
        this.inputElement.removeEventListener("input", this._boundInput);
        this.inputElement = null;
      }
      window.removeEventListener("blur", this._boundBlur);
      document.removeEventListener("visibilitychange", this._boundVisibilityChange);
    }

    /**
     * Resets the active recording session for a fresh sample attempt.
     */
    reset() {
      this.isRecording = false;
      this.isInterrupted = false;
      this.interruptionReason = null;
      this.startTime = null;

      this.pendingDowns.clear();
      this.completedPresses = [];
      this.backspaceCount = 0;
      this._isFinalizing = false;

      if (this.inputElement) {
        this.inputElement.value = "";
      }
    }

    /**
     * Updates the target phrase dynamically and resets recording state.
     * @param {string} newPhrase
     */
    setTargetPhrase(newPhrase) {
      if (newPhrase && typeof newPhrase === "string") {
        this.targetPhrase = newPhrase;
        this.reset();
      }
    }

    /**
     * KeyDown Event Handler
     */
    _handleKeyDown(e) {
      // 1. Prevent OS Auto-Repeat corruption
      // Holding a key causes repeated keydowns without keyup. We ignore repeats to preserve accurate dwell times.
      if (e.repeat) {
        return;
      }

      // 2. Handle Enter key for instantaneous phrase completion
      if (e.key === "Enter") {
        e.preventDefault();
        const currentText = this.inputElement ? this.inputElement.value : "";
        const target = this.targetPhrase;
        const normCur = normalizePhrase(currentText);
        const normTar = normalizePhrase(target);
        if (normCur === normTar && normCur.length > 0 && !this._isFinalizing) {
          this._isFinalizing = true;
          const sampleResult = this.finalizeSample();
          if (typeof this.onComplete === "function") {
            this.onComplete(sampleResult);
          }
        }
        return;
      }

      const now = performance.now();

      // 3. Filter system modifier keys that don't produce phrase characters
      if (["Alt", "Control", "Meta", "Escape", "Tab", "CapsLock"].includes(e.key)) {
        return;
      }

      if (!this.isRecording) {
        this.isRecording = true;
        this.isInterrupted = false;
        this.startTime = now;
      }

      // 4. Handle Backspace
      if (e.key === "Backspace") {
        this.backspaceCount++;

        if (this.strictErrorFree) {
          // In strict mode (e.g. benchmark collection), backspace invalidates sample immediately
          this.interrupt("Sample rejected: Typographical correction (Backspace) detected during calibration.");
          return;
        }

        // In standard mode, pop the last completed press corresponding to the deleted character
        if (this.completedPresses.length > 0) {
          this.completedPresses.pop();
        }
        return;
      }

      // 5. Store pending keydown in FIFO queue per key code to handle rapid repeated keys
      const queueKey = e.code || e.key;
      if (!this.pendingDowns.has(queueKey)) {
        this.pendingDowns.set(queueKey, []);
      }
      this.pendingDowns.get(queueKey).push({ pressTime: now });
    }

    /**
     * KeyUp Event Handler
     */
    _handleKeyUp(e) {
      if (["Alt", "Control", "Meta", "Escape", "Tab", "CapsLock"].includes(e.key) || e.key === "Enter") {
        return;
      }

      const now = performance.now();

      if (e.key === "Backspace") {
        return;
      }

      const queueKey = e.code || e.key;
      if (this.pendingDowns.has(queueKey) && this.pendingDowns.get(queueKey).length > 0) {
        const item = this.pendingDowns.get(queueKey).shift();
        if (!this.pendingDowns.get(queueKey).length) this.pendingDowns.delete(queueKey);
        const dwellMs = now - item.pressTime;

        // Verify dwell is physically possible
        if (dwellMs >= MIN_FEASIBLE_DWELL_MS && dwellMs <= MAX_FEASIBLE_DWELL_MS) {
          this.completedPresses.push({
            pressTime: item.pressTime,
            releaseTime: now,
            dwellMs: dwellMs
          });
        }
      }
    }

    /**
     * Input Change Event Handler
     */
    _handleInput(e) {
      if (this.isInterrupted || this._isFinalizing) return;

      const currentText = this.inputElement ? this.inputElement.value : "";
      const target = this.targetPhrase;

      // Character-by-character accuracy validation (case-insensitive for typing comfort)
      let correctCount = 0;
      const checkLen = Math.min(currentText.length, target.length);
      for (let i = 0; i < checkLen; i++) {
        if (currentText[i].toLowerCase() === target[i].toLowerCase()) {
          correctCount++;
        } else {
          break; // Stop at first mismatch
        }
      }

      const normCur = normalizePhrase(currentText);
      const normTar = normalizePhrase(target);
      const isCompleteMatch = normCur === normTar && normCur.length > 0;

      // Detect if user has typed characters beyond the matched sequence
      const isTypoPresent = !isCompleteMatch && (currentText.length > correctCount);

      // Trigger progress callback
      if (typeof this.onProgress === "function") {
        this.onProgress({
          currentText,
          targetPhrase: target,
          correctCount,
          totalTargetLength: target.length,
          progressPercent: Math.min(100, Math.round((correctCount / target.length) * 100)),
          isTypoPresent,
          pressCount: this.completedPresses.length,
          backspaceCount: this.backspaceCount,
          liveCadenceWpm: this._calculateLiveWpm()
        });
      }

      // Check if user has completed the required phrase
      if (isCompleteMatch && !this._isFinalizing) {
        this._isFinalizing = true;
        const sampleResult = this.finalizeSample();
        if (typeof this.onComplete === "function") {
          this.onComplete(sampleResult);
        }
      }
    }

    /**
     * Interruption Handler: Window Focus Change
     */
    _handleWindowBlur() {
      if (this.isRecording && this.completedPresses.length > 0 && this.completedPresses.length < this.targetPhrase.length) {
        this.interrupt("Window focus changed during typing. Sample discarded to prevent timing skew.");
      }
    }

    /**
     * Interruption Handler: Page Visibility Change
     */
    _handleVisibilityChange() {
      if (document.hidden && this.isRecording && this.completedPresses.length < this.targetPhrase.length) {
        this.interrupt("Browser tab was hidden during typing. Sample discarded.");
      }
    }

    /**
     * Interrupts the active sample attempt.
     */
    interrupt(reason) {
      this.isInterrupted = true;
      this.interruptionReason = reason;
      this.reset();

      if (typeof this.onInterrupted === "function") {
        this.onInterrupted(reason);
      }
    }

    /**
     * Finalizes and extracts the 6 behavioural feature categories.
     * Validates phrase completeness and consistency.
     */
    finalizeSample() {
      const currentText = this.inputElement ? this.inputElement.value : "";
      const target = this.targetPhrase;

      const normCur = normalizePhrase(currentText);
      const normTar = normalizePhrase(target);

      // Incomplete or mismatch check
      if (normCur !== normTar || normCur.length === 0) {
        return {
          isValid: false,
          error: `Incomplete or incorrect phrase. Expected "${target}" (${target.length} characters), got "${currentText}" (${currentText.length} characters).`
        };
      }

      // Flush any lingering pending keydowns (e.g. final character where keyup hasn't fired yet)
      const now = performance.now();
      for (const items of this.pendingDowns.values()) {
        while (items.length > 0) {
          const item = items.shift();
          const dwellMs = Math.min(MAX_FEASIBLE_DWELL_MS, Math.max(MIN_FEASIBLE_DWELL_MS, now - item.pressTime));
          this.completedPresses.push({
            pressTime: item.pressTime,
            releaseTime: item.pressTime + dwellMs,
            dwellMs: dwellMs
          });
        }
      }
      this.pendingDowns.clear();

      return this.extractTimings([...this.completedPresses].sort((a,b) => a.pressTime - b.pressTime), target);
    }

    // Shared calculation for completed free-text and enrollment samples.
    extractTimings(presses, target = "") {
      const n = presses.length;

      if (n < 2) {
        return {
          isValid: false,
          error: "Insufficient keystrokes recorded (minimum 2 required)."
        };
      }

      // 1. Dwell Times (KeyDown -> KeyUp) in seconds
      const dwellTimes = presses.map((p) => p.dwellMs / 1000.0);

      // 2. Flight Times (KeyUp_i -> KeyDown_{i+1}) and 3. Key-Pair Timings (KeyDown_i -> KeyDown_{i+1}) in seconds
      const flightTimes = [];
      const keyPairTimings = [];

      for (let i = 0; i < n - 1; i++) {
        const cur = presses[i];
        const next = presses[i + 1];

        // Flight time = next press minus current release (can be negative for key rollover)
        const flightSec = (next.pressTime - cur.releaseTime) / 1000.0;
        flightTimes.push(flightSec);

        // Key-pair down-to-down latency = next press minus current press
        const ddSec = (next.pressTime - cur.pressTime) / 1000.0;
        keyPairTimings.push(ddSec);
      }

      // 4. Mathematical Feature Extraction (Consistent with ML Stage 3)
      const meanDwell = this._mean(dwellTimes);
      const stdDwell = this._std(dwellTimes, meanDwell);
      const minDwell = Math.min(...dwellTimes);
      const maxDwell = Math.max(...dwellTimes);

      const meanFlight = this._mean(flightTimes);
      const stdFlight = this._std(flightTimes, meanFlight);

      const meanKP = this._mean(keyPairTimings);
      const stdKP = this._std(keyPairTimings, meanKP);

      // 5. Timing Variability
      const cvDwell = meanDwell > 1e-6 ? stdDwell / meanDwell : 0.0;
      const cvFlight = Math.abs(meanFlight) > 1e-6 ? stdFlight / Math.abs(meanFlight) : 0.0;
      const cvKP = meanKP > 1e-6 ? stdKP / meanKP : 0.0;
      const rmssdDwell = this._rmssd(dwellTimes);
      const rmssdFlight = this._rmssd(flightTimes);

      // 6. Pause Characteristics (Inter-keystroke hesitations >= pauseThresholdMs)
      const pauseThreshSec = this.pauseThresholdMs / 1000.0;
      const pauses = keyPairTimings.filter((t) => t >= pauseThreshSec);
      const pauseCount = pauses.length;
      const pauseRatio = keyPairTimings.length > 0 ? pauseCount / keyPairTimings.length : 0.0;
      const meanPauseDur = pauseCount > 0 ? this._mean(pauses) : 0.0;
      const maxPauseDur = keyPairTimings.length > 0 ? Math.max(...keyPairTimings) : 0.0;
      const totalPauseDur = pauses.reduce((acc, v) => acc + v, 0.0);

      // 7. Overall Typing Rhythm & Speed
      const tStart = presses[0].pressTime;
      const tEnd = presses[n - 1].releaseTime;
      const totalDurationSec = Math.max(0.001, (tEnd - tStart) / 1000.0);
      const typingSpeedCPS = n / totalDurationSec;
      const typingSpeedWPM = typingSpeedCPS * (60.0 / 5.0); // 5 chars per standard word

      const rolloverCount = flightTimes.filter((f) => f < 0.0).length;
      const rolloverRatio = flightTimes.length > 0 ? rolloverCount / flightTimes.length : 0.0;
      const dwellToFlightRatio = meanDwell / Math.max(Math.abs(meanFlight), 1e-6);
      const dwellToLatencyRatio = meanDwell / Math.max(meanKP, 1e-6);
      const fluidityIndex = Math.max(0.0, Math.min(1.0, 1.0 - cvKP));

      // Build structured feature dictionary with consistent ordering and units (seconds)
      const features = {
        mean_dwell_time: Number(meanDwell.toFixed(6)),
        std_dwell_time: Number(stdDwell.toFixed(6)),
        min_dwell_time: Number(minDwell.toFixed(6)),
        max_dwell_time: Number(maxDwell.toFixed(6)),

        mean_flight_time: Number(meanFlight.toFixed(6)),
        std_flight_time: Number(stdFlight.toFixed(6)),

        mean_key_pair_timing: Number(meanKP.toFixed(6)),
        std_key_pair_timing: Number(stdKP.toFixed(6)),

        cv_dwell_time: Number(cvDwell.toFixed(6)),
        cv_flight_time: Number(cvFlight.toFixed(6)),
        cv_key_pair_timing: Number(cvKP.toFixed(6)),
        rmssd_dwell_time: Number(rmssdDwell.toFixed(6)),
        rmssd_flight_time: Number(rmssdFlight.toFixed(6)),

        pause_count: pauseCount,
        pause_ratio: Number(pauseRatio.toFixed(6)),
        mean_pause_duration: Number(meanPauseDur.toFixed(6)),
        max_pause_duration: Number(maxPauseDur.toFixed(6)),
        total_pause_duration: Number(totalPauseDur.toFixed(6)),

        typing_speed_cps: Number(typingSpeedCPS.toFixed(4)),
        typing_speed_wpm: Number(typingSpeedWPM.toFixed(2)),
        total_duration: Number(totalDurationSec.toFixed(4)),

        dwell_to_flight_ratio: Number(dwellToFlightRatio.toFixed(6)),
        dwell_to_latency_ratio: Number(dwellToLatencyRatio.toFixed(6)),
        rollover_ratio: Number(rolloverRatio.toFixed(6)),
        fluidity_index: Number(fluidityIndex.toFixed(6))
      };

      return {
        isValid: true,
        targetPhrase: target,
        totalKeys: n,
        backspaceCount: this.backspaceCount,
        capturedAt: new Date().toISOString(),
        features: features,
        // Detailed timing lists (for local evaluation and debugging only; NEVER sent to backend)
        timingLists: {
          dwellTimes: dwellTimes.map((v) => Number(v.toFixed(6))),
          flightTimes: flightTimes.map((v) => Number(v.toFixed(6))),
          keyPairTimings: keyPairTimings.map((v) => Number(v.toFixed(6)))
        }
      };
    }

    _calculateLiveWpm() {
      if (!this.startTime || this.completedPresses.length < 2) return 0;
      const elapsedSec = (performance.now() - this.startTime) / 1000.0;
      if (elapsedSec < 0.2) return 0;
      return Math.round((this.completedPresses.length / elapsedSec) * (60.0 / 5.0));
    }

    _mean(arr) {
      if (!arr || arr.length === 0) return 0.0;
      return arr.reduce((acc, v) => acc + v, 0.0) / arr.length;
    }

    _std(arr, meanVal) {
      if (!arr || arr.length <= 1) return 0.0;
      const m = meanVal !== undefined ? meanVal : this._mean(arr);
      const variance = arr.reduce((acc, v) => acc + Math.pow(v - m, 2), 0.0) / (arr.length - 1);
      return Math.sqrt(Math.max(0.0, variance));
    }

    _rmssd(arr) {
      if (!arr || arr.length <= 1) return 0.0;
      let sumSq = 0.0;
      for (let i = 0; i < arr.length - 1; i++) {
        sumSq += Math.pow(arr[i + 1] - arr[i], 2);
      }
      return Math.sqrt(sumSq / (arr.length - 1));
    }
  }

  return KeystrokeDynamicsCollector;
});
