/**
 * ZeroAuth Home Page Script (index.js)
 * Interactive typing demo and cadence preview.
 */

document.addEventListener("DOMContentLoaded", () => {
  const previewInput = document.getElementById("previewTypingInput");
  const dwellMetric = document.getElementById("metricDwell");
  const latencyMetric = document.getElementById("metricLatency");
  const speedMetric = document.getElementById("metricSpeed");
  const trustMetric = document.getElementById("metricTrust");
  const resetBtn = document.getElementById("previewResetBtn");

  if (!previewInput) return;

  const targetPhrase = "I love machine learning";
  const collector = new KeystrokeCollector({
    targetPhrase: targetPhrase,
    onProgress: (data) => {
      // Calculate live feedback from collected presses
      if (collector.completedPresses.length > 0) {
        const dwells = collector.completedPresses.map((p) => p.dwellMs);
        const meanDwell = Math.round(collector._mean(dwells));
        dwellMetric.textContent = `${meanDwell} ms`;

        // Speed in WPM
        const elapsedSec = (performance.now() - collector.startTime) / 1000.0;
        if (elapsedSec > 0.5) {
          const wpm = Math.round((collector.completedPresses.length / elapsedSec) * (60.0 / 5.0));
          speedMetric.textContent = `${wpm} WPM`;
        }

        // Latencies
        if (collector.completedPresses.length > 1) {
          const latencies = [];
          for (let i = 0; i < collector.completedPresses.length - 1; i++) {
            latencies.push(collector.completedPresses[i + 1].pressTime - collector.completedPresses[i].pressTime);
          }
          const meanLat = Math.round(collector._mean(latencies));
          latencyMetric.textContent = `${meanLat} ms`;
        }

        // Capture progress only. No identity assessment.
        if (data.correctCount > 5) {
          trustMetric.textContent = "Collecting";
          trustMetric.style.color = "var(--accent-cyan)";
        }
      }
    },
    onComplete: (result) => {
      if (result.isValid) {
        trustMetric.textContent = "Complete";
        trustMetric.style.color = "var(--accent-green-bright)";
        previewInput.style.borderColor = "var(--accent-green)";
      }
    }
  });

  collector.attach(previewInput);

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      collector.reset();
      dwellMetric.textContent = "0 ms";
      latencyMetric.textContent = "0 ms";
      speedMetric.textContent = "0 WPM";
      trustMetric.textContent = "Idle";
      trustMetric.style.color = "var(--text-muted)";
      previewInput.style.borderColor = "var(--border-subtle)";
      previewInput.focus();
    });
  }
});
