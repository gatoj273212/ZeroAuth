// Keep physical key codes only while matching down/up events in this field.
class TimingWindow {
  constructor(onSample, onProgress = () => {}) {
    this.extractor = new KeystrokeDynamicsCollector();
    this.onSample = onSample;
    this.onProgress = onProgress;
    this.total = 0;
    this.clear();
  }
  clear() {
    this.pending = new Map();
    this.presses = [];
    this.last = null;
    this.onProgress(0);
  }
  down(e, now) {
    if (e.repeat || e.isComposing || e.ctrlKey || e.altKey || e.metaKey ||
        !/^(Key[A-Z]|Digit[0-9]|Space|Period|Comma|Quote|Slash|Semicolon|Minus|Equal)$/.test(e.code)) return;
    if (this.last !== null && now - this.last > 3000) this.clear();
    this.last = now;
    this.pending.set(e.code, now);
  }
  up(e, now) {
    const start = this.pending.get(e.code);
    this.pending.delete(e.code);
    if (start === undefined || now - start < 1 || now - start > 2000) return;
    this.total++;
    this.presses.push({pressTime: start, releaseTime: now, dwellMs: now - start});
    this.onProgress(this.presses.length);
    if (this.presses.length === 50) {
      this.presses.sort((a,b) => a.pressTime - b.pressTime);
      const {features} = this.extractor.extractTimings(this.presses);
      const span = {start: this.presses[0].pressTime, end: now, keys: this.total};
      this.presses.splice(0, 25);
      this.onProgress(25);
      this.onSample(features, span);
    }
  }
}

class RiskHistory {
  constructor() { this.scores = []; }
  add(risk) {
    if (!Number.isInteger(risk) || risk < 0 || risk > 100) throw Error("Invalid risk result");
    this.scores.push(risk);
    this.scores = this.scores.slice(-24);
    const recent = this.scores.slice(-3);
    return {
      label: risk < 30 ? "Low" : risk < 60 ? "Elevated" : risk < 80 ? "High" : "Critical",
      restrict: recent.length === 3 && recent.every(value => value >= 60)
    };
  }
}
if (typeof module !== "undefined") module.exports = {TimingWindow, RiskHistory};
