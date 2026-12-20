const test = require("node:test");
const assert = require("node:assert/strict");
global.KeystrokeDynamicsCollector = require("../frontend/js/keystroke");
const {RiskHistory, TimingWindow} = require("../frontend/js/continuous_monitor");

test("50-key windows overlap by 25 and contain only numeric aggregates", () => {
  const rows = [];
  const recorder = new TimingWindow(features => rows.push(features));
  const key = {code: "KeyA"};
  for (let i=0; i<75; i++) {
    recorder.down(key, 150*i);
    recorder.up(key, 150*i+90);
    assert.equal(rows.length, i<49 ? 0 : i<74 ? 1 : 2);
  }
  assert.equal(rows[0].mean_flight_time, .06);
  assert.ok(Object.values(rows[0]).every(Number.isFinite));
  recorder.down(key, 20000);
  assert.equal(recorder.presses.length, 0);
  recorder.clear();
  recorder.up(key, 20090);
  assert.equal(recorder.presses.length, 0);
});
test("only consecutive high or critical results trigger revocation", () => {
  const h = new RiskHistory();
  for (const risk of [90,80,59,60,70]) assert.equal(h.add(risk).restrict, false);
  assert.equal(h.add(99).restrict, true);
  assert.throws(() => h.add(NaN));
});
