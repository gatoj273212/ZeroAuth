# ZeroAuth portfolio notes

## Resume entry

**ZeroAuth | Python, Flask, JavaScript, scikit-learn, SQLite, WebAuthn**

- Built a passwordless sign-in prototype supporting Schnorr proofs and device-verified passkeys, with local typing analysis in a browser workspace.
- Implemented overlapping 50-key assessments and an explainable risk rule combining timing changes, Random Forest, One-Class SVM and drift signals.
- Automated an Edge test covering synthetic enrollment, both sign-in methods, sustained risk and rejection of a revoked session by the server.

## Short presentation

1. **Problem** — A successful sign-in says little about who continues using an open session.
2. **Design** — Show the README diagram. The browser sends timing summaries to the local agent. The backend checks credentials and manages sessions.
3. **Demonstration** — Play the captioned walkthrough. Explain that this controlled shift is synthetic. A single high window leaves the session open.
4. **Evidence** — Show the final 401 check, chart and timing contributions. Distinguish functional testing from measured detection accuracy.
5. **Next experiment** — Measure missed handovers, false locks per hour and detection delay across multiple days and keyboards.

## Interview questions

**Why combine this with passkeys?** A passkey handles sign-in. The opt-in workspace evaluates behaviour after login. A passkey alone does not supply a local typing profile on another device.

**What does the Schnorr proof establish?** The prover knows the secret corresponding to the registered public key. The local agent decides whether to allow proof generation. The proof itself does not attest to ML execution.

**Why three windows?** It is a provisional trade-off between reacting quickly and avoiding single-window false alarms. Adjacent windows share half their input. Validation should compare several thresholds and window lengths.

**What happens if the agent goes offline?** The workspace pauses when an assessment fails. The server cannot observe local typing directly. A failed lock request is reported separately from confirmed revocation.

**What would you avoid claiming?** Production readiness, universal device support, guaranteed impostor detection or a human accuracy figure inferred from a synthetic demo.
