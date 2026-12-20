# Continuous assessment and evaluation

## What the score measures

The browser measures completed physical letter, digit, space and selected punctuation keys in the scratchpad. Modifier shortcuts, composition, repeats and paste events are excluded. The first window contains 50 completed presses. Each subsequent assessment reuses 25. A gap exceeding three seconds or loss of field focus discards incomplete timing data. One minute without typing or hiding the tab pauses capture. A failed local assessment pauses the workspace. The session is checked every 15 seconds while the page runs.

The enrollment baseline contains means and standard deviations from guided samples. For each timing, compute the absolute difference from baseline divided by the larger of enrollment standard deviation and a timing floor.

| Timing | Floor |
| --- | ---: |
| Mean key hold | 15 ms |
| Key hold standard deviation | 10 ms |
| Mean press interval | 40 ms |
| Mean flight time | 40 ms |

Each timing contributes zero points within one scaled deviation, rising linearly to 20 at four deviations. Random Forest contributes up to 10 points based on its non-match score. An SVM outlier and suspicious drift each add five. The dashboard shows the actual terms of this rule, not SHAP values or a calibrated impersonation probability. The four timings are correlated. Overlapping windows are also correlated.

Scores 0-29 are low, 30-59 elevated, 60-79 high and 80-100 critical. Three successive high or critical assessments clear the draft, disable the workspace and request revocation. The earliest possible lock is after 100 eligible presses with uninterrupted typing. With insufficient typing, a takeover can remain undetected indefinitely. The browser can be closed or modified, and monitoring does not cover other applications. Login uses a separate credential check. The server does not receive the timing scores.

## API additions

| Method and route | Input | Result |
| --- | --- | --- |
| POST /local/assess | user_id and complete features dictionary on the local agent | Risk, component points, timing comparisons, RF score, SVM and drift labels |
| GET /api/dashboard | Active cookie | Account, login method, session reference and recent audit events |
| POST /api/session/restrict | Current reference and cookie | Revoked session, cleared cookie and generic audit event |
| POST /api/passkeys/register/options | Empty JSON and recent session | Account-bound WebAuthn creation options |
| POST /api/passkeys/register/finish | Request id and credential | Stored credential public key and counter |
| POST /api/passkeys/login/options | Username | WebAuthn request options |
| POST /api/passkeys/login/finish | Request id and credential | New HttpOnly session cookie |

WebAuthn uses the localhost RP and the exact frontend origin http://localhost:8080, requires user verification and consumes requests once with a 90-second expiry. Existing SQLite stores gain passkey tables and a login-method column on startup. Back up existing data before migrations. For an external deployment, configure HTTPS, origin and RP settings, cookie security, key lifecycle, passkey removal and recovery, and independent review. The current prototype targets loopback.

## Held-out evaluation protocol

1. Obtain informed consent and agree on deletion dates. A suggested study is 20-30 adults, several sessions on different days and at least two keyboards where possible. Use test accounts and non-sensitive writing prompts. Allow withdrawal.
2. Reserve different days for enrollment, calibration and final testing. Split before constructing windows. Keep each session in only one split. Freeze the model and thresholds before final testing. Include genuine-only trials, typing-speed changes, fatigue or breaks, and consensual handovers. Balance trial duration and order. Record missed detections.
3. In a new workspace open **Optional evaluation trial**, opt in, then enable monitoring. Type normally. In a handover trial press **Mark handover** once as the participant changes. This discards the unfinished timing window. Wait for the next scored window before downloading. Continue until the first lock or the pre-agreed stopping time. Save the JSON before leaving. Repeat with a new workspace per trial. Avoid pauses during timed trials. Use the same device and keyboard for both people in a handover unless deliberately testing hardware effects.
4. Put only consented held-out JSON files in an ignored directory such as `dataset/collected/trials`. The export includes relative start/end times, cumulative key counts, risk, local request latency and the optional handover marker. It excludes text, key codes, account identifiers and feature vectors. Treat these files as private. Trial data remains in the active tab through a lock only when recording was explicitly selected.
5. Run `python -m scripts.evaluate_windows dataset/collected/trials`. It reports window FAR and FRR at 60, nearest ROC operating-point EER, AUC, detected versus total handovers, median delay and keystrokes among detected handovers, observed false locks per genuine hour and median local assessment latency. Mixed windows count toward session decisions but are excluded from per-window classification. Observation is truncated at the last scored window. Do not pool synthetic and human data.
6. Report per-participant variability, misses and false alarms alongside averages. Benchmark the individual models separately on matching held-out sessions before claiming the hybrid improves them. The current tool evaluates the combined policy only.

## Validation status

The browser smoke test supplies controlled timing samples for a matching baseline and a large change. It verifies the lock path and an HTTP 401 on the protected dashboard. It does not establish natural typing accuracy. The phrase Random Forest uses generated negative examples and the models have not been calibrated on natural free text. Older enrollments with a different feature schema require a new browser enrollment under another test account.

The optional local adaptation endpoint requires an enrolled recovery secret and a recent locally verified proof generated after a successful typing decision. This local check does not assert backend acceptance. The web enrollment flow does not configure a recovery secret, so it leaves trusted updates disabled. Continuous windows never authorize profile updates.
