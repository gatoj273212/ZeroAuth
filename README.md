# ZeroAuth

**Who is typing after sign-in?** ZeroAuth is a local-first research prototype that checks typing rhythm in an opt-in writing workspace. Sustained changes clear the draft and request server-side session revocation.

[Watch the captioned walkthrough](docs/zeroauth-demo.webm) &middot; [Presentation](docs/presentation.html) &middot; [Dashboard](docs/overview.png) &middot; [Evaluation protocol](docs/continuous_auth.md) &middot; [Interview notes](docs/portfolio.md)

![Workspace showing a controlled synthetic change in typing rhythm](docs/workspace.png)

The walkthrough uses synthetic timings, temporary accounts and a virtual authenticator. All displayed scores come from the running pipeline. Human detection accuracy remains unmeasured.

## Run locally

Use Python 3.14 on Windows for the tested dependency set. Open PowerShell in the project directory.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
.venv\Scripts\python.exe run_demo.py
```

For a startup check that uses temporary storage and exits after probing all three services, run `start_demo.bat --check`. With dependencies installed, double-click `start_demo.bat` for later runs. The launcher opens [localhost:8080](http://localhost:8080). Keep the console open and press Ctrl+C to stop. Use the same hostname throughout. The local demo binds its three services to loopback.

1. Enroll using a new username and a test email. Type the requested sentences naturally. Choose 5, 10 or 20 samples. Keep the original tab open to retry a failed central registration.
2. Sign in using the guided sentence and the device's local profile. Use **Reset** for a fresh attempt after an inconclusive result.
3. Use **Check device support** to query the browser. Optionally select **Add passkey** on the dashboard within five minutes of login. Use a browser with WebAuthn JSON support and a device authenticator. Subsequent logins can use the username and passkey.
4. Open **Workspace** and choose **Enable monitoring**. Only the scratchpad is monitored. Write at least 50 eligible characters. Do not enter confidential information. The temporary draft is discarded on lock or exit.
5. Inspect the risk chart and timing contributions. Pause at any time. Three consecutive scores of 60 or more trigger a lock. A failed revocation request is explicitly reported. Sign in again to start a new session.

## Architecture

```mermaid
flowchart LR
  A[Browser on localhost:8080] -->|Timing summaries| B[Local agent on 127.0.0.1:5001]
  B -->|Window score or login authorization| A
  A -->|Fresh challenge and Schnorr proof or WebAuthn| C[Flask API on localhost:5000]
  C -->|HttpOnly session cookie| A
  A -->|Session reference on sustained risk| C
  C --> D[(SQLite)]
```

- **Local agent** trains Random Forest and One-Class SVM models and processes drift. Monitoring uses a read-only assessment path. It cannot mint proof tickets or train a new baseline.
- **Login** uses a local behavioural decision followed by a Schnorr proof, or an enrolled WebAuthn passkey. The Schnorr package lives in `zeroauth_crypto/` to avoid shadowing the external `cryptography` library.
- **Key storage** uses Windows DPAPI when available. New portable fallback records use AES-GCM. The fallback master file resides beside the vault, so protect the entire directory. Old records remain readable.
- **Sessions** use HttpOnly, SameSite=Strict cookies in the browser. No session token or feature vector is stored in localStorage by the new client. The agent and browser must be trusted. The server verifies a credential and enforces revocation upon receipt. It cannot independently establish who typed, that monitoring ran or that the browser submitted a lock request.

## Verification

The demo needs no benchmark dataset. For the full integration suite, run the dataset loader below to fetch the public CMU benchmark into the ignored dataset directory. Without that file, ten integration checks are skipped. Preprocessing runs in temporary storage. Push and pull request checks run offline after dependency installation. A manual Actions run also downloads the CMU data.

```powershell
.venv\Scripts\python.exe -m ml.dataset_loader
.venv\Scripts\python.exe -m pytest -q
node --test tests/monitor.test.js
.venv\Scripts\python.exe -m pip install playwright==1.66.1
.venv\Scripts\python.exe -m scripts.browser_smoke
```

Use Node 24 and Microsoft Edge for the last two suites. Stop the running demo first so the browser test can use ports 5000, 5001 and 8080. It creates an isolated test database and a virtual passkey. Set `ZEROAUTH_SCREENSHOTS=1` to refresh the screenshots. For the video, install the recorder with `python -m playwright install ffmpeg` and set `ZEROAUTH_VIDEO=1` before the browser run.

The Windows regression workflow also defines an Ubuntu container build. For the backend only, use `docker build -t zeroauth-api .` and `docker run --rm -p 127.0.0.1:5000:5000 -v zeroauth-data:/data zeroauth-api`. Run `python -m local_agent.agent` and `python -m http.server 8080 --bind 127.0.0.1 --directory frontend` on the host separately. The container uses the Flask development server for local demonstrations.

## Research scope

See [continuous assessment, API and limitations](docs/continuous_auth.md). Earlier reports such as [ML methodology](docs/ml_methodology.md), [dataset report](docs/dataset_report.md), [adaptive learning](docs/adaptive_learning.md) and [benchmark results](benchmark_results.json) describe earlier experiments. Their metrics do not measure free-text handover detection. Legacy guides and design mockups are excluded from the public snapshot.

Keep real profiles, models, private keys, databases and trial files out of Git. Inspect the full commit history for private data before publishing.
