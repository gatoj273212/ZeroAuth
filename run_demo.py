"""
ZeroAuth Unified Demo Runner
============================
Launches and monitors all three ZeroAuth services:
1. Central Verification Backend (Flask, port 5000)
2. Local Authentication Agent (Flask daemon, port 5001)
3. Frontend Web Server (HTTP server, port 8080)

Automatically checks service health, opens the browser,
and ensures clean shutdown on exit.
"""

import os
import sys
import time
import argparse
import tempfile
import subprocess
import webbrowser
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

BASE_DIR = Path(__file__).resolve().parent

def probe_url(url: str, timeout: float = 2.0) -> bool:
    try:
        req = Request(url, headers={"User-Agent": "ZeroAuth-HealthCheck"})
        with urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except URLError:
        return False
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser(description="Run the local ZeroAuth demo.")
    parser.add_argument("--check", action="store_true", help="Check startup using isolated storage, then exit")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    python_exe = sys.executable
    print("=" * 65)
    print("      Starting ZeroAuth Multi-Tier Authentication System")
    print("=" * 65)
    print(f"Base Directory: {BASE_DIR}")
    print(f"Python Runtime: {python_exe}")
    print()

    processes = []
    env = dict(os.environ, FLASK_RUN_HOST="127.0.0.1", FLASK_RUN_PORT="5000")
    agent_args = []
    sandbox = None
    if args.check:
        sandbox = tempfile.TemporaryDirectory()
        env["DATABASE_PATH"] = str(Path(sandbox.name) / "check.db")
        agent_args = ["--storage-dir", sandbox.name]

    try:
        # 1. Central Backend (Port 5000)
        print("[1/3] Starting Central Verification Backend (Port 5000)...")
        p_backend = subprocess.Popen(
            [python_exe, "-m", "backend.app"],
            cwd=str(BASE_DIR), env=env
        )
        processes.append(("Central Backend", p_backend))

        # 2. Local Agent (Port 5001)
        print("[2/3] Starting Local Authentication Agent (Port 5001)...")
        p_agent = subprocess.Popen(
            [python_exe, "-m", "local_agent.agent", *agent_args],
            cwd=str(BASE_DIR), env=env
        )
        processes.append(("Local Agent", p_agent))

        # 3. Frontend Web Server (Port 8080)
        print("[3/3] Starting Frontend Web Server (Port 8080)...")
        p_frontend = subprocess.Popen(
            [python_exe, "-m", "http.server", "8080", "--bind", "127.0.0.1", "--directory", "frontend"],
            cwd=str(BASE_DIR), env=env
        )
        processes.append(("Frontend Server", p_frontend))

        print("\nWaiting for services to bind ports...")
        for attempt in range(1, 46):
            time.sleep(1)
            for name, proc in processes:
                if proc.poll() is not None:
                    print(f"Startup failed for {name}. Check dependencies and ports 5000, 5001 and 8080.")
                    return 1
            b_ok = probe_url("http://127.0.0.1:5000/api/benchmark-results")
            a_ok = probe_url("http://127.0.0.1:5001/local/health")
            f_ok = probe_url("http://127.0.0.1:8080/index.html")
            if b_ok and a_ok and f_ok:
                print(f"All services online after {attempt}s!")
                break
        else:
            print("Startup timed out. Check the service logs above.")
            return 1

        if args.check:
            return 0

        print()
        print("=" * 65)
        print("   ALL ZEROAUTH SERVICES ARE RUNNING!")
        print("   - Web UI:       http://localhost:8080/index.html")
        print("   - Registration: http://localhost:8080/register.html")
        print("   - Login:        http://localhost:8080/login.html")
        print("   - Dashboard:    http://localhost:8080/dashboard.html")
        print("   - Central API:  http://127.0.0.1:5000")
        print("   - Local Agent:  http://127.0.0.1:5001")
        print("=" * 65)

        print("Press Ctrl+C to stop all services.\n")

        if not args.no_browser:
            webbrowser.open("http://localhost:8080/index.html")

        # Keep alive while children run
        while True:
            for name, proc in processes:
                code = proc.poll()
                if code is not None:
                    print(f"{name} exited unexpectedly with code {code}.")
                    return 1
            time.sleep(2)

    except KeyboardInterrupt:
        print("\nStopping all ZeroAuth services...")
    finally:
        for name, proc in processes:
            if proc.poll() is None:
                print(f"Terminating {name}...")
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if sandbox:
            sandbox.cleanup()
        print("All ZeroAuth services shut down cleanly.")

if __name__ == "__main__":
    sys.exit(main())
