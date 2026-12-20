"""
ZeroAuth Local Agent Service Runner (Stage 10)
==============================================
Main entrypoint and lifecycle orchestrator for the ZeroAuth Local Authentication Agent.
Binds strictly to 127.0.0.1 (Loopback interface) on port 5001.

Responsibilities:
1. Initializes local OS-protected secure key storage (Windows DPAPI).
2. Initializes local machine learning inference pipeline (Random Forest + One-Class SVM).
3. Initializes trust-aware behavioural adaptation subsystem (TABA).
4. Serves local REST API endpoints for browser integration.
5. Guards cryptographic proof generation with single-use behavioural authorization tickets.
"""

import argparse
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Optional, List

# Ensure project root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline
from local_agent.agent_api import create_agent_app, DEFAULT_ALLOWED_ORIGINS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [LocalAgent] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("ZeroAuthLocalAgent")


def print_banner(host: str, port: int, storage_dir: Path, allowed_origins: List[str]):
    """Prints terminal startup banner with security invariants."""
    banner = f"""
================================================================================
   ZEROAUTH LOCAL AUTHENTICATION AGENT (Stage 10)
================================================================================
  Status:           ACTIVE & SECURE
  Interface:        {host}:{port} (Loopback Only)
  Origin Filter:    {", ".join(allowed_origins)}
  Keystore:         {storage_dir} (Windows DPAPI Protected)
  ML Models:        User-Specific RF + One-Class SVM (Local Execution Only)
  Drift Subsystem:  Trust-Aware Behavioural Adaptation (TABA Active)
  Proof Gate:       Schnorr ZKP Blocked Without Valid Local Biometric Verdict
================================================================================
  Security Policy:
  - Private keys are NEVER exposed or transmitted outside this process.
  - Raw keystroke characters are NEVER accepted or stored.
  - Proof tickets are strictly single-use and expire in 60 seconds.
================================================================================
"""
    print(banner, flush=True)


def parse_arguments():
    """Parses CLI command-line arguments."""
    parser = argparse.ArgumentParser(
        description="ZeroAuth Local Python Authentication Agent (Port 5001)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind (MUST be 127.0.0.1 loopback; default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5001,
        help="Port to listen on (default: 5001)"
    )
    parser.add_argument(
        "--storage-dir",
        type=str,
        default=None,
        help="Custom root directory for key storage and models"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional local agent security token for X-Agent-Token validation"
    )
    parser.add_argument(
        "--allowed-origins",
        type=str,
        default=None,
        help="Comma-separated list of allowed browser origins"
    )
    return parser.parse_args()


def run_agent(
    host: str = "127.0.0.1",
    port: int = 5001,
    storage_dir: Optional[str] = None,
    agent_token: Optional[str] = None,
    allowed_origins: Optional[List[str]] = None
):
    """Initializes and runs the Local Authentication Agent server."""
    # Enforce loopback binding
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.error(f"FATAL: Attempted to bind to non-loopback host '{host}'. ZeroAuth Local Agent must bind strictly to 127.0.0.1.")
        sys.exit(1)

    # Resolve directories
    base_storage = Path(storage_dir) if storage_dir else _BASE_DIR / "local_agent"
    keystore_dir = base_storage / ".keystore"
    models_dir = base_storage / "models"
    profiles_dir = base_storage / "profiles"

    keystore = SecureKeyStore(storage_dir=keystore_dir)
    pipeline = LocalAuthPipeline(
        models_root=models_dir,
        profiles_root=profiles_dir,
        key_store=keystore
    )

    origins_list = list(DEFAULT_ALLOWED_ORIGINS)
    if allowed_origins:
        origins_list.extend(allowed_origins)

    app = create_agent_app(
        pipeline=pipeline,
        allowed_origins=origins_list,
        agent_token=agent_token
    )

    print_banner(host, port, keystore_dir, origins_list)
    logger.info(f"Local Agent listening on http://{host}:{port}/ ...")

    # Start Flask WSGI server
    app.run(host=host, port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    args = parse_arguments()
    origins = [o.strip() for o in args.allowed_origins.split(",")] if args.allowed_origins else None
    run_agent(
        host=args.host,
        port=args.port,
        storage_dir=args.storage_dir,
        agent_token=args.token,
        allowed_origins=origins
    )
