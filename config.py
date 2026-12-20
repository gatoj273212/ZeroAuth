"""
ZeroAuth Configuration Module
=============================
Defines centralized configurations for both the Flask verification backend
and the client-side local authentication agent, enforcing strict architectural
boundaries and privacy-preserving principles.

Architectural Rule Reminder:
- Raw keystroke events and behavioural feature vectors MUST NEVER reach the Flask backend.
- Private cryptographic keys remain strictly on the local client device.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory of ZeroAuth Project
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env file if it exists
ENV_FILE = BASE_DIR / ".env"
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE)


class BaseConfig:
    """Core application settings shared across environments."""
    PROJECT_NAME = "ZeroAuth"
    VERSION = "0.1.0"
    DEBUG = False
    TESTING = False

    # Directory Paths
    BASE_DIR = BASE_DIR
    FRONTEND_DIR = BASE_DIR / "frontend"
    BACKEND_DIR = BASE_DIR / "backend"
    LOCAL_AGENT_DIR = BASE_DIR / "local_agent"
    ML_DIR = BASE_DIR / "ml"
    MODELS_DIR = ML_DIR / "models"
    DATASET_DIR = BASE_DIR / "dataset"
    RAW_DATASET_DIR = DATASET_DIR / "raw"
    PROCESSED_DATASET_DIR = DATASET_DIR / "processed"
    COLLECTED_DATASET_DIR = DATASET_DIR / "collected"


class BackendConfig(BaseConfig):
    """
    Configuration for the Central Flask Verification Server.
    
    Responsibilities:
    - Stores user identity identifiers and public keys in SQLite.
    - Manages authentication challenges and verifies Schnorr ZK Proofs.
    - STRICT PRIVACY: Does NOT expose or accept endpoints for raw biometric data.
    """
    HOST = os.getenv("FLASK_RUN_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_RUN_PORT", 5000))
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "zeroauth-insecure-dev-key-change-in-production")
    
    # SQLite Database Configuration
    DATABASE_PATH = BASE_DIR / os.getenv("DATABASE_PATH", "backend/zeroauth.db")
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_PATH}"
    
    # Security Parameters
    CHALLENGE_EXPIRATION_SECONDS = int(os.getenv("CHALLENGE_EXPIRATION_SECONDS", 120))


class LocalAgentConfig(BaseConfig):
    """
    Configuration for the Client-Side Local Authentication Agent.
    
    Responsibilities:
    - Runs locally on the client's machine (never accessible externally).
    - Interfaces with the frontend collector via loopback.
    - Executes local Scikit-learn inference and adaptive learning.
    - Secures local private keys and generates Schnorr Zero-Knowledge Proofs.
    """
    HOST = os.getenv("LOCAL_AGENT_HOST", "127.0.0.1")
    PORT = int(os.getenv("LOCAL_AGENT_PORT", 5001))
    BACKEND_API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:5000")
    
    # Keystore configuration (Kept strictly on client device)
    KEYSTORE_PATH = BASE_DIR / os.getenv("LOCAL_KEYSTORE_PATH", "local_agent/client_keys.json")
    
    # Behavioural Trust & Adaptive Learning Parameters
    TRUST_THRESHOLD = float(os.getenv("TRUST_SCORE_THRESHOLD", 0.75))
    ADAPTIVE_BUFFER_SIZE = int(os.getenv("ADAPTIVE_BUFFER_SIZE", 50))
    ADAPTIVE_UPDATE_FREQUENCY = int(os.getenv("ADAPTIVE_UPDATE_FREQUENCY", 20))


class MLConfig:
    """
    Machine Learning Model and Feature Extraction Settings.
    Executed strictly within the client local agent.
    """
    MODEL_DIR = BaseConfig.MODELS_DIR
    OCSVM_MODEL_NAME = "ocsvm_keystroke.joblib"
    RF_MODEL_NAME = "rf_keystroke.joblib"
    
    # Anomaly Detection (One-Class SVM) Hyperparameters
    OCSVM_NU = float(os.getenv("OCSVM_NU", 0.05))
    OCSVM_GAMMA = os.getenv("OCSVM_GAMMA", "scale")
    
    # Classifier (Random Forest) Hyperparameters
    RF_N_ESTIMATORS = int(os.getenv("RF_N_ESTIMATORS", 100))
    RF_RANDOM_STATE = 42
    
    # Feature Engineering Window
    KEYSTROKE_WINDOW_SIZE = 10  # Minimum consecutive keystrokes for trust evaluation


class CryptoConfig:
    """
    Cryptographic Protocol Configurations.
    Defines parameters for Schnorr Zero-Knowledge Proof and SHA-256.
    """
    HASH_ALGORITHM = os.getenv("HASH_ALGORITHM", "SHA-256")
    SECURITY_BITS = int(os.getenv("ZKP_SECURITY_BITS", 256))
    
    # Challenge nonce size in bytes
    CHALLENGE_NONCE_BYTES = 32


# Environment Dictionary Mapping
config_by_name = {
    "backend": BackendConfig,
    "local_agent": LocalAgentConfig,
    "ml": MLConfig,
    "crypto": CryptoConfig,
    "default": BaseConfig,
}
