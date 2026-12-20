/**
 * ZeroAuth API Client (api.js)
 * =============================
 * Handles unified client communication with:
 * 1. ZeroAuth Local Agent: http://127.0.0.1:5001 (Client-side ML inference & Schnorr proof generation)
 * 2. ZeroAuth Central Backend: http://localhost:5000 (Central SQLite registry & Schnorr verification)
 * 
 * Strict Privacy Guarantees:
 * - Raw keystroke text and passwords are NEVER transmitted.
 * - Private keys NEVER leave local machine memory.
 * - Timing features are sent strictly to 127.0.0.1:5001 (Local Agent), never to Flask.
 */

(function (root, factory) {
  if (typeof define === "function" && define.amd) {
    define([], factory);
  } else if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ZeroAuthAPI = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Endpoints configuration
  const LOCAL_AGENT_URL = "http://127.0.0.1:5001";
  const BACKEND_URL = globalThis.location?.hostname === "127.0.0.1" ? "http://127.0.0.1:5000" : "http://localhost:5000";

  class ZeroAuthAPIClient {
    constructor(options = {}) {
      this.localAgentUrl = options.localAgentUrl || LOCAL_AGENT_URL;
      this.backendUrl = options.backendUrl || BACKEND_URL;
      this.agentToken = options.agentToken || null;
      try {
        localStorage.removeItem("zeroauth_session_token");
        localStorage.removeItem("zeroauth_last_session");
      } catch {}
    }

    // ------------------------------------------------------------------
    // Session Token Helpers
    // ------------------------------------------------------------------
    clearSession() {
      try { sessionStorage.removeItem("zeroauth_summary"); } catch {}
      try {
        localStorage.removeItem("zeroauth_session_token");
        localStorage.removeItem("zeroauth_last_session");
      } catch (e) {}
    }

    // ------------------------------------------------------------------
    // Health & Availability Diagnostics
    // ------------------------------------------------------------------
    async checkLocalAgentHealth() {
      try {
        const resp = await fetch(`${this.localAgentUrl}/local/health`, {
          method: "GET", signal: AbortSignal.timeout(8000),
          headers: { "Content-Type": "application/json" }
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return await resp.json();
      } catch (err) {
        throw new Error(
          `Local Authentication Agent is offline or unreachable at ${this.localAgentUrl}. ` +
          `Please run: python local_agent/agent.py`
        );
      }
    }

    async checkBackendHealth() {
      try {
        // Probe challenge endpoint with OPTIONS or empty GET to verify connectivity
        const resp = await fetch(`${this.backendUrl}/api/register`, {
          method: "OPTIONS"
        });
        return true;
      } catch (err) {
        throw new Error(
          `ZeroAuth Central Backend is offline or unreachable at ${this.backendUrl}. ` +
          `Please run: python backend/app.py`
        );
      }
    }

    // ------------------------------------------------------------------
    // 1. REGISTRATION FLOW
    // ------------------------------------------------------------------

    /**
     * Step 1: Enroll user with Local Agent.
     * Trains RF & One-Class SVM models, establishes baseline profile,
     * generates Schnorr keypair, and stores private key x in Windows DPAPI.
     */
    async enrollLocalUser(username, samples, featureNames = null, recoveryKey = null) {
      const payload = {
        user_id: username,
        samples: samples,
        feature_names: featureNames,
        recovery_key: recoveryKey
      };

      const headers = { "Content-Type": "application/json" };
      if (this.agentToken) headers["X-Agent-Token"] = this.agentToken;

      let resp;
      try {
        resp = await fetch(`${this.localAgentUrl}/local/enroll`, {
          method: "POST",
          headers: headers,
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Local Agent at ${this.localAgentUrl}. Ensure local agent service is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || `Local enrollment failed (HTTP ${resp.status}).`);
      }
      return data;
    }

    /**
     * Step 2: Register public identity and Schnorr public key Y with Flask backend.
     * Private key remains strictly on the client device.
     */
    async registerUserWithBackend(username, email, publicKeyHex) {
      const payload = {
        username: username,
        email: email,
        public_key: publicKeyHex
      };

      let resp;
      try {
        resp = await fetch(`${this.backendUrl}/api/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Central Backend at ${this.backendUrl}. Ensure Flask backend is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || `Central registration failed (HTTP ${resp.status}).`);
      }
      return data;
    }

    // ------------------------------------------------------------------
    // 2. LOGIN FLOW
    // ------------------------------------------------------------------

    /**
     * Login Step 1: Request a fresh, single-use cryptographic challenge nonce from Flask.
     */
    async requestChallenge(username, sessionId = null) {
      const payload = {
        username: username,
        session_id: sessionId || crypto.randomUUID()
      };

      let resp;
      try {
        resp = await fetch(`${this.backendUrl}/api/challenge`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Central Backend at ${this.backendUrl}. Ensure Flask backend is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || `Challenge generation failed (HTTP ${resp.status}).`);
      }
      return data.challenge;
    }

    /**
     * Login Step 2: Submit live typing timing features to Local Agent for verification.
     * Local Agent executes Random Forest, One-Class SVM, and Drift Detection.
     * Returns: { decision: "GENUINE"|"SUSPICIOUS"|"REJECTED", auth_ticket, confidence_score, ... }
     */
    async verifyTypingWithLocalAgent(username, features) {
      const payload = {
        user_id: username,
        features: features
      };

      const headers = { "Content-Type": "application/json" };
      if (this.agentToken) headers["X-Agent-Token"] = this.agentToken;

      let resp;
      try {
        resp = await fetch(`${this.localAgentUrl}/local/verify`, {
          method: "POST",
          headers: headers,
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Local Agent at ${this.localAgentUrl}. Ensure local agent service is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.message || `Local verification failed (HTTP ${resp.status}).`);
      }
      return data;
    }

    /**
     * Login Step 3: Request Schnorr Proof generation from Local Agent.
     * STRICT GATING: Requires valid auth_ticket issued in Step 2.
     * Agent burns the ticket immediately to prevent replay.
     */
    async generateSchnorrProof(username, serverNonce, sessionId, authTicket) {
      if (!authTicket) {
        throw new Error("Proof generation blocked: No authorization ticket provided by behavioural verification.");
      }

      const payload = {
        user_id: username,
        server_nonce: serverNonce,
        session_id: sessionId,
        auth_ticket: authTicket
      };

      const headers = { "Content-Type": "application/json" };
      if (this.agentToken) headers["X-Agent-Token"] = this.agentToken;

      let resp;
      try {
        resp = await fetch(`${this.localAgentUrl}/local/generate-proof`, {
          method: "POST",
          headers: headers,
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Local Agent at ${this.localAgentUrl}. Ensure local agent service is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || `Proof generation failed (HTTP ${resp.status}).`);
      }
      return data.proof;
    }

    /**
     * Login Step 4: Submit Schnorr ZKP proof to Flask backend for mathematical verification.
     * Backend verifies g^s == R * Y^c (mod p) and returns an authenticated session.
     */
    async authenticateWithBackend(username, challengeId, commitmentR, responseS, sessionId) {
      const payload = {
        username: username,
        challenge_id: challengeId,
        commitment_R: commitmentR,
        response_s: responseS,
        session_id: sessionId
      };

      let resp;
      try {
        resp = await fetch(`${this.backendUrl}/api/authenticate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include", // Include HTTP-Only session cookies
          body: JSON.stringify(payload)
        });
      } catch (netErr) {
        throw new Error(
          `Cannot connect to Central Backend at ${this.backendUrl}. Ensure Flask backend is running.`
        );
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || `Cryptographic authentication failed (HTTP ${resp.status}).`);
      }

      return data;
    }

    // ------------------------------------------------------------------
    // 3. DASHBOARD & PROFILE TELEMETRY
    // ------------------------------------------------------------------

    /**
     * Fetches live authenticated dashboard state from Flask backend.
     */
    async fetchDashboardTelemetry() {
      const headers = { "Content-Type": "application/json" };
      let resp;
      try {
        resp = await fetch(`${this.backendUrl}/api/dashboard`, {
          method: "GET",
          headers: headers,
          credentials: "include", signal: AbortSignal.timeout(8000)
        });
      } catch (netErr) {
        throw new Error(`Cannot reach Backend at ${this.backendUrl}.`);
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Failed to fetch dashboard data. Session may be expired.");
      }
      return data;
    }

    /**
     * Fetches local behavioural profile metrics (baseline, adaptive version, drift) from Local Agent.
     */
    async fetchLocalProfileStatus(username) {
      let resp;
      try {
        resp = await fetch(`${this.localAgentUrl}/local/profile-status?user_id=${encodeURIComponent(username)}`, {
          method: "GET", signal: AbortSignal.timeout(8000),
          headers: { "Content-Type": "application/json" }
        });
      } catch (netErr) {
        throw new Error(`Cannot reach Local Agent at ${this.localAgentUrl}.`);
      }

      const data = await resp.json();
      if (!resp.ok || data.status !== "success") {
        throw new Error(data.message || "Failed to fetch local profile status.");
      }
      return data;
    }

    /**
     * Revokes active session on Flask backend.
     */
    async logoutBackend() {
      await this.post("/api/logout", {});
      this.clearSession();
    }

    async post(path, payload) {
      const local = path.startsWith("/local/");
      const headers = { "Content-Type": "application/json" };
      if (local && this.agentToken) headers["X-Agent-Token"] = this.agentToken;
      const response = await fetch((local ? this.localAgentUrl : this.backendUrl) + path, {
        method: "POST", credentials: local ? "omit" : "include", headers,
        signal: AbortSignal.timeout(8000), body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || "Request failed");
      return data;
    }

    /**
     * Fetches empirical evaluation benchmarks (ML metrics, TABA stats, performance latencies).
     */
    async fetchBenchmarkResults() {
      // 1. Try Backend API
      try {
        const resp = await fetch(`${this.backendUrl}/api/benchmark-results`);
        if (resp.ok) {
          const data = await resp.json();
          if (data.status === "success" && data.benchmark) {
            return data.benchmark;
          }
        }
      } catch (e) {
        // Fall through to static asset
      }

      // 2. Try Static data file in frontend
      try {
        const staticResp = await fetch("data/benchmark_results.json");
        if (staticResp.ok) {
          return await staticResp.json();
        }
      } catch (e) {
        // Fall through
      }

      return null;
    }
  }

  return new ZeroAuthAPIClient();
});
