# Trust-Aware Behavioural Adaptation (TABA)

## 1. Motivation: The Dynamic Biometric Dilemma

Keystroke dynamics change continuously over days, months, and years due to:
1. **Motor Skill Acquisition**: Users become faster and more rhythmic as a passphrase becomes muscle memory.
2. **Physiological Factors**: Hand fatigue, cold fingers, arthritis, or minor hand injuries.
3. **Environmental Context**: Switching between desktop mechanical keyboards, laptop switches, and ergonomic keyboards.

In conventional static biometric systems, this causes severe **biometric decay**: as the user's typing pattern drifts, the False Rejection Rate (FRR) climbs until the user is locked out.

However, naive online learning—automatically updating the model whenever an authentication succeeds—is catastrophically vulnerable to **Profile Poisoning Attacks** (also known as "frog-boiling" or creeping mimicry attacks). An attacker who manages to log in once (or submit a borderline sample) can gradually shift the user's profile toward the attacker's own cadence until the genuine user is locked out and the impostor is fully accepted.

ZeroAuth resolves this dilemma through **Trust-Aware Behavioural Adaptation (TABA)**.

---

## 2. Dual-Profile Architecture

TABA decouples long-term stability from short-term adaptation by maintaining two independent profiles on the client device:

```mermaid
flowchart LR
    Enrollment["15-30 Enrollment Samples"] --> Baseline["1. Immutable Baseline Profile\n- Means mu_0, Stds sigma_0\n- Tamper-evident SHA-256 hash\n- NEVER modified post-enrollment"]
    Enrollment --> Adaptive["2. Mutable Adaptive Profile\n- Means mu_t, Running Stds sigma_t\n- Incremental Version Counters\n- Updates via EMA under strict trust"]
    
    Adaptive -.->|Bounded by max 4.0 sigma| Baseline
```

### 2.1 Profile Definitions
1. **Immutable Baseline Profile (`BaselineProfile`)**:
   - Represents the user's verified ground truth at enrollment.
   - Contains feature-wise means ($\mu_0$), standard deviations ($\sigma_0$), and sample bounds.
   - Protected by an internal SHA-256 cryptographic tamper-evident signature.
   - **Strict Rule**: Read-only. Any programmatic attempt to overwrite or mutate baseline statistics raises an uncatchable `PermissionError`.
2. **Mutable Adaptive Profile (`AdaptiveProfile`)**:
   - Tracks recent, legitimate physiological shifts in cadence.
   - Contains running means ($\mu_t$), running variances, update history, and version counters.
   - Anchored mathematically to the baseline profile.

---

## 3. Drift Detection Subsystem

Every incoming sample is analyzed by the `DriftDetector` (`ml/drift_detection.py`) before any adaptation is considered:

### 3.1 Normalized Deviation (Mahalanobis Distance)
The aggregate normalized deviation $D$ across all features is computed against both profiles:
$$D = \sqrt{\frac{1}{M} \sum_{i=1}^{M} \left( \frac{x_i - \mu_i}{\sigma_i + \epsilon} \right)^2}$$
Where:
- $M = 8$ is the number of core behavioural features.
- $\epsilon = 10^{-6}$ is a numerical floor preventing division by zero.

### 3.2 Drift Classification Rules

```mermaid
stateDiagram-v2
    [*] --> EvaluateSample
    EvaluateSample --> SUSPICIOUS: D_baseline > 4.0 sigma OR max(|Z_i|) > 4.5 sigma OR D_adaptive > 3.5 sigma
    EvaluateSample --> DRIFT: 1.80 sigma < D_adaptive <= 3.50 sigma
    EvaluateSample --> NORMAL: D_adaptive <= 1.80 sigma
```

1. **`NORMAL` ($D_{\text{adaptive}} \le 1.80\sigma$)**:
   - The sample falls squarely within standard motor variance.
   - Authenticated directly without modifying profile parameters.
2. **`DRIFT` ($1.80\sigma < D_{\text{adaptive}} \le 3.50\sigma$)**:
   - Systematic, gradual motor shift observed across multiple features.
   - Plausible candidate for trust-verified adaptation.
3. **`SUSPICIOUS` ($D_{\text{adaptive}} > 3.50\sigma$ OR $D_{\text{baseline}} > 4.0\sigma$ OR $\max(|Z_i|) > 4.5\sigma$)**:
   - Abrupt, erratic deviation or single-feature spike indicative of an impostor or attack.
   - Instantly purges all buffered candidate samples.

---

## 4. The TABA Trust Policy & Anti-Poisoning Invariants

> [!IMPORTANT]
> **Cardinal Anti-Poisoning Rule**:
> Under NO circumstances is an adaptive profile updated merely because a machine learning model accepts a login. A high ML score is a NECESSARY condition for login, but an INSUFFICIENT condition for profile adaptation.

To trigger an update to the active adaptive profile, the `TrustPolicyEngine` enforces four concurrent cryptographic and behavioural gates:

```text
Adaptation Permitted <=> (Criterion 1) AND (Criterion 2) AND (Criterion 3) AND (Criterion 4)
```

1. **Cryptographic Proof of Private Key (Criterion 1)**: The user must possess the private key $x$ and successfully generate a valid Schnorr zero-knowledge proof.
2. **Multi-Factor Trusted Anchor Verification (Criterion 2)**: The user must present an out-of-band trusted factor:
   - High-entropy recovery key (`RECOVERY_KEY`), or
   - Hardware-backed FIDO2/WebAuthn authenticator (`WEBAUTHN_ASSERTION`).
3. **Quarantine Buffer Consistency (Criterion 3)**: A minimum of $K = 3$ consecutive samples must arrive in the quarantine buffer exhibiting consistent cadence ($1.8\sigma < D \le 3.5\sigma$) without any intervening suspicious anomalies.
4. **Baseline Anchor Constraint (Criterion 4)**: Even after adaptation, the new adaptive mean can never drift further than $4.0\sigma$ from the immutable baseline:
   $$\left| \mu_{\text{adaptive}, i}^{\text{new}} - \mu_{\text{baseline}, i} \right| \le 4.0 \cdot \sigma_{\text{baseline}, i}$$
   If an update would exceed this threshold, the parameter is strictly clamped at the $4.0\sigma$ boundary.

---

## 5. Mathematical Formulation of Adaptive Updates

When all trust criteria are satisfied, the profile updates using an **Exponential Moving Average (EMA)** with a conservative learning rate $\alpha$:

### 5.1 Mean Adaptation
$$\mu_{i}^{\text{new}} = (1 - \alpha) \mu_{i}^{\text{old}} + \alpha \cdot \bar{x}_{i}^{\text{buffer}}$$
Where:
- $\alpha = 0.05$ (5% adaptation weight per verified batch).
- $\bar{x}_{i}^{\text{buffer}}$ is the average of the quarantined samples.

### 5.2 Per-Update Step Limit
To eliminate sudden jumps, the maximum change in any single update step is clamped to a fraction of the feature's standard deviation:
$$\Delta \mu_{i} = \text{clamp}\left( \mu_{i}^{\text{new}} - \mu_{i}^{\text{old}}, -\Delta_{\max}, \Delta_{\max} \right)$$
$$\Delta_{\max} = 0.30 \cdot \sigma_{i}^{\text{old}}$$

### 5.3 Running Variance Maintenance
To ensure variance does not collapse toward zero over repeated identical inputs:
$$\sigma_{i}^{2, \text{new}} = (1 - \alpha) \sigma_{i}^{2, \text{old}} + \alpha \cdot (x_i - \mu_i^{\text{new}})^2$$
$$\sigma_{i}^{\text{new}} = \max\left( \sqrt{\sigma_{i}^{2, \text{new}}}, 0.20 \cdot \sigma_{\text{baseline}, i} \right)$$
The variance is lower-bounded by 20% of the baseline variance, guaranteeing that models never become over-sensitized.

---

## 6. Empirical Verification & Anti-Poisoning Benchmark

The TABA subsystem was empirically evaluated in `ml/benchmark_experiments.py` against both simulated drift and adversarial poisoning attacks:

| Benchmark Dimension | Static Authentication | Adaptive Authentication (TABA) | Improvement / Result |
| :--- | :---: | :---: | :---: |
| **Genuine Rejection Rate Under Drift (FRR)** | **100.0%** (50/50 rejected) | **0.0%** (0/50 rejected) | **100.0% FRR Reduction** |
| **Impostor Acceptance Rate (FAR)** | 0.0% (0/50 accepted) | 0.0% (0/50 accepted) | Zero security degradation |
| **Poisoning Attack Resistance** | N/A (Static) | **100.0%** (30/30 attacks repelled) | Zero poison samples committed |
| **Profile Mean Corruption** | N/A | **False** | Baseline anchor remained intact |

### 6.1 Poisoning Experiment Analysis
- **30 adversarial poisoning attempts** were executed using synthetic creeping samples designed to slowly pull the user's mean dwell time from $0.12\text{ s}$ to $0.25\text{ s}$.
- Every untrusted attempt lacking the trusted recovery factor was rejected by the `TrustPolicyEngine`.
- Candidate buffers were immediately flushed, resulting in **0 poison samples committed** to the adaptive profile.
