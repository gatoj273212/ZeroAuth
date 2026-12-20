# CMU Dataset & Feature Preprocessing Analysis

## 1. Benchmark Dataset Overview

ZeroAuth leverages the **CMU Keystroke Dynamics Benchmark Dataset** (`DSL-StrongPasswordData.csv`), curated by Kevin S. Killourhy and Roy A. Maxion (Carnegie Mellon University). It represents one of the most widely cited, rigorous longitudinal benchmarks for keystroke dynamics verification.

### 1.1 Dataset Structure & Methodology
- **Total Subjects**: 51 individuals (`s002` through `s057`).
- **Repetitions per Subject**: 400 total typing repetitions collected across 8 distinct sessions (50 repetitions per session).
- **Longitudinal Spacing**: Each session was recorded at least one day apart, allowing natural human motor fatigue, mood fluctuations, and temporal drift to emerge naturally.
- **Total Records**: 20,400 rows ($51 \times 400$).
- **Benchmark Passphrase**: A fixed strong password string:
  ```text
  .tie5Ro-l
  ```
  Corresponding key events:
  ```text
  period -> t -> i -> e -> five -> Shift_R -> o -> hyphen -> l -> Return
  ```

### 1.2 Raw Timing Fields
Each record in the dataset provides 31 continuous floating-point timing fields (measured in seconds):
1. **Hold Times ($H.key$)**: 10 columns representing key dwell time (duration between key press and key release).
   - `H.period`, `H.t`, `H.i`, `H.e`, `H.five`, `H.Shift.R`, `H.o`, `H.hyphen`, `H.l`, `H.Return`
2. **Key-Down to Key-Down Times ($DD.key1.key2$)**: 10 columns representing the duration between pressing key $n$ and pressing key $n+1$.
   - `DD.period.t`, `DD.t.i`, `DD.i.e`, `DD.e.five`, `DD.five.Shift.R`, `DD.Shift.R.o`, `DD.o.hyphen`, `DD.hyphen.l`, `DD.l.Return`
3. **Key-Up to Key-Down Times ($UD.key1.key2$)**: 11 columns representing flight time (duration between releasing key $n$ and pressing key $n+1$).
   - `UD.period.t`, `UD.t.i`, `UD.i.e`, `UD.e.five`, `UD.five.Shift.R`, `UD.Shift.R.o`, `UD.o.hyphen`, `UD.hyphen.l`, `UD.l.Return`

---

## 2. Benchmark Task vs. Live Application Phrase

A critical architectural distinction exists between the academic benchmark dataset and the live ZeroAuth production runtime:

| Dimension | CMU Benchmark Dataset | ZeroAuth Live Production Runtime |
| :--- | :--- | :--- |
| **Passphrase** | `.tie5Ro-l` (Fixed strong password) | `"I love machine learning"` (Free natural passphrase) |
| **Character Length** | 10 keypresses | 24 keypresses (including spaces) |
| **Typing Context** | Password field with symbol/case switching | Natural language sentence with fluid linguistic rhythm |
| **Feature Representation** | 31 fixed digraphs and hold times | 8 core macro behavioural statistics + variable digraphs |
| **Purpose** | Offline model evaluation, FAR/FRR benchmarking | Real-time browser-level continuous authentication |

> [!IMPORTANT]
> Models trained on the CMU password `.tie5Ro-l` cannot and should not authenticate live users typing `"I love machine learning"`. Instead, ZeroAuth uses the CMU dataset to rigorously benchmark and validate the mathematical properties of our ML classifiers and drift algorithms under longitudinal session separation. Live enrollment trains user-specific models directly on the live phrase.

---

## 3. Data Preprocessing & Cleaning Pipeline

The preprocessing subsystem (`ml/preprocessing.py`) executes five deterministic cleaning steps to transform raw timing telemetry into standardized feature vectors:

### 3.1 Handling Missing & Incomplete Records
- Incomplete samples (fewer key events than required for the phrase length) are rejected at ingestion.
- Missing values (`NaN` or `None`) are detected; samples with missing critical hold or flight times are dropped.

### 3.2 Negative Flight Times & Key Overlaps
In natural touch typing, fast typists frequently press a subsequent key before releasing the previous key (key rollover). In raw hardware logs, this produces a negative Up-to-Down ($UD$) interval:
$$\text{UD} = t_{\text{down}, 2} - t_{\text{up}, 1} < 0$$
- **Handling**: Negative flight times represent legitimate physiological rollover behaviour and **are retained**. They are not treated as errors or clipped to zero, preserving critical discriminatory cadence signatures.

### 3.3 Outlier Truncation & Inter-Key Hesitation Limits
- Physical hardware constraints dictate that key hold durations ($H$) cannot be negative ($\ge 0.001\text{ s}$).
- Key flight durations ($UD$) exceeding 5.0 seconds indicate external user interruption, hesitation, or window focus switching rather than genuine typing rhythm.
- Samples containing any interval exceeding 5.0 seconds are flagged as incomplete or invalid and excluded from training.

### 3.4 Longitudinal Session Separation
To evaluate generalisation across time and prevent data leakage:
- **Enrollment & Training Split**: Sessions 1, 2, 3, and 4 (the first 200 repetitions per subject).
- **Evaluation Split**: Sessions 5, 6, 7, and 8 (the remaining 200 repetitions per subject).
- Cross-session evaluation tests whether the biometric profile remains robust across weeks without overfitting to a single sitting.

---

## 4. Extracted Behavioural Features

The feature extraction subsystem (`ml/feature_extraction.py`) converts arbitrary timing sequences into an 8-dimensional macro behavioural profile:

```text
CORE_BEHAVIOURAL_FEATURES = [
    "mean_dwell_time",       # Average key press duration (seconds)
    "std_dwell_time",        # Variation in key press duration
    "mean_flight_time",      # Average inter-key release-to-press latency
    "std_flight_time",       # Variation in flight transitions
    "mean_key_pair_timing",  # Down-to-Down mean duration (digraph tempo)
    "timing_variability",    # Coefficient of variation (sigma_dwell / mu_dwell)
    "pause_duration_ratio",  # Proportion of total time spent in pauses > 150ms
    "typing_rhythm_speed"    # Keys per second throughput rate
]
```

### 4.1 Statistical Feature Formulations

1. **Mean Dwell Time**:
   $$\mu_{\text{dwell}} = \frac{1}{N} \sum_{i=1}^{N} \Delta t_{\text{dwell}, i}$$
2. **Dwell Time Dispersion**:
   $$\sigma_{\text{dwell}} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (\Delta t_{\text{dwell}, i} - \mu_{\text{dwell}})^2}$$
3. **Mean Flight Time**:
   $$\mu_{\text{flight}} = \frac{1}{N-1} \sum_{i=1}^{N-1} \Delta t_{\text{flight}, i}$$
4. **Timing Variability (Normalized Jitter)**:
   $$V = \frac{\sigma_{\text{dwell}}}{\mu_{\text{dwell}} + \epsilon}$$
5. **Pause Ratio**:
   $$P_{\text{ratio}} = \frac{\sum_{i: \Delta t_{\text{flight}, i} > 0.150} \Delta t_{\text{flight}, i}}{\sum \Delta t_{\text{total}}}$$
6. **Typing Rhythm Speed**:
   $$R_{\text{speed}} = \frac{N}{\sum_{i=1}^{N} \Delta t_{\text{dwell}, i} + \sum_{i=1}^{N-1} \max(0, \Delta t_{\text{flight}, i})}$$

These statistical representations provide robust biometric discrimination while being invariant to minor variations in phrase length.
