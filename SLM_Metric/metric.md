# SLM, SLE & SLIP-Ω: Silence-Lip Metrics for Lip-Sync Videos

Author: <your name>
Date: 2023-10-27

---

## 1. Core Concepts & Common Parameters

All metrics operate on the *mouth opening* signal `o(t)` during detected silence periods.

*   **Mouth Opening (`o(t)`)**: A scalar value representing the normalized vertical distance between the upper and lower lip centers, relative to the horizontal width between lip corners.
    *   `o(t) = Euclidean_Dist(UpperLipCenter, LowerLipCenter) / Euclidean_Dist(LipLeftCorner, LipRightCorner)`
    *   Higher values indicate a more open mouth.

*   **Silence Segment**: A contiguous period in the video where the audio RMS (Root Mean Square) is below a predefined threshold (`rms_db_thresh`). Metrics are calculated either globally across all silent frames or per-segment.

*   **FPS (Frames Per Second)**: The frame rate of the video, used to convert frame-based differences to per-second rates.

*   **Tau (τ)**: The "idle-open" threshold (default: 0.20). A mouth opening `o(t) > τ` is considered "parted" or "open". Used in `P_Idle`, `SLE-PartedTimeRatio`, and `Gini_Runs`.

---

## 2. SLM (Silence-Lip Movement) Metrics - Original

These metrics quantify the *amount of lip movement* during silent periods.

### 2.1. SLM-Delta (SLM-Δ)

*   **What it does**: Measures the Root Mean Square (RMS) of the *velocity* of the mouth opening. It quantifies the overall magnitude of lip movement speed during silence. A higher value indicates more subtle lip movements.
*   **Formulation**:
    ```
    v(t) = fps * diff(o(t))  // velocity of mouth opening
    SLM-Δ = sqrt(mean(v(t)^2))
    ```
    Calculated globally over all silent frames.

### 2.2. SLMS-Beta (SLMS-β)

*   **What it does**: A composite metric designed to better align with perceptual quality. It combines velocity, acceleration, and the proportion of time the mouth is idle but slightly open.
*   **Components**:
    *   **vRMS (Velocity RMS)**: Same as SLM-Delta, but can be computed per-segment.
        ```
        v(t) = fps * diff(o(t))
        vRMS = sqrt(mean(v(t)^2))
        ```
    *   **aRMS (Acceleration RMS)**: Measures the RMS of the *acceleration* of the mouth opening. Indicates how much the lip movement speed changes.
        ```
        a(t) = (fps^2) * diff(o(t), n=2)  // second derivative
        aRMS = sqrt(mean(a(t)^2))
        ```
    *   **P_Idle (Proportion Idle)**: The proportion of silent frames where the mouth opening `o(t)` is greater than the `tau` threshold. Indicates if the lips remain slightly parted rather than completely closed.
        ```
        P_Idle = (Number of frames where o(t) > τ) / Total silent frames
        ```
*   **Formulation**:
    ```
    SLMS-β = vRMS + λ * aRMS + μ * P_Idle
    ```
    Where:
    *   `λ` (lambda) is the weight for `aRMS` (default: 0.4)
    *   `μ` (mu) is the weight for `P_Idle` (default: 0.3)
    Calculated globally over all silent frames.

---

## 3. SLE (Silence-Lip Event) Metrics - New

These metrics focus on discrete events (twitches) and state (parted vs. closed) during silence.

### 3.1. SLE-Twitch Rate

*   **What it does**: Measures the frequency of small, involuntary "twitches" or rapid opening/closing events during silence. A high rate suggests instability.
*   **Detection**: Twitches are detected as peaks in the *smoothed* mouth opening signal (`o(t)`) that meet specific criteria:
    *   `min_twitch_height`: Minimum absolute value of the peak.
    *   `min_twitch_prominence`: How much a peak stands out from its neighbors.
    *   `smoothing_window_frames`: A rolling mean window applied before peak detection to reduce noise (default: 3 frames, must be odd).
*   **Formulation**:
    ```
    Num_Twitches = Count of detected peaks in smoothed o(t)
    Silent_Duration_Sec = Total number of clean silent frames / fps
    SLE-Twitch Rate = Num_Twitches / Silent_Duration_Sec
    ```
    Calculated globally over all silent frames.

### 3.2. SLE-Parted Time Ratio

*   **What it does**: Measures the proportion of the silent period during which the lips are noticeably "parted" (i.e., `o(t) > τ`). Indicates a tendency for the lips to remain open even without speaking.
*   **Formulation**:
    ```
    SLE-Parted Time Ratio = (Number of frames where o(t) > τ) / Total number of clean silent frames
    ```
    This is identical to `P_Idle` from SLMS-Beta but is presented as a standalone SLE metric.
    Calculated globally over all silent frames.

---

## 4. SLIP-Ω (Silent-Lip Instability & Persistence Composite) - Novel

SLIP-Ω is a novel composite metric designed to provide a comprehensive score of lip instability and lack of persistence during silence. It integrates multiple facets (kinematics, event statistics, persistence morphology, temporal complexity) into a single, normalized score.

### 4.1. Core Principle

SLIP-Ω calculates several underlying "base features" for each silence segment. These features are then robustly normalized (converted to Z-scores using median and MAD from all segments), and finally combined using weights (either equal or PCA-derived) into a single score.

*   **Robust Z-score**:
    ```
    Z = (X - Median(Reference_X)) / (1.4826 * MAD(Reference_X) + epsilon)
    ```
    Where `MAD` is the Median Absolute Deviation, and `1.4826` converts MAD to be comparable to standard deviation for normal distributions. `epsilon` is a small value to prevent division by zero.
    The `Reference_X` values are collected from *all* detected silence segments across the current video or a dataset.

*   **Weights Mode (`--weights-mode`)**:
    *   `equal`: All base features contribute equally to the final score (weights sum to 1).
    *   `pca`: Weights are derived from the absolute values of the loadings of the first principal component (PC1) on the normalized feature matrix, then normalized to sum to 1. This emphasizes features that explain the most variance in the dataset.

*   **Formulation (Overall)**:
    ```
    SLIP-Ω = Sum_i (weight_i * Z_score_i)
    ```
    Calculated globally by computing the base features over all silent frames, and then applying normalization and weighting based on all segments (or the global data itself if no segments are found).

### 4.2. SLIP-Ω Base Features

These features are calculated for each silence segment (and globally for the overall SLIP-Ω score) before normalization and weighting.

#### 4.2.1. Kinematics

*   **vRMS (Velocity RMS)**: (Same as SLMS-Beta vRMS) RMS of mouth opening velocity.
    ```
    v(t) = fps * diff(o(t))
    vRMS = sqrt(mean(v(t)^2))
    ```
*   **aRMS (Acceleration RMS)**: (Same as SLMS-Beta aRMS) RMS of mouth opening acceleration.
    ```
    a(t) = (fps^2) * diff(o(t), n=2)
    aRMS = sqrt(mean(a(t)^2))
    ```
*   **jRMS (Jerk RMS)**: RMS of mouth opening jerk (third derivative). Jerk represents the rate of change of acceleration, capturing sudden, abrupt movements.
    ```
    j(t) = (fps^3) * diff(o(t), n=3)
    jRMS = sqrt(mean(j(t)^2))
    ```

#### 4.2.2. Event Statistics

*   **Twitch Rate**: (Same as SLE-Twitch Rate) Frequency of detected twitches per second.
    ```
    Twitch Rate = Num_Twitches / Silent_Duration_Sec
    ```
*   **Burstiness**: A measure of irregularity in the inter-event intervals (ISI) of detected twitches. A value close to -1 indicates highly regular, periodic events, while values near 1 indicate highly irregular, bursty events.
    ```
    ISI = diff(Twitch_Peak_Frames) / fps
    μ_ISI = mean(ISI)
    σ_ISI = std(ISI)
    Burstiness = (σ_ISI - μ_ISI) / (σ_ISI + μ_ISI)
    ```
*   **ZCR_V (Velocity Zero-Crossing Rate)**: The number of times the velocity signal `v(t)` crosses zero per second. Indicates how frequently the lips change their direction of movement.
    ```
    ZCR_V = (Count where sign(v[i]) * sign(v[i+1]) < 0) / (len(v) - 1) * fps
    ```

#### 4.2.3. Persistence Morphology

*   **P_Idle (Proportion Idle)**: (Same as SLMS-Beta P_Idle & SLE-Parted Time Ratio) Proportion of frames where `o(t) > τ`.
    ```
    P_Idle = (Number of frames where o(t) > τ) / Total clean silent frames
    ```
*   **Gini_Runs (Parted Run-Length Gini)**: Measures the inequality in the durations of consecutive periods where the mouth is "parted" (`o(t) > τ`). A higher Gini coefficient suggests that there are a few very long "parted" periods interspersed with many very short ones, indicating less consistent persistence.
    1.  Identify consecutive "runs" where `o(t) > τ`.
    2.  Calculate the duration of each run in seconds.
    3.  Compute the Gini coefficient on these run durations.
    ```
    Gini_Coefficient(x) = (N + 1 - 2 * sum_i(x_i_sorted * (N - i))) / (N * sum_i(x_i_sorted))
    (where x is sorted run lengths, N is number of runs, i is rank)
    ```

#### 4.2.4. Temporal Complexity & Spectrum

*   **SampEn (Sample Entropy)**: Quantifies the complexity and predictability of the mouth opening signal `o(t)`. Lower values suggest more regularity and predictability (e.g., repeating patterns), while higher values suggest more randomness/complexity.
    (Detailed formula for Sample Entropy is complex; typically involves counting similar patterns of length `m` and `m+1` within a tolerance `r`).
    *   `m`: embedding dimension (default: 2)
    *   `r`: tolerance (default: 0.2 * std deviation of the signal)
*   **HF_Energy (High-Frequency Velocity Energy)**: The RMS energy of the mouth opening *velocity* signal `v(t)` after it has been band-pass filtered for high frequencies (e.g., 0.5 Hz to 5.0 Hz). This aims to capture subtle, fast, tremor-like movements that might not manifest as large twitches.
    1.  Apply a Butterworth band-pass filter to `v(t)` (e.g., 4th order, 0.5-5.0 Hz).
    2.  ```
        HF_Energy = sqrt(mean(filtered_v(t)^2))
        ```
*   **TV1 (Total Variation)**: The average absolute change in mouth opening per second. It's the sum of the absolute differences between consecutive opening values, normalized by FPS. Measures the total "path length" or accumulated magnitude of change in lip position over time.
    ```
    TV1 = mean(abs(diff(o(t)))) * fps
    ```

---

## General Considerations

*   **Robustness to Missing Data**: The implementation handles `NaN` (Not a Number) values in the mouth opening signal by filtering them out before calculation. This is crucial as MediaPipe might fail to detect landmarks in some frames.
*   **Parameter Tuning**: Many parameters (e.g., `rms_db_thresh`, `tau`, `min_twitch_height`, smoothing window) can significantly influence the results. Optimal values may depend on video quality, subject characteristics, and the specific application.
*   **Silence Quality**: The accuracy of all metrics heavily relies on the quality of silence detection. False positives (speech mistaken for silence) or false negatives (silence missed) will skew results.
*   **Normalization**: SLIP-Ω relies on robust Z-score normalization. For meaningful comparison across different videos or datasets, it's ideal if the `ref_feature_matrix` (used for medians/MADs) is derived from a representative set of videos. In this script, it's calculated from the segments within the *current* video being processed. For batch processing, you might consider computing this reference matrix once from a larger corpus.