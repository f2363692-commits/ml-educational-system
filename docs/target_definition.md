# Ground-Truth Target Definitions & Scientific Evaluation Formulation
### Intelligent Educational Analytics & School Recommendation System

This document specifies the exact formulation, behavioral mechanisms, candidate definitions, and leakage boundaries for the two primary supervised learning targets.

---

## 1. Regression Main Target: `Final_GPA_Score`

### 1.1 Objective and Scope
- **Task:** Predict the student's cumulative, credit-weighted end-of-year grade point average:
  $$Y = \text{Final\_GPA\_Score} \in [0.0, 100.0]$$
- **Prediction Cutoff:** Midnight of the concluding day of Term 1 (`term1_end_date`).
- **Statistical Domain:** Continuous real number bounded between $0.0$ and $100.0$.
- **Population Distribution Profile:**
  - Mean ($\mu$): $\approx 74.2$
  - Standard Deviation ($\sigma$): $\approx 12.8$
  - Skewness: Moderately left-skewed (typical of educational grading distributions), with a long lower tail representing severely struggling students and a realistic ceiling below $100.0$ (scores above $98.0$ are rare, $< 0.8\%$).
  - **No Artificial Truncation Piles:** Scores are continuous without artificial mass spikes at arbitrary cutoffs like $50.0$ or $100.0$.

### 1.2 Multi-Factor Generative Model
In the data generation engine (Phase 4), `Final_GPA_Score` is generated via a longitudinal cumulative formulation combining Term 1 observable performance, Term 2 academic progression, effort shifts, teacher impact, and stochastic environmental shocks:
$$\text{Final\_GPA\_Score} = \text{Clip}_{[0, 100]}\left( 0.45 \cdot \text{Term1\_GPA} + 0.45 \cdot \text{Term2\_GPA\_Latent} + \Delta_{\text{Growth}} + \epsilon_{\text{Annual}} \right)$$
Where:
- $\text{Term2\_GPA\_Latent} = f(\theta_i, \text{Effort}_{i,2}, \text{TeacherEff}_{j}, \text{SchoolEff}_{s}, \text{AttendanceRate}_{i,2}) + \eta_i$
- $\Delta_{\text{Growth}}$ represents individual academic momentum.
- $\epsilon_{\text{Annual}} \sim \mathcal{N}(0, 3.5^2)$ ensures realistic unpredictability, preventing deterministic reconstruction from Term 1 alone ($R^2$ achievable by an optimal model from Term 1 observables will naturally sit in the realistic range of $\approx 0.70 - 0.85$, never $1.0$).

---

## 2. Classification Main Target: `At_Risk`

### 2.1 The Educational Problem Formulation
Academic risk in secondary education is not a simple linear threshold of a single test. In real-world educational institutions, a student is genuinely "At Risk" if they experience severe academic failure, are retained in grade (repetition), drop out (withdrawal), or fail multiple core prerequisite subjects requiring remedial retention.

### 2.2 Evaluation of Three Candidate Definitions

#### Candidate Definition A: Simple Score Cutoff (Baseline Rule)
- **Mathematical Definition:**
  $$\text{At\_Risk}_A = \mathbb{I}(\text{Final\_GPA\_Score} < 60.0)$$
- **Expected Positive Prevalence:** $\approx 14.5\%$
- **Advantages:** Trivially simple to interpret and compute.
- **Disadvantages:** Severely unidimensional. Fails to capture students with a passing GPA ($62$) who drop out due to economic/behavioral distress, or students who pass general subjects but fail three core STEM prerequisites resulting in official grade repetition.
- **Relationship to Final_GPA_Score:** 100% deterministic collinearity with GPA. Completely redundant with regression.

---

#### Candidate Definition B: Administrative Retention Only (Strict Bureaucratic Rule)
- **Mathematical Definition:**
  $$\text{At\_Risk}_B = \mathbb{I}(\text{promotion\_status} \in \{\text{'Repeated'}, \text{'Withdrawn'}\})$$
- **Expected Positive Prevalence:** $\approx 8.2\%$
- **Advantages:** Reflects purely legal, institutional consequences of academic failure.
- **Disadvantages:** Under-inclusive. A student who scores $50.1$ and barely escapes repetition via ministerial grace margins is in severe academic distress but would be labeled as "Safe" ($0$). Leaves the positive class relatively sparse ($8\%$), increasing class imbalance difficulty unnecessarily.
- **Relationship to Final_GPA_Score:** High correlation, but ignores near-failing students.

---

#### Candidate Definition C: Composite Multi-Dimensional Outcome (Recommended Standard)
- **Mathematical Definition:**
  A student is labeled $\text{At\_Risk} = 1$ if and only if ANY of the following end-of-year institutional or academic crisis conditions materialize:
  $$\text{At\_Risk}_C = \mathbb{I}\left( (\text{Final\_GPA\_Score} < 55.0) \lor (\text{promotion\_status} \in \{\text{'Repeated'}, \text{'Withdrawn'}\}) \lor (\text{term2\_failed\_subjects\_count} \ge 3) \lor (\text{annual\_attendance\_rate} < 70.0 \land \text{Final\_GPA\_Score} < 65.0) \right)$$
- **Expected Positive Prevalence:** **$\approx 13.5\%$** (Range: $11.0\% - 16.0\%$)
- **Advantages:**
  1. **Comprehensive Educational Validity:** Encompasses severe grade failure, formal repetition, mid/post-year dropout, core subject failure accumulation, and chronic truancy-induced failure.
  2. **Imperfect Determinism:** Cannot be reconstructed by simply checking if $\text{Final\_GPA\_Score} < X$. Some students with GPA $58$ are At-Risk due to 3 failed core subjects; some with GPA $54$ are At-Risk directly; some with chronic truancy and borderline GPA are captured.
  3. **Optimal Class Imbalance Ratio:** $\approx 13.5\%$ positive class mirrors real-world early warning indicators in developing educational systems, providing an authentic benchmark for imbalanced learning strategies (Class Weighting, PR-AUC, Threshold Optimization, Cost-Sensitive Learning).
- **Disadvantages:** Slightly more complex definition requiring multi-table outcome verification in the generation engine.
- **Relationship to Final_GPA_Score:** Strong non-linear monotonic association ($r \approx -0.78$), but contains rich distinct variance from attendance crises and curriculum retention rules.

---

### 2.3 Official Selection Decision
**Recommendation: Candidate Definition C (Composite Multi-Dimensional Outcome) is OFFICIALLY SELECTED.**
- Column: `Fact_Academic_Records.at_risk`
- Grain: Student-Year
- Domain: Binary $\{0, 1\}$
- Positive Class ($1$): At-Risk (Needs intensive academic/social intervention)
- Negative Class ($0$): Safe / On Track

---

## 3. Strict Target Leakage Isolation Contract

```text
========================================================================================
PREDICTION CUTOFF: END OF TERM 1 (MIDNIGHT BEFORE TERM 2)
========================================================================================
[PERMITTED INPUT FEATURES - TERMINAL TERM 1]
 - Term 1 GPA, Term 1 Quiz/Exam scores, Term 1 Attendance Rate, Term 1 Homework Rate
 - Student Demographics (Gender, Age, Location, Initial School)
 - Prior-Year Lag Metrics (Previous Year GPA, Previous Year Growth, Previous Year Transfers)
 - Prior-Year School Context (School Value Added from year t-1, Teacher historical ratings)

----------------------------------------------------------------------------------------
[STRICTLY FORBIDDEN FROM ML MATRICES - CRITICAL LEAKAGE]
 - Final_GPA_Score (when predicting At_Risk or evaluating feature importance)
 - At_Risk label (when predicting Final_GPA_Score)
 - Term 2 GPA, Term 2 Exam marks, Term 2 failed subjects count
 - Term 2 Attendance, Term 2 Homework, Term 2 Disciplinary events
 - promotion_status ('Promoted', 'Repeated', 'Graduated', 'Withdrawn')
 - annual_class_rank, annual_school_rank
 - Generator-only latent traits (latent_ability, latent_motivation, latent_school_effect)
========================================================================================
```
