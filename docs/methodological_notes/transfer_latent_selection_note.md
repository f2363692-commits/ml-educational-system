# 🔬 Methodological Note: Student Transfer Latent Selection & Causal Identifiability

**Document ID:** `NOTE-2026-09-TRANSFER-01`  
**Phase Established:** Phase 4B Final Feature-Boundary Freeze  
**Target Audience:** Econometricians, Data Scientists, Causal Inference & ML Engineers  

---

## 1. Background: The Synthetic Data Generation Mechanism

During Phase 4B full production synthetic data generation, the student transfer module (`src/data/generate_enrollments.py::select_transfer_destination`) simulates realistic student sorting across schools upon transfer. 

To mimic real-world educational sorting—where higher-performing students whose families move or seek academic improvement are disproportionately admitted to selective STEM or private academies, while students struggling academically may transfer into schools with dedicated remedial programs—the frozen generator uses the student's internal latent academic ability parameter ($\theta \sim \mathcal{N}(0, 1)$) to weight destination probabilities:

$$\text{Weight}(s) \propto \text{Capacity}(s) \times \text{Distance}(s) \times f(\theta, \text{Strength}_s, \text{Reason})$$

Specifically:
- If $\text{Transfer\_Reason} = \text{"Academic\_Improvement"}$:
  - If $\theta > +0.4$: Probability weight for destinations with `STEM`, `Technology`, or `Private` governance is multiplied by $3.0\times$.
  - If $\theta < -0.4$: Probability weight for destinations with `Remedial_Growth` or `Attendance_Culture` is multiplied by $3.0\times$.
- If $\text{Transfer\_Reason} = \text{"Financial\_Reasons"}$: Probability weight for `Public` schools is multiplied by $3.5\times$ (and `Private` suppressed by $0.3\times$).

---

## 2. Strict Causal & Analytical Boundaries

Because this synthetic data reflects real-world institutional sorting, downstream researchers and analytical engineers MUST observe four methodological principles:

### A. Non-Observability of Latent Ability ($\theta$)
- The latent ability parameter $\theta$ was an **internal generative mechanism only**.
- As verified by the automated generator leakage audit (`tests/test_full_generation.py::test_production_generator_only_variable_absence`), $\theta$ is **strictly purged** from all production tables in SQLite (`educational_system.db`) and Parquet exports (`data/raw/`).
- No analytical model or feature engineering pipeline in Phase 5 or beyond has access to $\theta$.

### B. Endogenous Transfer Sorting (Unobserved Synthetic Selection)
- School transfer assignment is **non-random** ($E[\epsilon | \text{Transfer}] \neq 0$).
- Students who transfer into high-performing schools systematically carry higher unobserved baseline ability and motivation than non-transfer peers, while students transferring for remedial reasons carry lower baseline ability.
- This creates classical **omitted variable bias / selection on unobservables**.

### C. Naive Before/After Comparisons are Non-Causal
- Simple differences in means (e.g., comparing post-transfer GPAs of transferred students to non-transferred students, or naive OLS regressions of student GPA on school indicators without selection adjustment) **must NOT be described as causal school effects**.
- Any observed post-transfer test score gains confound the true institutional value-added with the pre-existing latent endowment ($\theta$) that guided destination selection.

### D. Requirements for Later Advanced Econometric Modeling
In Phase 15 (School Academic Value-Added) and Phase 17+ (Policy Evaluation & Counterfactuals):
- **Student Fixed Effects ($\alpha_i$):** Longitudinal models exploiting within-student changes over time can absorb time-invariant latent endowments ($\theta$).
- **Difference-in-Differences (DiD) / Event Studies:** Event-study specifications centered at transfer timing ($t - t^*$) must rigorously test for pre-trend differences to assess whether sorting on ability generated differential pre-transfer trajectories.
- **Matched Comparison Groups:** Propensity-score matching or entropy balancing must explicitly control for full pre-transfer academic history, attendance, and behavioral trajectories to minimize selection on observables.
- **Explicit Discussion of Residual Confounding:** All formal research and institutional evaluation reports must include an explicit methodological disclaimer discussing residual unobserved confounding arising from parental choice and non-random transfer sorting.

---

## 3. Governance Mandate

1. **Feature Engineering (Phase 5):** The transfer history flags (`is_transferred`, `transfer_count`, `transfer_reason`) are legitimate historical observable features, but destination school attributes must not be interacted with unobserved parameters.
2. **Feature Quarantine (Config):** The raw macro aggregates in `Fact_School_Year_Metrics` and `Fact_Teacher_Performance` are quarantined per `config/raw_feature_quarantine.yaml` to prevent endogenously sorted aggregates from leaking into student outcome predictors.
