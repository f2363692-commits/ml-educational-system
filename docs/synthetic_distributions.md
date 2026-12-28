# Synthetic Variable Distributions & Generative Parameter Matrix
### Intelligent Educational Analytics & School Recommendation System
*(Updated in Phase 3.1: Expected Ranges, Reconciled Capacities, and Boundary Clipping Checks)*

---

## 1. Demographic & Entity Distributions

| Entity / Variable | Distribution Type | Parametric Formulation | Truncated Domain | Generative Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Student Gender** | Bernoulli | $P(\text{Female}) = 0.485, P(\text{Male}) = 0.515$ | $\{'M', 'F'\}$ | Reflects regional secondary educational demographics in Yemen. |
| **Student Age at Grade Entry** | Gaussian (Discretized) | $\text{Age}(G) \sim \mathcal{N}(5.5 + G, 0.65^2)$ | $[\text{Grade}+5, \text{Grade}+9]$ | Accounts for regular starters, early entrants, and delayed enrollments. |
| **Governorate Distribution** | Multinomial / Categorical | Sana'a (32%), Aden (24%), Taiz (20%), Ibb (12%), Hadhramaut (6%), Hodeidah (6%) | 6 Governorates | Proportional to population density and institutional coverage across the 20 schools. |
| **School Capacity** | Reconciled Discrete Truncated | Individual capacities assigned per school | $[2,600, 5,200]$ | **Total Network Capacity = 76,500 seats**, supporting 48,000–65,000 active students per year. |
| **School Baseline Quality ($\alpha_s$)** | Uniform Mixture Gaussian | $\alpha_s \sim 0.7\mathcal{N}(0.1, 0.25^2) + 0.3\mathcal{N}(-0.1, 0.35^2)$ | $[-0.30, +0.45]$ | Heterogeneous school environments ensuring diverse academic baselines without extreme outliers. |
| **Teacher Experience** | Right-Skewed Gamma | $\text{Exp} \sim \text{Gamma}(k=2.2, \theta=3.5)$ | $[0, 42] \text{ years}$ | Reflects realistic distribution of early-career vs veteran master teachers. |
| **Teacher Qualification** | Categorical | Bachelor (74%), Master (16%), Higher Diploma (7%), PhD (3%) | 4 Levels | Conforms to national secondary teaching accreditation patterns. |

---

## 2. Behavioral, Attendance & Engagement Distributions

| Variable | Distribution Type | Parametric Formulation | Allowable Domain | Generative Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Term 1 School Days** | Constant / Fixed | Exactly 90 days per term | $[90, 90]$ | Standard academic calendar regulation. |
| **Term 1 Present Days** | Beta-Binomial | $\text{Present} \sim \text{Binomial}(90, p_i), p_i \sim \text{Beta}(14, 2.2)$ | $[0, 90]$ | Yields realistic mean attendance rate ($\approx 86.4\%$) with realistic heavy left tail for truant students. |
| **Unexcused Absence Ratio** | Beta | $\text{Ratio} \sim \text{Beta}(1.5, 4.0)$ conditioned on total absences | $[0.0, 1.0]$ | Majority of absences are excused, but disengaged students show elevated unexcused truancy. |
| **Homework Completion Rate** | Truncated Normal | $\text{HwComp} = \text{Clip}(\mu_i + \epsilon_h, 0, 100), \epsilon_h \sim \mathcal{N}(0, 7.5^2)$ | $[0.0, 100.0]\%$ | Driven by student latent effort ($\eta_i$) and subject difficulty ($d_k$). Mean $\approx 78\%$. |
| **Homework Average Score** | Beta Scaled | $100 \cdot \text{Beta}(\alpha=6.0, \beta=2.0)$ shifted by ability | $[0.0, 100.0]$ | Mean $\approx 75.0$, reflective of regular assignment grading. |
| **Disciplinary Incidents** | Zero-Inflated Poisson | $P(0) = 0.82; \text{Pois}(\lambda=1.4)$ for non-zero | $[0, 12]$ incidents | Over $80\%$ of students have zero incidents; non-zero incidents track behavioral distress. |
| **Parent Portal Logins** | Negative Binomial | $\text{Logins} \sim \text{NegBin}(r=3, p=0.25)$ + year drift | $[0, 60]$ logins | Highly skewed: tech-engaged families check weekly; others rarely check. Positive temporal trend over 20 years. |
| **Parent Meeting Attendance** | Binomial | $\text{Attended} \sim \text{Binomial}(n=3, p=0.68)$ | $[0, 3]$ meetings | Most parents attend 2 out of 3 scheduled parent-teacher conferences. |
| **Tuition Balance Remaining** | Zero-Inflated Exponential | $P(0) = 0.65; \text{Exp}(\lambda=0.0015)$ | $[\$0, \$1200]$ | $65\%$ fully paid by cutoff; remaining $35\%$ carry partial balances with financial hardship flags. |

---

## 3. Instructional & Subject Assessment Distributions

| Variable | Distribution Type | Parametric Formulation | Allowable Domain | Generative Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Subject Difficulty Bias ($d_k$)** | Fixed Categorical Shift | Physics (+6.0), Math (+5.0), English (+3.0), Arabic (0.0), Social (-4.0), Islamic (-5.0) | $[-6.0, +6.0]$ | Captures empirical differences in course rigor across secondary curriculum. |
| **Term 1 Subject Total Score** | Multi-Factor Gaussian | $S_{ijk} = \mu_0 + 12\theta_i + 6\text{Effort}_i + 5\alpha_s + 4\tau_j - d_k + \epsilon_{ijk}$ | $[0.0, 100.0]$ | Latent ability ($\theta_i$), effort, school ($\alpha_s$), and teacher ($\tau_j$) create genuine predictive correlation. |
| **Term 1 Cumulative GPA** | Credit-Weighted Mean | $\text{GPA}_1 = \sum w_k S_{ijk} / \sum w_k$ | $[0.0, 100.0]$ | Continuous weighted average across all Term 1 subjects. Expected Mean: $70.0 - 78.0$. |
| **Term 2 Cumulative GPA** | Auto-Regressive + Shocks | $\text{GPA}_2 = 0.82 \cdot \text{GPA}_1 + 0.18 \cdot \text{Growth}_i + \mathcal{N}(0, 5.0^2)$ | $[0.0, 100.0]$ | Strong continuity with Term 1 combined with genuine second-term academic momentum/decline. |

---

## 4. Target Distributions: Statistical Expectations & Boundary Checks

> [!IMPORTANT]
> The target parameters below represent **STATISTICAL DESIGN EXPECTATIONS**, NOT rigid deterministic quotas. Data will NOT be post-hoc manipulated merely to hit an exact arbitrary number.

### 4.1 Regression Target: `Final_GPA_Score`
- **Expected Mean Range:** **$70.0 - 78.0$** (Design target: $\approx 74.2$)
- **Expected Standard Deviation Range:** **$10.0 - 16.0$** (Design target: $\approx 12.8$)
- **Distribution Shape:** Smooth, unimodal, moderately left-skewed.
- **Boundary Piling Acceptance Criteria:**
  - Percentage of records with $\text{GPA} == 0.0$: **$< 0.10\%$**
  - Percentage of records with $\text{GPA} == 100.0$: **$< 0.50\%$**
  - If boundary piling exceeds these thresholds during Pilot generation, the generative variance formula must be adjusted.

### 4.2 Classification Target: `At_Risk`
- **Definition:** Candidate Definition C (Composite Multi-Dimensional Outcome).
- **Expected Prevalence Range:** **$10.0\% - 18.0\%$** (Design target: $\approx 13.5\%$).
- **Statistical Behavior:** Represents genuine educational vulnerability (academic failure, grade retention, withdrawal, multiple failed prerequisites).
