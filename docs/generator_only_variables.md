# Generator-Only Latent Variables & Feature Isolation Registry
### Intelligent Educational Analytics & School Recommendation System

To guarantee academic authenticity and eliminate artificial data leakage, this registry explicitly defines the boundary between **Internal Generative Constructs** (which must be discarded after data synthesis) and **Legitimate Model-Eligible Observed Features**.

---

## 1. Strictly Generator-Only Latent Variables (FORBIDDEN IN FEATURE STORE)

The variables below are used exclusively inside the generation algorithm in Phase 4 to model realistic educational covariance. **THEY MUST NEVER BE EXPORTED TO PARQUET FEATURE MATRICES OR INCLUDED AS MODEL INPUTS.**

| Latent Variable Name | Generative Role & Formula | Why It Must Remain Generator-Only |
| :--- | :--- | :--- |
| `latent_student_academic_ability` ($\theta_i$) | Static student cognitive aptitude parameter: $\theta_i \sim \mathcal{N}(0, 1)$. | In reality, innate human cognitive ability cannot be directly measured without error. If exported, ML models would simply regress on $\theta_i$, producing artificially inflated $R^2$ and trivially deterministic predictions. |
| `latent_student_effort_term1` ($\eta_{i,1}$) | Motivation and study diligence in Term 1: $\eta_{i,1} \sim \mathcal{N}(0.5\theta_i, 0.75^2)$. | Represents unobservable internal psychology. The model must learn from observable proxies (homework completion, attendance). |
| `latent_student_effort_term2` ($\eta_{i,2}$) | Motivation in Term 2: $\eta_{i,2} = 0.8\eta_{i,1} + \Delta_{\text{Shocks}}$. | Strictly future unobservable state. |
| `latent_school_quality_effect` ($\alpha_s$) | Internal institutional contribution modifier: $\alpha_s \in [-0.35, +0.55]$. | School quality in real life must be estimated via empirical Value-Added modeling. Directly feeding the generator's hidden modifier defeats the purpose of the School Value-Added module. |
| `latent_teacher_instructional_mastery` ($\tau_j$) | Pedagogical effectiveness factor: $\tau_j \sim \mathcal{N}(0, 0.3^2)$. | Teacher quality must be inferred from student growth, not injected as a ground-truth cheat feature. |
| `latent_parent_motivation_bias` ($\rho_p$) | Parental home support coefficient: $\rho_p \sim \mathcal{N}(0, 1)$. | Unobservable home environment. Only observable actions (logins, meeting attendance) are permissible. |
| `latent_risk_propensity` ($Z^*_i$) | Latent liability score used to assign binary `At_Risk` ground truth. | Direct mathematical proxy of the classification target. Banned from all input spaces. |

---

## 2. Forbidden Temporal & Target-Proxy Features (Strict Leakage Ban)

The attributes below are observable in the real world at the **end of the academic year**, but are **STRICTLY FORBIDDEN** from being used as inputs for Term 1 predictions:

1. **Target Variables:**
   - `Final_GPA_Score` is the REGRESSION TARGET. It must NEVER be used as a feature in either Regression or Classification.
   - `At_Risk` is the CLASSIFICATION TARGET. It must NEVER be used as an input feature in either model.
2. **Term 2 Operational Outcomes:**
   - `term2_gpa`, `term2_credits_passed`, `term2_failed_subjects_count`
   - `Fact_Attendance` rows where `term = 2` (`term2_attendance_rate`, `term2_present_days`)
   - `Fact_Homework` rows where `term = 2` (`term2_completion_rate`, `term2_average_score`)
   - `Fact_Behavior` rows where `term = 2` (`term2_incidents`, `term2_behavior_score`)
   - `Fact_Subject_Assessments` rows where `term = 2` (All Term 2 exam marks)
3. **End-of-Year Administrative Statuses:**
   - `promotion_status` (`'Promoted'`, `'Repeated'`, `'Graduated'`, `'Withdrawn'`)
   - `withdrawal_date` (if occurring after Term 1 cutoff)
   - `annual_class_rank`, `annual_school_rank`
   - `annual_passed` indicator
   - Current year $t$ `School_Academic_Value_Added` (Only prior-year lag $t-1$ is permissible)

---

## 3. Legitimate Model-Eligible Observed Features (Feature Store Inclusions)

The features below are legally permitted in `ml_master_feature_store.parquet`:

### Demographic & Institutional Baseline (Static at Term 1):
- `student_age_at_term1` (derived from birth date)
- `student_gender` (binary encoded)
- `home_governorate_id`, `home_area_id` (one-hot or target encoded)
- `enrolled_school_id` (for Leave-One-School-Out grouping)
- `enrolled_grade_level_id`, `enrolled_class_id`
- `school_type` (`Public` vs `Private`), `school_urban_rural` (`Urban` vs `Rural`)
- `school_capacity`, `school_establishment_year` (school age)

### Term 1 Academic Performance (Frozen at Cutoff):
- `term1_gpa` (0.0 to 100.0)
- `term1_credits_passed`, `term1_failed_subjects_count`
- `term1_stem_gpa_average`, `term1_languages_gpa_average`, `term1_social_gpa_average`
- `term1_min_subject_score`, `term1_max_subject_score`, `term1_score_variance`
- `term1_failed_core_stem_flag`

### Term 1 Behavioral & Attendance Metrics:
- `term1_attendance_rate` (0.0 to 100.0)
- `term1_unexcused_absence_ratio`
- `term1_late_days_count`
- `term1_chronic_absence_flag`
- `term1_homework_completion_rate` (0.0 to 100.0)
- `term1_homework_average_score` (0.0 to 100.0)
- `term1_disciplinary_incidents_count`, `term1_severe_incidents_count`
- `term1_behavior_score`

### Term 1 Socioeconomic & Engagement Context:
- `term1_parent_login_count`, `term1_meeting_attendance_rate`
- `term1_parent_app_engagement_index`
- `term1_tuition_balance_remaining`, `term1_financial_hardship_flag`

### Longitudinal History & Prior-Year Lag Metrics (Years $t-1, t-2$):
- `prior_year_final_gpa` (GPA from previous academic year, missing for first-year entrants)
- `historical_gpa_trend` ($\text{Term1\_GPA}_t - \text{Final\_GPA}_{t-1}$)
- `prior_year_retention_flag` (Has student ever repeated a grade historically)
- `has_transferred_schools_flag` (Binary indicator of prior school relocation)
- `school_historical_value_added_lag1` (School value added from year $t-1$)
- `teacher_effectiveness_summary_lag1` (Instructional performance from year $t-1$)
