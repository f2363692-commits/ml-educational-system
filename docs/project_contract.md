# PROJECT CHARTER & TECHNICAL CONTRACT
## Intelligent Educational Analytics & School Recommendation System

---

### 1. MISSION STATEMENT
This project establishes an enterprise-grade educational data intelligence ecosystem, combining relational data modeling, predictive machine learning, school value-added analytics, and automated decision support for students, educators, and school administrators.

---

### 2. CORE SYSTEM PARAMETERS & SCOPE
* **Student Population:** Exactly **200,000 unique students** across the entire longitudinal timeline.
* **School Network:** Exactly **20 independent schools** (autonomous institutions, not branches of a single entity).
* **Geographical Spread:** Multi-level hierarchy: Republic Level → Multiple Governorates → Diverse Urban & Rural Districts/Areas.
* **Temporal Horizon:** Exactly **20 academic years** spanning from `2006/2007` continuously through `2025/2026`.
* **Central Seed:** `RANDOM_STATE = 42` for consistent simulation and reproducibility.

---

### 3. MACHINE LEARNING TECHNICAL CONTRACTS

#### 3.1 Project 1: Academic Performance Forecasting (Regression)
* **Main Target:** `Final_GPA_Score`
* **Target Type:** Continuous real value in $[0.0, 100.0]$.
* **Prediction Cutoff:** **End of Term 1 (نهاية الفصل الدراسي الأول)**.
* **Objective:** Predict the final cumulative grade point average of the student at the end of the academic year using only observations recorded prior to or at the cutoff.
* **Mandatory Evaluation Metrics:** $R^2$, RMSE, MAE, MSE, Training Time, Inference Latency.

#### 3.2 Project 2: Early Warning & Academic Risk System (Classification)
* **Main Target:** `At_Risk`
* **Target Type:** Binary integer $\{0, 1\}$ ($0 = \text{Safe/Promoted}$, $1 = \text{At Significant Academic Risk of Failure/Retention/Withdrawal}$).
* **Prediction Cutoff:** **End of Term 1**.
* **Strict Rule:** `At_Risk` is an **outcome label** determined strictly from end-of-year results. It **must NEVER** be included as an input feature or intermediate proxy during feature engineering.
* **Mandatory Evaluation Metrics:** ROC-AUC, PR-AUC, F1-Score, Balanced Accuracy, Precision, Recall, Specificity, Brier Score, Confusion Matrix.

#### 3.3 Secondary Target Support
The underlying data architecture supports secondary downstream analytical targets:
* **Regression:** `Future_Attendance_Rate`, `Future_Homework_Score`, `Next_Year_GPA`, `Academic_Growth_Score`, `Transfer_GPA_Change`, `Transfer_Attendance_Change`.
* **Classification:** `Chronic_Absence_Risk`, `Academic_Decline_Risk`, `Homework_NonCompletion_Risk`, `Repeat_or_Withdraw_Risk`, `Transfer_Success`.

---

### 4. DATA LEAKAGE AUDIT & TEMPORAL BOUNDARY
* **Frozen Cutoff:** Midnight of the final examination day of Term 1.
* **Permitted Predictors:**
  * Term 1 quiz averages, midterm examinations, and first-term final evaluations.
  * Term 1 cumulative attendance rates, unexcused absence ratios, and punctuality logs.
  * Term 1 homework assignment completion counts and average scores.
  * Behavioral conduct scores and incidents logged in Term 1.
  * Pre-cutoff parental engagement logs and tuition payment installments.
  * Baseline student demographics (age, gender), school profile, and historical track record prior to current year.
* **Strictly Prohibited Features (Leakage Penalties):**
  * Any Term 2 grade, quiz, or final examination score.
  * Term 2 attendance, second-term absence requests, or second-term homework submissions.
  * Final annual ranks, honors list flags, end-of-year enrollment statuses, or generator latent parameters (such as synthetic `ability`).
  * Personally Identifiable Information (PII): Student names, national identity numbers, phone numbers.

---

### 5. TEMPORAL TRAIN / VALIDATION / TEST PARTITION
* **Training Set (16 Years):** `2006/2007` through `2021/2022` (~80% of historical timeline).
* **Validation Set (2 Years):** `2022/2023` through `2023/2024` (Model selection, hyperparameter tuning, probability calibration, threshold optimization).
* **Test Set (2 Years):** `2024/2025` through `2025/2026` (**Untouched Blind Evaluation**).
* **Rule:** Preprocessing transformers (`StandardScaler`, `OneHotEncoder`, `TargetEncoder`, etc.) must be fitted **exclusively on the Training partition**.

---

### 6. SCHOOL INTELLIGENCE & VALUE-ADDED METRICS
* **Anti-Bias Ranking Policy:** Schools must **never** be ranked solely on raw student GPA. A school with selective admissions of high-ability students cannot be considered superior without measuring progress.
* **Metric Formulation:** $\text{School Value-Added} = \text{Observed Student Outcome} - \text{Expected Outcome based on Prior Profile}$.
* **Multi-Tier Rankings:** Area Rank, Governorate Rank, and National Network Rank across Overall Index, Academic Outcomes, Academic Growth, Teacher Effectiveness, Student Success, Attendance, and Risk Reduction.

---

### 7. ETHICAL AI & FAIRNESS PRINCIPLES
* Rigorous bias audits across gender and geographic areas.
* Group disparity reporting: False Positive Rate (FPR), False Negative Rate (FNR), Precision, and Recall parity.
* Language standard: Use associational terminology (*"features associated with risk"*) rather than deterministic causal assertions (*"this feature caused failure"*).
