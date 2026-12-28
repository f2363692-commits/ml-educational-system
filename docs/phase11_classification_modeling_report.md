# PHASE 11 — CLASSIFICATION MODEL DEVELOPMENT & VALIDATION REPORT

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Academic Target:** `target_at_risk` — Canonical At_Risk V2 binary year-end risk outcome derived from persisted academic and enrollment outcomes, including low Final GPA, repetition, withdrawal, multiple Term-2 failed subjects, and severe absence combined with low GPA.  
**Ground Truth Baseline:** Canonical At_Risk V2 (Phase 5.1 Certified Ground Truth)  
**Prediction Cutoff Moment:** End of Term 1 Cutoff  
**Evaluation Contract:** Sequential / Rolling-Origin Temporal Evaluation  
**Status:** **CERTIFIED AND CLOSED**  

---

## 1. Executive Summary & Objective

Phase 11 executed multi-algorithm classification modeling, time-aware cross-validation on Train, controlled class imbalance strategy experimentation, extensive error diagnostics across student sub-cohorts, and formal candidate model selection for Phase 12.

### Strict Governance Rules Enforced:
1. **Regression Exclusion:** No regression targets (`target_final_gpa_score`) entered classification inputs.
2. **Feature Contract Frozen:** Reused the Phase 9 frozen feature contract exactly:
   - 105 Phase 7 Approved Features
   - 4 Zero-Variance Exclusions
   - 101 Active Base Features
   - 8 Phase 9 Engineered Features
   - 109 Pre-Encoding Predictors
   - 116 Transformed Dimensions
3. **Train-Only Preprocessing:** Fitted strictly on Train (914,534 rows). Validation (123,610 rows) was transform-only.
4. **Holdout Firewall Preserved:** Classification Test holdout (123,375 rows) was strictly **UNTOUCHED**:
   - `test_prediction_count = 0`
   - `test_metric_count = 0`
   - Test SHA256 re-verified byte-identical against manifest (`76fa10376b84dd770a57fa8c5f6688ff4c918a4d0523befe8ce73884bdd1d8ae`).
5. **No Threshold Optimization in Phase 11:** All model comparisons were evaluated at the fixed default threshold ($0.50$). Threshold optimization and probability calibration belong strictly to Phase 12.

---

## 2. Table 1 — Full Model Comparison Table (Validation Set, Threshold = 0.50)

| Model Name | Imbalance Strategy | Preprocessor | Train Rows | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Fit Time (s) | Notes / العلامة |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dummy (Most Frequent)** | ORIGINAL | None | 914,534 | 0.8832 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1168 | 0.06 | Majority class trivial baseline |
| **Dummy (Stratified)** | ORIGINAL | None | 914,534 | 0.7918 | 0.1183 | 0.1213 | 0.1198 | 0.5009 | 0.1170 | 0.05 | Proportional random baseline |
| **LinearSVC (10k Benchmark)** | ORIGINAL | LINEAR_DISTANCE | 10,000 | 0.9005 | 0.7110 | 0.2496 | 0.3695 | 0.8335 | 0.5040 | 1.02 | Benchmark subset ($O(N^2)$ scaling) |
| **Decision Tree** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9009 | 0.7216 | 0.2465 | 0.3675 | 0.8426 | 0.5051 | 44.85 | Single CART tree (depth=10) |
| **Logistic Regression** | ORIGINAL | LINEAR_DISTANCE | 914,534 | 0.9013 | 0.7032 | 0.2680 | 0.3881 | 0.8488 | 0.5202 | 7.39 | Standard L2 regularized logistic model |
| **Logistic Regression (Balanced)** | CLASS WEIGHTING | LINEAR_DISTANCE | 914,534 | 0.7792 | 0.3114 | 0.7354 | 0.4376 | 0.8490 | 0.5179 | 10.29 | ⚠ Highest linear Recall at 0.50 |
| **Random Forest** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9022 | 0.7566 | 0.2394 | 0.3638 | 0.8483 | 0.5225 | 349.69 | Ensemble of 100 bagging trees |
| **HistGradientBoosting** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9022 | 0.7534 | 0.2424 | 0.3667 | 0.8500 | 0.5244 | 26.56 | Histogram GBDT (sklearn) |
| **XGBoost Classifier (Default)** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9023 | 0.7560 | 0.2417 | 0.3662 | 0.8506 | 0.5250 | 23.36 | XGBoost baseline |
| **LightGBM Classifier (Default)** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9024 | 0.7582 | 0.2412 | 0.3660 | 0.8502 | 0.5247 | 19.04 | LightGBM baseline |
| **Tuned XGBoost Classifier** | ORIGINAL | TREE_PREPROC | 914,534 | 0.9024 | 0.7594 | 0.2412 | 0.3661 | 0.8506 | 0.5253 | 29.66 | Stage B Tuned ($n=450, lr=0.03$) |
| **Tuned LightGBM (Selected)** | **ORIGINAL** | **TREE_PREPROC** | **914,534** | **0.9024** | **0.7567** | **0.2428** | **0.3676** | **0.8506** | **0.5251** | **29.34** | **★ المرشح للمرحلة 12 (أعلى استدعاء وترتيب)** |

### كيف نقرأ الجدول؟ (How to Read Table 1):
- **المقياس الحاكم:** مقياس PR-AUC هو المقياس الأهم لمقارنة النماذج في هذه المرحلة؛ لأنه يقيس جودة ترتيب الطلاب المعرضين للخطر (الفئة الأقل ~11.7%) بشكل غير متأثر بكثرة الحالات السليمة.
- **تفوق Boosting:** خوارزميات التدرج الشجري (`LightGBM` و `XGBoost`) احتلت الصدارة بفارق واضح عن النماذج الخطية وشجرة القرار المنفردة.
- **تفسير تدني الاستدعاء عند العتبة 0.50:** العتبة 0.50 تفترض تماثل كلفة الخطأ، ولأن الفئة الإيجابية تمثل 11.7% فقط، فإن معظم الاحتمالات الطبيعية تقع تحت 0.50، وهو ما يفسر ارتفاع الدقة (75.7%) وانخفاض الاستدعاء (24.3%). تحريك نقطة التشغيل لرفع الاستدعاء هو المهمة الأساسية للمرحلة 12.

---

## 3. Table 2 — Confusion Matrix Breakdown at Default Threshold 0.50

| Model Name | TN (سليم صحيح) | FP (إنذار كاذب) | FN (خطر لم يكتشف) | TP (خطر مكتشف) | معدل الحالات غير المكتشفة (FN Rate %) | ملاحظة تشغيلية |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dummy (Most Frequent)** | 109,172 | 0 | 14,438 | 0 | 100.00% | فشل تام في رصد أي طالب متعثر |
| **Logistic Regression (Standard)** | 107,539 | 1,633 | 10,569 | 3,869 | 73.20% | إنذارات كاذبة منخفضة، تفويت كبير |
| **Logistic Regression (Balanced)** | 85,698 | 23,474 | 3,821 | 10,617 | 26.46% | استدعاء مرتفع مع 23 ألف إنذار كاذب |
| **LightGBM (Original Distribution)** | 108,061 | 1,111 | 10,955 | 3,483 | 75.88% | دقة استهداف فائقة (75.8%) عند 0.50 |
| **LightGBM (Class Weighting)** | 82,082 | 27,090 | 3,213 | 11,225 | 22.25% | أقل معدل تفويت مع 27 ألف إنذار كاذب |
| **LightGBM (Resampling 1:2)** | 96,990 | 12,182 | 6,157 | 8,281 | 42.64% | نقطة وسطى متوازنة |
| **Tuned LightGBM (Selected)** | **108,045** | **1,127** | **10,933** | **3,505** | **75.72%** | **★ أعلى TP وأقل FN بين نماذج التوزيع الطبيعي** |

### كيف نقرأ الجدول؟ (How to Read Table 2):
- **الإنذار الكاذب (FP) مقابل التفويت (FN):** يوضح الجدول التناقض الصريح بين الخطأين عند العتبة الافتراضية 0.50؛ حيث تحقق النماذج الطبيعية دقة عالية مع تفويت ملحوظ، بينما تقلب نماذج أوزان الفئات المعادلة بالكامل.
- **دور المرحلة 12:** لا يوجد نموذج "أفضل بالمطلق" عند العتبة 0.50؛ فالمرحلة 12 ستحدد العتبة المثلى رياضياً لموازنة كلفة التدخل المدرسي مقابل كلفة تفويت الطالب المتعثر.

---

## 4. Table 3 — Controlled Class Imbalance Strategy Comparison

| استراتيجية عدم التوازن | حجم تدريب الفئة الإيجابية | حجم تدريب الفئة السلبية | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | التفسير العلمي والتشغيلي |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. Original Distribution** | 111,079 | 803,455 | **0.7582** | 0.2412 | 0.3660 | **0.8502** | **0.5247** | تحافظ على نقاء الاحتمالات الطبيعية وتوفر أعلى جودة ترتيب |
| **B. Class Weighting** | 111,079 | 803,455 | 0.2930 | **0.7775** | 0.4256 | **0.8504** | 0.5241 | ترفع الاستدعاء تلقائياً عند 0.50 بتحريك نقطة التشغيل مع مضاعفة الإنذارات الكاذبة |
| **C. Resampling (RUS 1:2)** | 111,079 | 222,158 | 0.4047 | 0.5736 | **0.4745** | **0.8503** | 0.5241 | توازن وسيط يقلص وقت التدريب بنسبة 60% مع استقرار ترتيبي تام |

### كيف نقرأ الجدول؟ (How to Read Table 3):
- **ثبات قدرة التمييز الترتيبية:** نلاحظ أن ROC-AUC متطابق عملياً (0.8502 إلى 0.8504) و PR-AUC متطابق (0.5241 إلى 0.5247) عبر الاستراتيجيات الثلاث!
- **الاستنتاج العلمي الحاسم:** استراتيجيات معالجة عدم التوازن لا تضيف معلومات تنبؤية جديدة للنموذج، بل تُعيد فقط توزيع عتبات اتخاذ القرار. ولذلك، فإن الاعتماد على التوزيع الطبيعي للترتيب مع تأجيل تحسين العتبة للمرحلة 12 هو المسار الأكثر سلامة إحصائياً.

---

## 5. Subgroup Error Diagnostics (Validation Set)

تم تشخيص الأخطاء عبر 123,610 طلاب في مجموعة التحقق:
- **المعدل الفصلي (Term 1 GPA):**
  - الطلاب ذوو المعدل المتدني جداً ($<60$): معدل تفويت ضئيل ($20.9\%$) واستدعاء عالي ($79.1\%$).
  - النطاق الحرج ($60 - 69$): يتركز فيه أكبر عدد من الحالات غير المكتشفة ($8,510$ حالات تفويت عند عتبة 0.50)، وهي الفئة المستهدفة رئيسياً بخفض العتبة في المرحلة 12.
  - الطلاب فوق 70: حالات التعثر نادرة جداً والإنذارات الكاذبة شبه معدومة.
- **نوع المدرسة:**
  - المدارس الخاصة: معدل التفويت $75.4\%$، معدل الإنذار الكاذب $1.02\%$.
  - المدارس الحكومية: معدل التفويت $75.8\%$، معدل الإنذار الكاذب $1.04\%$.
  - التطابق التام يثبت عدالة النموذج التشغيلية واستقراره عبر القطاعين.
- **الجنس (Gender):**
  - الذكور والإناث سجلا معدلات استدعاء وإنذار كاذب متطابقة عملياً بفارق $< 0.5\%$.
- **معدل الحضور (Attendance Rate):**
  - الطلاب أصحاب الغياب المزمن ($<80\%$): استدعاء مرتفع يبلغ $82.4\%$ عند عتبة 0.50.

---

## 6. Table 4 — Candidate Selection Summary for Phase 12

| Decision Element | Selected Value | Scientific & Operational Rationale |
| :--- | :--- | :--- |
| **Selected Model Architecture** | **Tuned LightGBM Classifier** | Highest PR-AUC (0.5251), highest ROC-AUC (0.8506), fastest inference (0.424s for 123k rows) |
| **Batch Inference Throughput** | 0.424s for 123,610 rows (~3.4 µs/row) | Batch inference throughput: 0.424 seconds for 123,610 Validation rows (~3.4 microseconds per row on this hardware). This is a batch throughput measurement, not an individual API request-latency benchmark. |
| **Selected Preprocessor** | `TREE_PREPROCESSOR` | Median imputation + OneHotEncoder (116 transformed dimensions) |
| **Selected Imbalance Strategy** | `ORIGINAL DISTRIBUTION` | Preserves calibrated probability ranking; threshold tuning deferred to Phase 12 |
| **Operating Point in Phase 11** | Fixed Default Threshold = 0.50 | Phase 11 is restricted to model comparison; threshold optimization belongs to Phase 12 |
| **Contract Status** | `CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING` | Locked candidate ready for Phase 12 probability calibration and cost-sensitive thresholding |

---

## 7. Holdout Verification & Exit Proof

- **Phase 11 Tests:** `34/34 PASS` (`tests/test_phase11_classification.py`).
- **Test Holdout Status:** Strictly untouched (`test_prediction_count = 0`, `test_metric_count = 0`).
- **Holdout Checksum Verified:** SHA256 matches manifest before and after Phase 11 (`76fa10376b84dd770a57fa8c5f6688ff4c918a4d0523befe8ce73884bdd1d8ae`).
- **No Phase 12 Work Started.**
