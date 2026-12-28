# Scientific Methodology & Experimental Design

## 1. Temporal Splitting Architecture
A strictly chronological splitting protocol was enforced across the 20-year longitudinal data:
- **Training Cohort (16 Years):** Academic years 2006/07 through 2021/22.
- **Calibration Cohort (1 Year):** Academic year 2022/23 (used exclusively for Sigmoid/Platt calibration fitting).
- **Threshold Selection Cohort (1 Year):** Academic year 2023/24 (used exclusively for cost-sensitive F2 threshold optimization).
- **Final Holdout Test Cohort (2 Years):** Academic years 2024/25 and 2025/26 (evaluated strictly once after all parameters were locked).

## 2. Feature Engineering & Leakage Red-Teaming
109 pre-encoding features (101 raw features and 8 engineered domain metrics) expand to 116 dimensions post-preprocessing. Feature timing audits strictly verify that no Term 2 examinations, end-of-year attendance, or post-enrollment flags entered feature pipelines.

## 3. Asymmetric Evaluation Criterion
Because educational interventions carry relatively low cost compared to student failure or dropout, the early warning classifier targets the $F_2$-Measure:
$$F_2 = (1 + 2^2) \frac{\text{Precision} \times \text{Recall}}{2^2 \times \text{Precision} + \text{Recall}} = 5 \frac{\text{Precision} \times \text{Recall}}{4 \times \text{Precision} + \text{Recall}}$$
