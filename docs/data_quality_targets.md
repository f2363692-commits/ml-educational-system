# Data Quality Targets & Validation Benchmarks
### Intelligent Educational Analytics & School Recommendation System
*(Updated in Phase 3.1: Geographic Balancing, Capacity Invariants, and Pilot Gate)*

---

## 1. Zero-Tolerance Integrity Requirements (Absolute Hard Gates)

Any violation in this section results in immediate failure of data validation:

| Quality Dimension | Metric / Constraint | Target Value | Verification Method |
| :--- | :--- | :--- | :--- |
| **Primary Key Uniqueness** | Duplicate Primary Key count across all 23 tables | **Exactly 0 (0.00%)** | `assert df[pk].is_unique` |
| **Foreign Key Integrity** | Orphaned child rows without matching parent record | **Exactly 0 (0.00%)** | Relational `LEFT JOIN ... WHERE parent.id IS NULL` |
| **Score Domain Boundaries** | Scores outside mathematical range $[0.0, 100.0]$ | **Exactly 0 (0.00%)** | `assert (df['score'] >= 0.0) & (df['score'] <= 100.0)` |
| **Attendance Balance Identity** | $\text{Present} + \text{Excused} + \text{Unexcused} \ne \text{Days}$ | **Exactly 0 (0.00%)** | Mathematical identity check on all attendance rows |
| **Transfer Distinction** | Transferred student where $\text{from\_school\_id} == \text{to\_school\_id}$| **Exactly 0 (0.00%)** | `assert (df['from_school_id'] != df['to_school_id']).all()` |
| **Target Completeness** | Missing values in `Final_GPA_Score` or `At_Risk` | **Exactly 0 (0.00%)** | Supervised targets must be 100% complete for completed academic cycles |
| **Academic Year Count** | Total unique academic years in Dim_Academic_Years | **Exactly 20 Years** | Contractual verification (`2006/2007` to `2025/2026`) |
| **Unique Student Count** | Total unique student identities in Dim_Students | **Exactly 200,000** | Primary key count verification |
| **Independent School Count**| Total independent schools in Dim_Schools | **Exactly 20 Schools** | Geographic entity verification |
| **Area School Representation**| Minimum schools in any ranking-eligible area | **$\ge 2$ Schools** | `assert min(schools_per_area) >= 2` |
| **Gov School Representation** | Minimum schools in any governorate | **$\ge 2$ Schools** | `assert min(schools_per_gov) >= 2` |
| **Network Capacity Ceiling** | Annual active student count vs total network capacity | **$\le 76,500$ Students** | `assert annual_active <= total_network_capacity` |
| **School Capacity Ceiling** | Annual active students enrolled in school $s$ vs capacity | **$\le \text{Capacity}_s$** | `assert school_active <= school_capacity` |

---

## 2. Statistical Acceptance Ranges (Target Validation)

Values are design expectations; generation must fall within these scientifically justified bounds:

| Target / Distribution | Expected Design Point | Allowable Acceptance Range | Pilot Verification Action |
| :--- | :--- | :--- | :--- |
| **`At_Risk` Prevalence** | $\approx 13.5\%$ | **$10.0\% - 18.0\%$** | Check empirical positive class proportion in Pilot |
| **`Final_GPA_Score` Mean** | $\approx 74.2$ | **$70.0 - 78.0$** | Check empirical sample mean in Pilot |
| **`Final_GPA_Score` Std Dev** | $\approx 12.8$ | **$10.0 - 16.0$** | Check empirical sample standard deviation in Pilot |
| **Boundary Piling at 0.0** | $0.0\%$ | **$< 0.10\%$** | Count records with $\text{GPA} == 0.0$ |
| **Boundary Piling at 100.0**| $< 0.1\%$ | **$< 0.50\%$** | Count records with $\text{GPA} == 100.0$ |

---

## 3. Phase 4 Pilot Gate Validation Checklist

Before scaling the generator to the full 200,000 students, the Phase 4 Pilot ($5,000 - 10,000$ unique students) must pass the following checks:
- [ ] Schema DDL execution and table creation successful in SQLite.
- [ ] All 20 schools receive students within their individual capacities.
- [ ] Longitudinal cohorts progress cleanly across all 20 academic years.
- [ ] At_Risk prevalence falls strictly within $10.0\% - 18.0\%$.
- [ ] Final GPA distribution has no artificial boundary piles ($< 0.1\%$ at 0, $< 0.5\%$ at 100).
- [ ] Inter-year transfer logic executes without self-transfers (`from != to`).
- [ ] Controlled missingness matches target rates ($1.5\% - 5.0\%$) and mechanisms.
- [ ] Generator-only latent traits ($\theta_i, \eta_i, \alpha_s$) are completely stripped from output matrices.
- [ ] Empirical runtime and memory benchmarked: Peak RAM and storage recorded.
