# ML Educational System

An educational analytics project: it predicts a student's final GPA from first-term data, flags students at risk early, and compares schools and teachers. It has a FastAPI service and a Streamlit interface in Arabic.

نظام تحليلات تعليمية يتوقع المعدل النهائي من بيانات الفصل الأول، وينبّه مبكرًا إلى الطلاب المعرّضين للتعثر.

**All data is synthetic.** It simulates 20 schools and 200,000 students over 20 years. No real students, teachers or schools are included, so the results describe the simulation, not real schools.

## Results

Measured once on a held-out test set of 123,375 rows, split by time.

| Task | Model | Result |
| --- | --- | --- |
| Final GPA (regression) | LightGBM | R² 0.878, RMSE 3.63, MAE 2.86 |
| At-risk students (classification) | LightGBM with Platt calibration, threshold 0.115 | Recall 0.783, precision 0.285, F2 0.580, ROC-AUC 0.847 |

The threshold is set low on purpose, to miss fewer students. The cost is that about 7 of 10 alerts are false.

## What is inside

| Folder | Content |
| --- | --- |
| `src/data`, `src/etl` | Synthetic data generation and the feature store |
| `src/validation` | Data quality and leakage checks |
| `src/models`, `src/evaluation` | Training, calibration, fairness and leave-one-school-out checks |
| `src/analytics` | Teacher and school value-added, transfers and SHAP |
| `src/api` | FastAPI service |
| `app` | Streamlit interface, 12 pages |
| `artifacts/models` | Trained models |
| `docs` | Methodology, model cards, data dictionary and limitations |

## Run

Use Python 3.13 and the pinned versions, because the saved models depend on them.

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --port 8000
streamlit run app/Home.py
```

The generated data and SQLite databases (about 9 GB) are not in this repository. Pages, notebooks and tests that read them need the data to be generated first with `src/data/run_generation.py`.

## Read more

[Report](docs/final_project_report.md) · [Methodology](docs/methodology.md) · [Model cards](docs/model_cards.md) · [Limitations](docs/limitations.md) · [Data dictionary](docs/data_dictionary_final.md)
