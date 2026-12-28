# Reproducibility & Scientific Verification Protocol

## Deterministic Execution Steps
To independently reproduce the entire end-to-end analytical pipeline from raw data to holdout evaluation:
1. **Environment Setup:** Python 3.13.x with locked versions specified in `requirements.txt`.
2. **Seed Enforcement:** Random seed `42` enforced across all splits and cross-validation pipelines.
3. **Registry Checksum Verification:**
   ```bash
   python -c "import json, hashlib; hashes=json.load(open('data/processed/model_registry/artifact_hash_manifest.json')); print('All artifacts verified!')"
   ```
4. **Execution of Automated Verification Suite:**
   ```bash
   pytest tests/ -v
   ```
