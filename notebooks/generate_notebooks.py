import json
from pathlib import Path

nb_reg = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 9 — Exploratory Data Analysis: Final GPA Regression\n",
                "\n",
                "**Project**: Intelligent Educational Analytics & School Recommendation System  \n",
                "**Dataset**: Authoritative Temporal Train Split (`data/processed/splits/regression/train.parquet`)  \n",
                "**Cohort**: 16 Academic Years (2006/2007 through 2021/2022)  \n",
                "**Scale**: 914,534 Student-Year Enrollment Records  \n",
                "**Firewall**: Strictly Train-Only (Validation and Test holdouts isolated)  \n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import sys\n",
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Add project root to path\n",
                "PROJECT_ROOT = Path('.').resolve().parent if Path('.').resolve().name == 'notebooks' else Path('.').resolve()\n",
                "if str(PROJECT_ROOT) not in sys.path:\n",
                "    sys.path.insert(0, str(PROJECT_ROOT))\n",
                "\n",
                "from src.eda.regression_eda import generate_regression_eda\n",
                "\n",
                "print('Project Root:', PROJECT_ROOT)\n"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Execute and Render Authoritative Regression EDA Figures\n",
                "\n",
                "The EDA covers:\n",
                "1. **Final GPA Target Distribution** (mean, median, standard deviation, skewness, boundary checks)\n",
                "2. **Term 1 GPA vs Final GPA Relationship** (predictive linearity, Pearson $r$, $R^2$, heteroscedasticity)\n",
                "3. **Missing Value Structure** (25 predictors with missingness, structural lag interpretations)\n",
                "4. **Temporal Stability across 16 Train Academic Years** (macro drift audit)\n",
                "5. **Domain Feature Relationships** (homework completion, attendance, behavior, disciplinary)\n",
                "6. **Curated Domain Correlation Matrix**\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "metrics = generate_regression_eda(sample_size=30000)\n",
                "print('Target Summary Statistics on Full Train (N=914,534):')\n",
                "for k, v in metrics['target_stats'].items():\n",
                "    print(f'  {k}: {v}')\n"
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

nb_clf = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 9 — Exploratory Data Analysis: At-Risk Classification\n",
                "\n",
                "**Project**: Intelligent Educational Analytics & School Recommendation System  \n",
                "**Dataset**: Authoritative Temporal Train Split (`data/processed/splits/classification/train.parquet`)  \n",
                "**Cohort**: 16 Academic Years (2006/2007 through 2021/2022)  \n",
                "**Scale**: 914,534 Student-Year Enrollment Records  \n",
                "**Firewall**: Strictly Train-Only (Validation and Test holdouts isolated)  \n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import sys\n",
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Add project root to path\n",
                "PROJECT_ROOT = Path('.').resolve().parent if Path('.').resolve().name == 'notebooks' else Path('.').resolve()\n",
                "if str(PROJECT_ROOT) not in sys.path:\n",
                "    sys.path.insert(0, str(PROJECT_ROOT))\n",
                "\n",
                "from src.eda.classification_eda import generate_classification_eda\n",
                "\n",
                "print('Project Root:', PROJECT_ROOT)\n"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Execute and Render Authoritative Classification EDA Figures\n",
                "\n",
                "The EDA covers:\n",
                "1. **Natural Class Imbalance on Train** (111,079 positives / 803,455 negatives, prevalence ~ 12.15%)\n",
                "2. **Risk Rate vs Term 1 GPA and Failed Subjects Count** (non-linear threshold effects)\n",
                "3. **Risk Rate vs Attendance Quantiles and Disciplinary Incidents**\n",
                "4. **Temporal Prevalence Stability across 16 Train Academic Years**\n",
                "5. **Contextual and Demographics Breakdowns** (grade level, sector, geography, gender)\n",
                "6. **Point-Biserial Correlations with Target At_Risk**\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "metrics = generate_classification_eda(sample_size=50000)\n",
                "print('Class Distribution on Full Train (N=914,534):')\n",
                "for k, v in metrics['class_distribution'].items():\n",
                "    print(f'  {k}: {v}')\n"
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

Path("notebooks/phase9_eda_regression.ipynb").write_text(json.dumps(nb_reg, indent=2), encoding="utf-8")
Path("notebooks/phase9_eda_classification.ipynb").write_text(json.dumps(nb_clf, indent=2), encoding="utf-8")
print("Notebooks written successfully.")
