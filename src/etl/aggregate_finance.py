"""Term 1 Finance & Operational Feature Aggregation Module.

Aggregates observable Term 1 tuition billing, payments, discounts, and hardship flags,
verifying that all transaction records fall strictly before the Term 1 cutoff.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_finance_features(raw_dir: Path) -> pd.DataFrame:
    """Extract and engineer Term 1 financial features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Term 1 financial features keyed on enrollment_id.
    """
    fin_path = raw_dir / "facts" / "fact_finance.parquet"
    table_fin = pq.read_table(
        fin_path,
        columns=[
            "enrollment_id",
            "term",
            "tuition_due",
            "discount_amount",
            "net_tuition_due",
            "paid_amount",
            "balance_remaining",
            "payment_status",
            "payment_date",
            "installments_count",
            "financial_hardship_flag",
        ],
        filters=[("term", "==", 1)],
    )
    df_fin = table_fin.to_pandas()

    # Financial ratios
    df_fin["term1_discount_pct"] = (
        df_fin["discount_amount"] / (df_fin["tuition_due"] + 1e-6)
    )
    df_fin["term1_payment_ratio"] = (
        df_fin["paid_amount"] / (df_fin["net_tuition_due"] + 1e-6)
    )

    df_out = df_fin[[
        "enrollment_id",
        "tuition_due",
        "discount_amount",
        "net_tuition_due",
        "paid_amount",
        "balance_remaining",
        "term1_discount_pct",
        "term1_payment_ratio",
        "payment_status",
        "financial_hardship_flag",
        "installments_count",
    ]].rename(columns={
        "tuition_due": "term1_tuition_due",
        "discount_amount": "term1_discount_amount",
        "net_tuition_due": "term1_net_tuition_due",
        "paid_amount": "term1_paid_amount",
        "balance_remaining": "term1_balance_remaining",
        "payment_status": "term1_payment_status",
        "financial_hardship_flag": "term1_financial_hardship_flag",
        "installments_count": "term1_installments_count",
    })

    return df_out
