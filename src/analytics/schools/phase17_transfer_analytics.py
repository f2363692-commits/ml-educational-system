"""Phase 17: Transfer Analytics.
Uses fact_student_transfers for flow/GPA impact analysis.
"""
import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "transfer_analytics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_transfer_analytics():
    transfers = pd.read_parquet(PROJECT_ROOT / "data" / "raw" / "facts" / "fact_student_transfers.parquet")
    
    # Simple flow count between schools
    flow_df = transfers.groupby(["from_school_id", "to_school_id"]).size().reset_index(name="transfer_count")
    out_path_flow = OUTPUT_DIR / "transfer_flow.parquet"
    flow_df.to_parquet(out_path_flow, index=False)
    
    # More advanced GPA impact could be added here
    logger.info(f"Saved: {out_path_flow} ({out_path_flow.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    compute_transfer_analytics()
