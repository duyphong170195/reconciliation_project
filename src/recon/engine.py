# src/recon/engine.py
import polars as pl
import logging
from typing import Dict

# Cấu hình logging cơ bản (có thể đưa vào utils hoặc config riêng)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ReconciliationEngine:
    """
    Polars Reconciliation Engine.
    Hỗ trợ Lazy Evaluation để xử lý dữ liệu lớn (Out-of-Core).
    """
    
    @staticmethod
    def reconcile(
        df_source: pl.LazyFrame, 
        df_target: pl.LazyFrame, 
        unique_key_col: str = "invoice_id", 
        hash_col: str = "data_hash"
    ) -> Dict[str, pl.DataFrame]:
        
        logger.info("Bắt đầu tiến trình Reconciliation với Polars...")

        df_source_renamed = df_source.select([
            pl.col(unique_key_col),
            pl.exclude(unique_key_col).name.suffix("_source")
        ])
        
        df_target_renamed = df_target.select([
            pl.col(unique_key_col),
            pl.exclude(unique_key_col).name.suffix("_target")
        ])

        joined = df_source_renamed.join(
            df_target_renamed,
            on=unique_key_col,
            how="full",
            coalesce=True 
        )

        missing_in_target = joined.filter(
            pl.col(f"{hash_col}_source").is_not_null() & pl.col(f"{hash_col}_target").is_null()
        )

        missing_in_source = joined.filter(
            pl.col(f"{hash_col}_source").is_null() & pl.col(f"{hash_col}_target").is_not_null()
        )

        mismatches = joined.filter(
            pl.col(f"{hash_col}_source").is_not_null() & 
            pl.col(f"{hash_col}_target").is_not_null() & 
            (pl.col(f"{hash_col}_source") != pl.col(f"{hash_col}_target"))
        )

        res_target, res_source, res_mismatch = pl.collect_all([
            missing_in_target, 
            missing_in_source, 
            mismatches
        ])

        logger.info(
            f"Hoàn tất! Mismatches: {res_mismatch.height}, "
            f"Missing in ABC: {res_target.height}, "
            f"Missing in SAP: {res_source.height}"
        )

        return {
            "missing_in_target": res_target,
            "missing_in_source": res_source,
            "mismatches": res_mismatch
        }