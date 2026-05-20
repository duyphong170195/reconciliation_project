# tests/test_engine.py
import pytest
import polars as pl
import sys
import os

# Thêm thư mục 'src' vào đường dẫn hệ thống để Python có thể import module 'recon'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from recon.engine import ReconciliationEngine 

class TestReconciliationEngine:
    
    SCHEMA = {"invoice_id": pl.Utf8, "data_hash": pl.Utf8}

    @pytest.fixture
    def empty_df(self):
        """Fixture tạo LazyFrame rỗng chuẩn schema."""
        return pl.LazyFrame(schema=self.SCHEMA)

    def test_perfect_match(self):
        data = [
            {"invoice_id": "INV-001", "data_hash": "HASH_A"},
            {"invoice_id": "INV-002", "data_hash": "HASH_B"},
        ]
        df_source = pl.LazyFrame(data, schema=self.SCHEMA)
        df_target = pl.LazyFrame(data, schema=self.SCHEMA)

        report = ReconciliationEngine.reconcile(df_source, df_target)

        assert report["missing_in_target"].height == 0
        assert report["missing_in_source"].height == 0
        assert report["mismatches"].height == 0

    def test_missing_in_target(self):
        df_source = pl.LazyFrame([
            {"invoice_id": "INV-001", "data_hash": "HASH_A"},
            {"invoice_id": "INV-002", "data_hash": "HASH_B"},
        ], schema=self.SCHEMA)
        
        df_target = pl.LazyFrame([
            {"invoice_id": "INV-001", "data_hash": "HASH_A"},
        ], schema=self.SCHEMA)

        report = ReconciliationEngine.reconcile(df_source, df_target)

        assert report["missing_in_target"].height == 1
        assert report["missing_in_source"].height == 0
        assert report["mismatches"].height == 0
        
        missing_id = report["missing_in_target"].select("invoice_id").item(0, 0)
        assert missing_id == "INV-002"

    def test_mismatch_data(self):
        df_source = pl.LazyFrame([
            {"invoice_id": "INV-001", "data_hash": "HASH_A"},
        ], schema=self.SCHEMA)
        
        df_target = pl.LazyFrame([
            {"invoice_id": "INV-001", "data_hash": "HASH_DIFFERENT"},
        ], schema=self.SCHEMA)

        report = ReconciliationEngine.reconcile(df_source, df_target)

        assert report["missing_in_target"].height == 0
        assert report["missing_in_source"].height == 0
        assert report["mismatches"].height == 1
        
        mismatch_row = report["mismatches"].row(0, named=True)
        assert mismatch_row["invoice_id"] == "INV-001"
        assert mismatch_row["data_hash_source"] == "HASH_A"
        assert mismatch_row["data_hash_target"] == "HASH_DIFFERENT"
        
    def test_complex_combined_scenario(self):
        df_source = pl.LazyFrame([
            {"invoice_id": "INV-MATCH", "data_hash": "H_MATCH"},     
            {"invoice_id": "INV-MISS-T", "data_hash": "H_S_ONLY"},   
            {"invoice_id": "INV-DIFF", "data_hash": "H_SAP"},        
        ], schema=self.SCHEMA)

        df_target = pl.LazyFrame([
            {"invoice_id": "INV-MATCH", "data_hash": "H_MATCH"},     
            {"invoice_id": "INV-MISS-S", "data_hash": "H_T_ONLY"},   
            {"invoice_id": "INV-DIFF", "data_hash": "H_ABC"},        
        ], schema=self.SCHEMA)

        report = ReconciliationEngine.reconcile(df_source, df_target)

        missing_in_target_ids = report["missing_in_target"].get_column("invoice_id").to_list()
        missing_in_source_ids = report["missing_in_source"].get_column("invoice_id").to_list()
        mismatch_ids = report["mismatches"].get_column("invoice_id").to_list()

        assert missing_in_target_ids == ["INV-MISS-T"]
        assert missing_in_source_ids == ["INV-MISS-S"]
        assert mismatch_ids == ["INV-DIFF"]
        
    def test_edge_case_empty_dataframes(self, empty_df):
        report = ReconciliationEngine.reconcile(empty_df, empty_df)
        
        assert report["missing_in_target"].height == 0
        assert report["missing_in_source"].height == 0
        assert report["mismatches"].height == 0