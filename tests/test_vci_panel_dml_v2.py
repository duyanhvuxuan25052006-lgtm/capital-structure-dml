import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "vci_panel_dml_v2.py"
SPEC = importlib.util.spec_from_file_location("vci_panel_dml_v2", MODULE_PATH)
V2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = V2
SPEC.loader.exec_module(V2)


class PeriodHelpersTest(unittest.TestCase):
    def test_period_index_and_quarter_end(self):
        self.assertEqual(V2.period_index("2021-Q2") - V2.period_index("2021-Q1"), 1)
        self.assertEqual(V2.quarter_end("2021-Q2"), pd.Timestamp("2021-06-30"))

    def test_exact_shift_does_not_bridge_missing_quarters(self):
        frame = pd.DataFrame(
            {
                "ticker": ["AAA", "AAA", "AAA"],
                "period_index": [V2.period_index("2020-Q1"), V2.period_index("2020-Q2"), V2.period_index("2020-Q4")],
                "value": [10.0, 20.0, 40.0],
            }
        )
        lagged = V2.exact_shift(frame, "value", 1)
        lead = V2.exact_shift(frame, "value", -1)
        self.assertTrue(np.isnan(lagged.iloc[0]))
        self.assertEqual(lagged.iloc[1], 10.0)
        self.assertTrue(np.isnan(lagged.iloc[2]))
        self.assertEqual(lead.iloc[0], 20.0)
        self.assertTrue(np.isnan(lead.iloc[1]))


class ListingWindowTest(unittest.TestCase):
    def test_event_exchange_uses_source_for_delisting_and_destination_for_move(self):
        self.assertEqual(V2.exchange_from_event("SUSP", "Last trading date on HNX"), "HNX")
        self.assertEqual(V2.exchange_from_event("MOVE", "Shares move from HNX to HOSE"), "HOSE")
        self.assertEqual(
            V2.exchange_from_event("SUSP", "Cancels shares registration on UPCoM"),
            "UPCOM",
        )
        self.assertEqual(
            V2.exchange_from_event("NLIS", "Officially registers shares on UPCOM"),
            "UPCOM",
        )

    def test_transfer_builds_separate_hnx_and_hose_windows(self):
        profile = {
            "ticker": "SHB",
            "listing_date_profile": "2009-04-20",
            "current_exchange": "HOSE",
        }
        events = [
            {
                "eventCode": "SUSP",
                "eventTitleEn": "Last trading date on HNX",
                "issueDate": "2021-10-05",
            },
            {
                "eventCode": "MOVE",
                "eventTitleEn": "Shares move from HNX to HOSE",
                "issueDate": "2021-10-11",
            },
        ]
        windows = V2.build_ticker_windows(profile, events, "2018-Q1", "2025-Q4")
        by_exchange = {row["exchange"]: row for row in windows}
        self.assertEqual(set(by_exchange), {"HNX", "HOSE"})
        self.assertEqual(by_exchange["HNX"]["listing_end"], "2021-10-05")
        self.assertEqual(by_exchange["HOSE"]["listing_start"], "2021-10-11")

    def test_external_upcom_window_is_not_added_to_hose_hnx_universe(self):
        profile = {
            "ticker": "BSR",
            "listing_date_profile": "2018-03-01",
            "current_exchange": "HOSE",
        }
        events = [
            {
                "eventCode": "NLIS",
                "eventTitleEn": "Officially starts trading on UPCoM",
                "issueDate": "2018-03-01",
            },
            {
                "eventCode": "SUSP",
                "eventTitleEn": "Cancels shares registration on UPCoM",
                "issueDate": "2025-01-07",
            },
            {
                "eventCode": "MOVE",
                "eventTitleEn": "Shifts listing from UPCoM to HOSE",
                "issueDate": "2025-01-17",
            },
        ]
        windows = V2.build_ticker_windows(profile, events, "2018-Q1", "2025-Q4")
        by_exchange = {row["exchange"]: row for row in windows}
        self.assertEqual(set(by_exchange), {"HOSE"})
        self.assertEqual(by_exchange["HOSE"]["listing_start"], "2025-01-17")


class SnapshotFallbackTest(unittest.TestCase):
    def test_local_security_master_is_a_valid_listing_fallback(self):
        broken_vnstock = types.ModuleType("vnstock")

        class BrokenListing:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("offline")

        broken_vnstock.Listing = BrokenListing
        with tempfile.TemporaryDirectory() as temp_dir:
            security_master = Path(temp_dir) / "security_master.csv"
            pd.DataFrame(
                {
                    "ticker": ["AAA"],
                    "current_exchange": ["HOSE"],
                    "product_grp_id": ["STO"],
                }
            ).to_csv(security_master, index=False)
            with (
                patch.object(V2, "SECURITY_MASTER_FILE", security_master),
                patch.dict(sys.modules, {"vnstock": broken_vnstock}),
            ):
                snapshot = V2.live_symbol_snapshot()

        self.assertEqual(snapshot.loc[0, "symbol"], "AAA")
        self.assertEqual(snapshot.loc[0, "exchange"], "HOSE")
        self.assertEqual(snapshot.loc[0, "type"], "STOCK")


class GroupSplitTest(unittest.TestCase):
    def test_legacy_folds_keep_firms_out_of_both_sides(self):
        groups = np.repeat(np.arange(15), 3)
        row_splits, cluster_splits = V2.legacy_group_splits(groups, n_folds=5, n_rep=2, seed=42)
        for rep_rows, rep_clusters in zip(row_splits, cluster_splits):
            test_rows = []
            for (train, test), (train_clusters, test_clusters) in zip(rep_rows, rep_clusters):
                self.assertTrue(set(groups[train]).isdisjoint(set(groups[test])))
                self.assertTrue(set(train_clusters[0]).isdisjoint(set(test_clusters[0])))
                test_rows.extend(test.tolist())
            self.assertEqual(sorted(test_rows), list(range(len(groups))))


if __name__ == "__main__":
    unittest.main()
