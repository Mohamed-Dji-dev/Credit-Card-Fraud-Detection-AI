import importlib.util
import io
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from core import (
    ACTIONABLE,
    MODEL,
    build_preset,
    classify_smart_alert,
    compute_drift_report,
    load_csv,
    load_decisions,
    row_drivers,
    save_decision,
)

BUNDLE = {
    "raw_cols": ["amount_usd", "f"],
    "num_cols": ["amount_usd"],
    "bool_cols": ["f"],
    "cat_cols": [],
    "cat_options": {},
    "num_defaults": {"amount_usd": {"min": 1.0, "max": 1000.0, "median": 50.0, "q95": 400.0}},
    "target_col": "is_fraud",
    "baseline_row": {"amount_usd": 50.0, "f": 0.0},
}


class LogicTests(unittest.TestCase):
    def test_compile(self):
        for py_file in list(ROOT.glob("*.py")) + list((ROOT / "tests").glob("*.py")):
            py_compile.compile(str(py_file), doraise=True)

    def test_bad_files(self):
        for text in [
            "",
            "amount_usd\n1\n",
            "amount_usd,f\n",
            "amount_usd,f\nabc,True\n",
            "amount_usd,f\n1,maybe\n",
            "amount_usd,f,transaction_id\n1,yes,   \n",
        ]:
            with self.assertRaises(ValueError):
                load_csv(io.StringIO(text), BUNDLE)
        self.assertEqual(len(load_csv(io.StringIO("amount_usd,f,is_fraud\n1,yes,\n"), BUNDLE)), 1)

    def test_one_decision_per_transaction(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "d.csv"
            save_decision("7", "Escalated", p)
            save_decision("7", "False positive", p)
            self.assertEqual(load_decisions(p), {"7": "False positive"})

    def test_empty_decisions_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.csv"
            p.write_text("", encoding="utf-8")
            self.assertEqual(load_decisions(p), {})

    def test_drivers_are_per_row(self):
        df = pd.DataFrame({"amount_usd": np.arange(130.0), "f": 0.0})
        predict = lambda d, b: (d.amount_usd.to_numpy() - 50.0) / 1000.0
        out = row_drivers(df, predict(df, BUNDLE), BUNDLE, predict, chunk=50)
        np.testing.assert_allclose(out[:, 0], (df.amount_usd - 50.0) / 1000.0)

    def test_advice_is_limited(self):
        self.assertNotIn("customer_age", ACTIONABLE)

    def test_alert_tiers_and_preset_fallback(self):
        row = pd.Series({"amount_usd": 900.0, "f": 1.0})
        alert = classify_smart_alert(row, prob=0.92, threshold=0.5, high_value_cutoff=500.0, amount_col="amount_usd")
        self.assertEqual(alert["alert_severity"], "Critical (P1)")
        preset = build_preset(BUNDLE, "high_amount")
        self.assertEqual(preset["amount_usd"], 1000.0)

    def test_drift_flags_small_batch(self):
        bundle_with_ref = {
            **BUNDLE,
            "drift_reference": {
                "num_ref": {},
                "bool_ref": {"f": {"p0": 0.9, "p1": 0.1}},
                "cat_ref": {},
                "score_ref": {
                    "bin_edges": [-np.inf, 0.5, np.inf],
                    "ref_props": [0.9, 0.1],
                    "ref_mean": 0.1,
                    "ref_sample": [0.1] * 20,
                },
            },
        }
        df = pd.DataFrame({"amount_usd": [50.0] * 20, "f": [0.0] * 20})
        report = compute_drift_report(df, np.full(20, 0.1), bundle_with_ref)
        self.assertTrue(report["small_batch"])
        self.assertIn("under 500 rows", report["overall_status"])


@unittest.skipUnless(importlib.util.find_spec("streamlit") and MODEL.exists(), "needs streamlit and model")
class UiTests(unittest.TestCase):
    def test_reset_and_presets(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        start = app.sidebar.slider[0].value
        app.sidebar.slider[0].set_value(0.9).run()
        app.sidebar.button[0].click().run()
        self.assertAlmostEqual(app.sidebar.slider[0].value, start)
        app.sidebar.radio[0].set_value("Simulator").run()
        field = app.number_input(key="sim_customer_age")
        before = field.value
        field.set_value(99).run()
        next(b for b in app.button if b.label == "Typical").click().run()
        self.assertEqual(app.number_input(key="sim_customer_age").value, before)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
