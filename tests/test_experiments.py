"""Проверки сериализации и сводных показателей экспериментов."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import serialize_result, summarize
from functions import BENCHMARKS


class ExperimentTests(unittest.TestCase):
    """Проверяет устойчивость CSV-представления результатов."""

    def test_summary_parses_csv_success_strings(self):
        """Проверяет расчёт доли успеха для строк True и False из CSV."""
        rows = [
            {
                "method": "de",
                "f": "0",
                "error": "0",
                "nfe": "10",
                "seconds": "0.1",
                "success": "True",
            },
            {
                "method": "de",
                "f": "1",
                "error": "1",
                "nfe": "10",
                "seconds": "0.2",
                "success": "False",
            },
        ]
        self.assertEqual(summarize(rows)["de"]["success_rate"], 50.0)

    def test_serialize_missing_solution(self):
        """Проверяет сериализацию запуска без допустимой точки."""
        result = {
            "x": None,
            "f": float("inf"),
            "nfe": 1,
            "history": [float("inf")],
            "seconds": 0.0,
            "switches": [],
            "nfe_de": 1,
            "nfe_nm": 0,
        }
        row = serialize_result(result, "de", BENCHMARKS["rastrigin"], seed=1)
        self.assertEqual(row["x1"], "")
        self.assertEqual(row["x2"], "")
