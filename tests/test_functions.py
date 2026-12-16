"""Проверки эталонных значений тестовых функций."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functions import BENCHMARKS


class FunctionTests(unittest.TestCase):
    """Проверяет формулы на известных глобальных минимумах."""

    def test_reference_points(self):
        """Проверяет первое эталонное решение каждой функции."""
        for benchmark in BENCHMARKS.values():
            with self.subTest(benchmark=benchmark.name):
                self.assertAlmostEqual(
                    benchmark.function(np.array(benchmark.points[0])),
                    benchmark.optimum,
                    places=5,
                )

    def test_easom_domain_matches_methodological_table(self):
        """Проверяет область Изома из таблицы тестовых функций методички."""
        self.assertEqual(BENCHMARKS["easom"].bounds, ((-100.0, 100.0), (-100.0, 100.0)))
