"""Проверки бюджетных и интерфейсных инвариантов."""

import sys
import unittest
from pathlib import Path

import numpy as np

from evaluator import ObjectiveEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functions import rastrigin
from optimizer import optimize


class AlgorithmTests(unittest.TestCase):
    """Проверяет существенные свойства оптимизатора."""

    def test_budget_matches_actual_calls(self):
        """Проверяет совпадение NFE с независимым счётчиком."""
        calls = [0]

        def counted(x):
            calls[0] += 1
            return float(np.sum(x**2))

        result = optimize(counted, [(-2, 2), (-2, 2)], max_nfe=137, seed=9)
        self.assertEqual(result["nfe"], calls[0])
        self.assertLessEqual(result["nfe"], 137)

    def test_reproducible_and_monotone(self):
        """Проверяет повторяемость и монотонность лучшей истории."""
        first = optimize(rastrigin, [(-5.12, 5.12)] * 2, 400, 4)
        second = optimize(rastrigin, [(-5.12, 5.12)] * 2, 400, 4)
        self.assertTrue(np.allclose(first["x"], second["x"]))
        self.assertTrue(np.all(np.diff(first["history"]) <= 0))

    def test_small_budget(self):
        """Проверяет попытку поиска при каждом положительном малом бюджете."""
        for budget in range(1, 6):
            with self.subTest(budget=budget):
                result = optimize(rastrigin, [(-5.12, 5.12)] * 2, budget, 1)
                self.assertEqual(result["nfe"], budget)
                self.assertIsNotNone(result["x"])

    def test_infeasible_points_do_not_crash(self):
        """Проверяет устойчивость учёта к полностью недопустимым точкам."""
        evaluator = ObjectiveEvaluator(
            rastrigin,
            max_nfe=2,
            constraints=[lambda point: 1.0],
        )
        evaluator.evaluate(np.array([0.0, 0.0]))
        evaluator.evaluate(np.array([1.0, 1.0]))
        self.assertIsNone(evaluator.best_x)
        self.assertTrue(np.isinf(evaluator.best_f))
        self.assertEqual(evaluator.nfe, 2)
        self.assertEqual(evaluator.best_points, [None, None])

    def test_small_budget_does_not_record_missing_nm_switch(self):
        """Проверяет отсутствие фиктивного перехода NM в DE при малом бюджете."""
        result = optimize(rastrigin, [(-5.12, 5.12)] * 2, max_nfe=1, seed=1)
        self.assertEqual(result["switches"], [])
        self.assertEqual(result["nfe"], 1)
