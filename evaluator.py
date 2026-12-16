"""Единый учёт вычислений целевой функции."""

from collections.abc import Callable, Sequence

import numpy as np


class BudgetExhausted(RuntimeError):
    """Сигнализирует об исчерпании вычислительного бюджета."""


class ObjectiveEvaluator:
    """Вычисляет функцию, проверяет ограничения и сохраняет историю лучшего."""

    def __init__(
        self,
        function: Callable[[np.ndarray], float],
        max_nfe: int,
        constraints: Sequence[Callable[[np.ndarray], float]] | None = None,
    ) -> None:
        """Создаёт счётчик обращений к функции."""
        if max_nfe < 1:
            raise ValueError("max_nfe должен быть положительным")
        self.function = function
        self.max_nfe = int(max_nfe)
        self.constraints = tuple(constraints or ())
        self.nfe = 0
        self.best_x: np.ndarray | None = None
        self.best_f = np.inf
        self.history: list[float] = []
        self.best_points: list[np.ndarray | None] = []

    @property
    def remaining(self) -> int:
        """Возвращает остаток бюджета."""
        return self.max_nfe - self.nfe

    def _is_feasible(self, x: np.ndarray) -> bool:
        """Проверяет выполнение всех ограничений вида g(x) <= 0."""
        for constraint in self.constraints:
            try:
                value = float(constraint(x))
            except (ArithmeticError, ValueError, TypeError):
                return False
            if not np.isfinite(value) or value > 0:
                return False
        return True

    def evaluate(self, x: np.ndarray) -> float:
        """Вычисляет точку и обновляет согласованную историю лучшего значения."""
        if self.remaining <= 0:
            raise BudgetExhausted("Исчерпан max_nfe")

        candidate = np.asarray(x, dtype=float).copy()
        try:
            value = float(self.function(candidate))
        except (ArithmeticError, ValueError, TypeError):
            value = np.inf

        if not np.isfinite(value) or not self._is_feasible(candidate):
            value = np.inf

        self.nfe += 1
        if value < self.best_f:
            self.best_f = value
            self.best_x = candidate
        self.history.append(float(self.best_f))
        self.best_points.append(None if self.best_x is None else self.best_x.copy())
        return value
