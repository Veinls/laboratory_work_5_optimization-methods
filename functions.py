"""Тестовые функции и их эталонные характеристики."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Benchmark:
    """Хранит функцию, область поиска и известный минимум."""

    name: str
    function: Callable[[np.ndarray], float]
    bounds: tuple[tuple[float, float], tuple[float, float]]
    optimum: float
    points: tuple[tuple[float, float], ...]


def sphere(x: np.ndarray) -> float:
    """Вычисляет функцию сферы."""
    return float(np.sum(np.asarray(x) ** 2))


def rastrigin(x: np.ndarray) -> float:
    """Вычисляет двумерную функцию Растригина."""
    x = np.asarray(x)
    return float(20 + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x: np.ndarray) -> float:
    """Вычисляет двумерную функцию Розенброка."""
    return float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2)


def ackley(x: np.ndarray) -> float:
    """Вычисляет двумерную функцию Экли."""
    x = np.asarray(x)
    return float(
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
        - np.exp(np.mean(np.cos(2 * np.pi * x)))
        + 20
        + np.e
    )


def easom(x: np.ndarray) -> float:
    """Вычисляет функцию Изома."""
    return float(
        -np.cos(x[0])
        * np.cos(x[1])
        * np.exp(-((x[0] - np.pi) ** 2 + (x[1] - np.pi) ** 2))
    )


def himmelblau(x: np.ndarray) -> float:
    """Вычисляет функцию Химмельблау."""
    return float((x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2)


def bukin6(x: np.ndarray) -> float:
    """Вычисляет функцию Букина №6."""
    return float(100 * np.sqrt(abs(x[1] - 0.01 * x[0] ** 2)) + 0.01 * abs(x[0] + 10))


def beale(x: np.ndarray) -> float:
    """Вычисляет функцию Била."""
    return float(
        (1.5 - x[0] + x[0] * x[1]) ** 2
        + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2
        + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2
    )


BENCHMARKS = {
    "sphere": Benchmark(
        "Sphere", sphere, ((-5.0, 5.0), (-5.0, 5.0)), 0.0, ((0.0, 0.0),)
    ),
    "rastrigin": Benchmark(
        "Растригина", rastrigin, ((-5.12, 5.12), (-5.12, 5.12)), 0.0, ((0.0, 0.0),)
    ),
    "rosenbrock": Benchmark(
        "Розенброка", rosenbrock, ((-2.0, 2.0), (-1.0, 3.0)), 0.0, ((1.0, 1.0),)
    ),
    "ackley": Benchmark("Экли", ackley, ((-5.0, 5.0), (-5.0, 5.0)), 0.0, ((0.0, 0.0),)),
    "easom": Benchmark(
        "Изома",
        easom,
        ((-100.0, 100.0), (-100.0, 100.0)),
        -1.0,
        ((float(np.pi), float(np.pi)),),
    ),
    "himmelblau": Benchmark(
        "Химмельблау",
        himmelblau,
        ((-5.0, 5.0), (-5.0, 5.0)),
        0.0,
        (
            (3.0, 2.0),
            (-2.805118, 3.131313),
            (-3.779310, -3.283186),
            (3.584428, -1.848126),
        ),
    ),
    "bukin6": Benchmark(
        "Букина №6", bukin6, ((-15.0, -5.0), (-3.0, 3.0)), 0.0, ((-10.0, 1.0),)
    ),
    "beale": Benchmark("Била", beale, ((-4.5, 4.5), (-4.5, 4.5)), 0.0, ((3.0, 0.5),)),
}
