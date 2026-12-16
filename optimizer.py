"""Публичный интерфейс итогового гибрида DE-NM."""

import numpy as np

from algorithms import DIMENSIONS, differential_evolution, nelder_mead
from evaluator import ObjectiveEvaluator

MIN_NM_BUDGET = DIMENSIONS
MIN_DE_STAGE_BUDGET = 1


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Выполняет последовательную гибридную глобальную оптимизацию DE-NM."""
    if len(bounds) != DIMENSIONS or max_nfe < MIN_DE_STAGE_BUDGET:
        raise ValueError("Нужны две границы и положительный max_nfe")

    rng = np.random.default_rng(seed)
    evaluator = ObjectiveEvaluator(f, max_nfe, constraints)
    ratio = float(params.get("de_ratio", 0.7))
    ratio = min(max(ratio, 0.0), 1.0)
    de_end = max(MIN_DE_STAGE_BUDGET, int(max_nfe * ratio))
    snapshots: list = []
    switches: list[dict[str, int | str]] = []

    differential_evolution(
        evaluator,
        bounds,
        rng,
        population_size=int(params.get("population_size", 40)),
        mutation=float(params.get("mutation", 0.6)),
        crossover=float(params.get("crossover", 0.7)),
        snapshots=snapshots,
        stop_nfe=de_end,
    )
    nfe_de = evaluator.nfe

    if evaluator.best_x is not None and evaluator.remaining >= MIN_NM_BUDGET:
        switches.append({"nfe": evaluator.nfe, "from": "DE", "to": "NM"})
        before_nm = evaluator.nfe
        nelder_mead(
            evaluator,
            bounds,
            evaluator.best_x,
            simplex_fraction=float(params.get("simplex_fraction", 0.05)),
            tolerance=float(params.get("nm_tolerance", 1e-8)),
            start_value=evaluator.best_f,
        )
        nfe_nm = evaluator.nfe - before_nm
    else:
        nfe_nm = 0

    if evaluator.remaining:
        if nfe_nm > 0:
            switches.append({"nfe": evaluator.nfe, "from": "NM", "to": "DE"})
        before_final_de = evaluator.nfe
        differential_evolution(
            evaluator,
            bounds,
            rng,
            population_size=int(params.get("population_size", 40)),
            mutation=float(params.get("mutation", 0.6)),
            crossover=float(params.get("crossover", 0.7)),
            snapshots=snapshots,
        )
        nfe_de += evaluator.nfe - before_final_de

    return {
        "x": evaluator.best_x,
        "f": evaluator.best_f,
        "nfe": evaluator.nfe,
        "history": evaluator.history,
        "best_points": evaluator.best_points,
        "switches": switches,
        "snapshots": snapshots,
        "nfe_de": nfe_de,
        "nfe_nm": nfe_nm,
    }
