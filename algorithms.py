"""Самостоятельные реализации DE/rand/1/bin и Нелдера-Мида."""

import numpy as np

from evaluator import ObjectiveEvaluator

DIMENSIONS = 2
MIN_DE_POPULATION = 4
SIMPLEX_VERTICES = DIMENSIONS + 1
ALPHA = 1.0
GAMMA = 2.0
RHO = 0.5
SIGMA = 0.5


def reflect(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Отражает координаты в прямоугольной области поиска."""
    span = upper - lower
    reflected = np.mod(x - lower, 2 * span)
    return lower + np.where(reflected <= span, reflected, 2 * span - reflected)


def _evaluate_initial_population(
    evaluator: ObjectiveEvaluator,
    population: np.ndarray,
    stop_nfe: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет столько начальных особей, сколько допускает этапный бюджет."""
    evaluated_points: list[np.ndarray] = []
    values: list[float] = []
    for point in population:
        if evaluator.nfe >= stop_nfe or not evaluator.remaining:
            break
        evaluated_points.append(point)
        values.append(evaluator.evaluate(point))
    return np.asarray(evaluated_points), np.asarray(values)


def differential_evolution(
    evaluator: ObjectiveEvaluator,
    bounds,
    rng: np.random.Generator,
    population_size: int = 40,
    mutation: float = 0.6,
    crossover: float = 0.7,
    snapshots: list | None = None,
    stop_nfe: int | None = None,
) -> np.ndarray | None:
    """Выполняет DE/rand/1/bin до этапного или общего лимита NFE."""
    lower, upper = np.asarray(bounds, dtype=float).T
    stage_end = (
        evaluator.max_nfe if stop_nfe is None else min(stop_nfe, evaluator.max_nfe)
    )
    available = min(evaluator.remaining, stage_end - evaluator.nfe)
    if available <= 0:
        return None

    size = min(max(MIN_DE_POPULATION, population_size), available)
    population = rng.uniform(lower, upper, (size, DIMENSIONS))
    population, values = _evaluate_initial_population(evaluator, population, stage_end)
    if len(population) == 0:
        return None
    if snapshots is not None:
        snapshots.append((evaluator.nfe, population.copy()))
    if len(population) < MIN_DE_POPULATION:
        return population

    while evaluator.remaining and evaluator.nfe < stage_end:
        changed = False
        for index in range(len(population)):
            if not evaluator.remaining or evaluator.nfe >= stage_end:
                break

            candidates = np.delete(np.arange(len(population)), index)
            first, second, third = rng.choice(
                candidates, SIMPLEX_VERTICES, replace=False
            )
            donor = reflect(
                population[first] + mutation * (population[second] - population[third]),
                lower,
                upper,
            )
            mask = rng.random(DIMENSIONS) < crossover
            mask[rng.integers(DIMENSIONS)] = True
            trial = np.where(mask, donor, population[index])
            trial_value = evaluator.evaluate(trial)
            if trial_value <= values[index]:
                population[index] = trial
                values[index] = trial_value
                changed = True

        if snapshots is not None:
            snapshots.append((evaluator.nfe, population.copy()))
        if not changed and evaluator.nfe >= stage_end:
            break

    return population


def _simplex_converged(
    simplex: np.ndarray,
    values: np.ndarray,
    tolerance: float,
) -> bool:
    """Проверяет малость диаметра симплекса и разброса его значений."""
    diameter = np.max(np.linalg.norm(simplex - simplex[0], axis=1))
    value_spread = float(np.max(values) - np.min(values))
    return diameter <= tolerance and value_spread <= tolerance


def _shrink_simplex(
    evaluator: ObjectiveEvaluator,
    simplex: np.ndarray,
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> None:
    """Выполняет редукцию симплекса к его лучшей вершине."""
    for index in range(1, SIMPLEX_VERTICES):
        if not evaluator.remaining:
            break
        simplex[index] = reflect(
            simplex[0] + SIGMA * (simplex[index] - simplex[0]), lower, upper
        )
        values[index] = evaluator.evaluate(simplex[index])


def nelder_mead(
    evaluator: ObjectiveEvaluator,
    bounds,
    start: np.ndarray,
    simplex_fraction: float = 0.05,
    tolerance: float = 1e-8,
    max_steps: int | None = None,
    start_value: float | None = None,
) -> None:
    """Выполняет классический Нелдер-Мид с внешним и внутренним сжатием."""
    lower, upper = np.asarray(bounds, dtype=float).T
    start = reflect(np.asarray(start, dtype=float), lower, upper)
    step = simplex_fraction * (upper - lower)
    simplex = np.vstack(
        (
            start,
            reflect(start + [step[0], 0.0], lower, upper),
            reflect(start + [0.0, step[1]], lower, upper),
        )
    )
    values: list[float] = []
    for index, point in enumerate(simplex):
        if not evaluator.remaining:
            return
        values.append(
            start_value
            if index == 0 and start_value is not None
            else evaluator.evaluate(point)
        )
    simplex = simplex[: len(values)]
    values_array = np.asarray(values)
    if len(simplex) < SIMPLEX_VERTICES:
        return

    steps = 0
    while evaluator.remaining and (max_steps is None or steps < max_steps):
        order = np.argsort(values_array)
        simplex, values_array = simplex[order], values_array[order]
        if _simplex_converged(simplex, values_array, tolerance):
            return

        centroid = simplex[:DIMENSIONS].mean(axis=0)
        reflected = reflect(centroid + ALPHA * (centroid - simplex[-1]), lower, upper)
        reflected_value = evaluator.evaluate(reflected)
        steps += 1

        if reflected_value < values_array[0]:
            if not evaluator.remaining:
                return
            expanded = reflect(centroid + GAMMA * (reflected - centroid), lower, upper)
            expanded_value = evaluator.evaluate(expanded)
            simplex[-1], values_array[-1] = (
                (expanded, expanded_value)
                if expanded_value < reflected_value
                else (reflected, reflected_value)
            )
        elif reflected_value < values_array[-2]:
            simplex[-1], values_array[-1] = reflected, reflected_value
        elif reflected_value < values_array[-1]:
            external = reflect(centroid + RHO * (reflected - centroid), lower, upper)
            if not evaluator.remaining:
                return
            external_value = evaluator.evaluate(external)
            if external_value <= reflected_value:
                simplex[-1], values_array[-1] = external, external_value
            else:
                _shrink_simplex(evaluator, simplex, values_array, lower, upper)
        else:
            internal = reflect(centroid - RHO * (centroid - simplex[-1]), lower, upper)
            if not evaluator.remaining:
                return
            internal_value = evaluator.evaluate(internal)
            if internal_value < values_array[-1]:
                simplex[-1], values_array[-1] = internal, internal_value
            else:
                _shrink_simplex(evaluator, simplex, values_array, lower, upper)
