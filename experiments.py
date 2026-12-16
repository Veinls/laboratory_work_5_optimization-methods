"""Запуски экспериментов, метрики и сохранение результатов."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from algorithms import differential_evolution, nelder_mead
from config import DE_PARAMETERS, HYBRID_PARAMETERS, MAX_NFE, SUCCESS_TOLERANCE
from evaluator import ObjectiveEvaluator
from optimizer import optimize


def run_method(function, bounds, method, seed, max_nfe=MAX_NFE, params=None):
    """Выполняет один воспроизводимый запуск выбранного метода."""
    params = params or {}
    started = time.perf_counter()
    if method == "hybrid":
        result = optimize(
            function, bounds, max_nfe, seed, **{**HYBRID_PARAMETERS, **params}
        )
    else:
        evaluator = ObjectiveEvaluator(function, max_nfe)
        rng = np.random.default_rng(seed)
        if method == "de":
            differential_evolution(
                evaluator, bounds, rng, **{**DE_PARAMETERS, **params}
            )
        elif method == "nm":
            lower, upper = np.asarray(bounds, float).T
            nelder_mead(
                evaluator,
                bounds,
                rng.uniform(lower, upper),
                params.get("simplex_fraction", 0.05),
            )
        else:
            raise ValueError("method: de, nm или hybrid")
        result = {
            "x": evaluator.best_x,
            "f": evaluator.best_f,
            "nfe": evaluator.nfe,
            "history": evaluator.history,
            "best_points": evaluator.best_points,
            "switches": [],
            "snapshots": [],
            "nfe_de": evaluator.nfe if method == "de" else 0,
            "nfe_nm": evaluator.nfe if method == "nm" else 0,
        }
    result["seconds"] = time.perf_counter() - started
    return result


def serialize_result(result, method, benchmark, seed):
    """Преобразует итог запуска в строку CSV."""
    error = abs(result["f"] - benchmark.optimum)
    reached = next(
        (
            i + 1
            for i, v in enumerate(result["history"])
            if abs(v - benchmark.optimum) <= SUCCESS_TOLERANCE
        ),
        None,
    )
    return {
        "method": method,
        "function": benchmark.name,
        "seed": seed,
        "x1": "" if result["x"] is None else result["x"][0],
        "x2": "" if result["x"] is None else result["x"][1],
        "f": result["f"],
        "error": error,
        "nfe": result["nfe"],
        "seconds": result["seconds"],
        "success": error <= SUCCESS_TOLERANCE,
        "nfe_to_success": reached if reached is not None else "",
        "switches": json.dumps(result["switches"]),
        "nfe_de": result["nfe_de"],
        "nfe_nm": result["nfe_nm"],
    }


def save_series(benchmark, methods, seeds, output: Path, max_nfe=MAX_NFE):
    """Запускает серию и сохраняет все сырые результаты в CSV."""
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in methods:
        for seed in seeds:
            result = run_method(
                benchmark.function, benchmark.bounds, method, seed, max_nfe
            )
            rows.append(serialize_result(result, method, benchmark, seed))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    """Возвращает сводные метрики по методам."""
    summary = {}
    for method in sorted({row["method"] for row in rows}):
        chosen = [row for row in rows if row["method"] == method]
        errors = np.array([float(row["error"]) for row in chosen])
        summary[method] = {
            "best_f": min(float(r["f"]) for r in chosen),
            "worst_f": max(float(r["f"]) for r in chosen),
            "mean_error": float(errors.mean()),
            "median_error": float(np.median(errors)),
            "std_error": float(errors.std(ddof=1)),
            "iqr_error": float(np.percentile(errors, 75) - np.percentile(errors, 25)),
            "success_rate": 100
            * float(np.mean([str(row["success"]).lower() == "true" for row in chosen])),
            "mean_nfe": float(np.mean([float(r["nfe"]) for r in chosen])),
            "mean_seconds": float(np.mean([float(r["seconds"]) for r in chosen])),
        }
    return summary
