"""Воспроизводит сохранённые серии вычислительных экспериментов."""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

from config import DE_PARAMETERS, FINAL_SEEDS
from experiments import run_method, save_series, summarize
from functions import BENCHMARKS

RAW_RESULTS = Path("results/raw")
SUMMARY_RESULTS = Path("results/summary")
TUNING_SEEDS = range(101, 106)
UNIVERSALITY_SEEDS = range(201, 206)


def write_rows(filename: str, rows: list[dict]) -> None:
    """Сохраняет строки эксперимента в CSV."""
    RAW_RESULTS.mkdir(parents=True, exist_ok=True)
    with (RAW_RESULTS / filename).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_de_tuning() -> None:
    """Воспроизводит 150 запусков подбора параметров DE."""
    benchmark = BENCHMARKS["rastrigin"]
    rows = []
    for size in (10, 20, 40, 80, 160):
        for seed in TUNING_SEEDS:
            result = run_method(
                benchmark.function,
                benchmark.bounds,
                "de",
                seed,
                params={**DE_PARAMETERS, "population_size": size},
            )
            rows.append(_tuning_row("population", seed, result, population_size=size))
    for mutation in (0.2, 0.4, 0.6, 0.8, 1.0):
        for crossover in (0.1, 0.3, 0.5, 0.7, 0.9):
            for seed in TUNING_SEEDS:
                result = run_method(
                    benchmark.function,
                    benchmark.bounds,
                    "de",
                    seed,
                    params={
                        **DE_PARAMETERS,
                        "mutation": mutation,
                        "crossover": crossover,
                    },
                )
                rows.append(
                    _tuning_row(
                        "mutation_crossover",
                        seed,
                        result,
                        mutation=mutation,
                        crossover=crossover,
                    )
                )
    write_rows("tuning_de.csv", rows)


def _tuning_row(study: str, seed: int, result: dict, **params) -> dict:
    """Формирует строку настройки DE."""
    return {
        "study": study,
        "population_size": params.get("population_size", ""),
        "mutation": params.get("mutation", ""),
        "crossover": params.get("crossover", ""),
        "seed": seed,
        "error": abs(result["f"]),
        "success": abs(result["f"]) <= 1e-4,
        "nfe": result["nfe"],
    }


def run_hybrid_tuning() -> None:
    """Воспроизводит 250 запусков подбора параметров гибрида."""
    benchmark = BENCHMARKS["rastrigin"]
    rows = []
    for ratio in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for simplex_fraction in (0.01, 0.025, 0.05, 0.1, 0.2):
            for seed in TUNING_SEEDS:
                result = run_method(
                    benchmark.function,
                    benchmark.bounds,
                    "hybrid",
                    seed,
                    params={"de_ratio": ratio, "simplex_fraction": simplex_fraction},
                )
                rows.append(
                    {
                        "de_ratio": ratio,
                        "simplex_fraction": simplex_fraction,
                        "seed": seed,
                        "error": abs(result["f"]),
                        "success": abs(result["f"]) <= 1e-4,
                        "nfe": result["nfe"],
                        "nfe_de": result["nfe_de"],
                        "nfe_nm": result["nfe_nm"],
                    }
                )
    write_rows("tuning_hybrid.csv", rows)


def run_budget_study() -> None:
    """Воспроизводит 105 запусков для различных вычислительных бюджетов."""
    benchmark = BENCHMARKS["rastrigin"]
    rows = []
    for budget in (100, 250, 500, 1000, 2000, 5000, 10000):
        for method in ("de", "nm", "hybrid"):
            for seed in TUNING_SEEDS:
                result = run_method(
                    benchmark.function, benchmark.bounds, method, seed, max_nfe=budget
                )
                error = abs(result["f"])
                rows.append(
                    {
                        "budget": budget,
                        "method": method,
                        "seed": seed,
                        "error": error,
                        "success": error <= 1e-4,
                        "nfe": result["nfe"],
                        "seconds": result["seconds"],
                        "nfe_to_success": next(
                            (
                                index + 1
                                for index, value in enumerate(result["history"])
                                if abs(value) <= 1e-4
                            ),
                            "",
                        ),
                        "nfe_de": result["nfe_de"],
                        "nfe_nm": result["nfe_nm"],
                    }
                )
    write_rows("budget_study.csv", rows)


def run_universality() -> None:
    """Воспроизводит 120 запусков на дополнительных тестовых функциях."""
    rows = []
    for key, benchmark in BENCHMARKS.items():
        for method in ("de", "nm", "hybrid"):
            for seed in UNIVERSALITY_SEEDS:
                result = run_method(
                    benchmark.function, benchmark.bounds, method, seed, max_nfe=5000
                )
                error = abs(result["f"] - benchmark.optimum)
                rows.append(
                    {
                        "function": key,
                        "method": method,
                        "seed": seed,
                        "error": error,
                        "success": error <= 1e-4,
                        "nfe": result["nfe"],
                        "seconds": result["seconds"],
                    }
                )
    write_rows("universality.csv", rows)


def run_final() -> None:
    """Выполняет финальные эксперименты и сохраняет сводные результаты."""
    rows = save_series(
        BENCHMARKS["rastrigin"],
        ["de", "nm", "hybrid"],
        FINAL_SEEDS,
        RAW_RESULTS / "rastrigin_final.csv",
    )
    SUMMARY_RESULTS.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    environment = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "operating_system": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
    }
    (SUMMARY_RESULTS / "final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (SUMMARY_RESULTS / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    """Запускает выбранную серию или все серии исследований."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study",
        choices=("all", "de", "hybrid", "budget", "universality", "final"),
        default="all",
    )
    study = parser.parse_args().study
    actions = {
        "de": run_de_tuning,
        "hybrid": run_hybrid_tuning,
        "budget": run_budget_study,
        "universality": run_universality,
        "final": run_final,
    }
    if study == "all":
        for action in actions.values():
            action()
    else:
        actions[study]()


if __name__ == "__main__":
    main()
