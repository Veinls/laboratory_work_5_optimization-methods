"""Строит обязательные графики по фактическим результатам."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments import run_method
from functions import BENCHMARKS

DEMONSTRATION_SEED = 10_001
ERROR_FLOOR = 1e-16
CONTOUR_GRID_SIZE = 250


def main():
    """Создаёт boxplot, сходимость и контурные траектории."""
    root = Path("results")
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    with (root / "raw" / "rastrigin_final.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))

    methods = ["de", "nm", "hybrid"]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(7, 4))
    errors = [
        [float(row["error"]) for row in rows if row["method"] == method]
        for method in methods
    ]
    axis.boxplot(errors, tick_labels=["DE", "NM", "DE-NM"])
    axis.set_title("Ошибки 30 запусков на функции Растригина")
    axis.set_ylabel("Абсолютная ошибка")
    fig.tight_layout()
    fig.savefig(plots / "boxplot_errors.png", dpi=180)
    plt.close(fig)

    benchmark = BENCHMARKS["rastrigin"]
    results = {
        method: run_method(
            benchmark.function,
            benchmark.bounds,
            method,
            DEMONSTRATION_SEED,
        )
        for method in methods
    }
    fig, axis = plt.subplots(figsize=(7, 4))
    for method, result in results.items():
        errors = np.abs(np.asarray(result["history"]) - benchmark.optimum)
        axis.semilogy(
            np.arange(1, result["nfe"] + 1),
            np.maximum(errors, ERROR_FLOOR),
            label=method.upper(),
        )
    for switch in results["hybrid"]["switches"]:
        axis.axvline(
            switch["nfe"],
            color="black",
            linestyle="--",
            label=f"{switch['from']} → {switch['to']}",
        )
    axis.set_title(f"Сходимость демонстрационного seed={DEMONSTRATION_SEED}")
    axis.set_xlabel("NFE")
    axis.set_ylabel("Абсолютная ошибка, лог. шкала")
    axis.legend()
    fig.tight_layout()
    fig.savefig(plots / "convergence.png", dpi=180)
    plt.close(fig)

    grid = np.linspace(-5.12, 5.12, CONTOUR_GRID_SIZE)
    first, second = np.meshgrid(grid, grid)
    values = (
        20
        + first**2
        + second**2
        - 10 * (np.cos(2 * np.pi * first) + np.cos(2 * np.pi * second))
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True)
    for axis, (method, result) in zip(axes, results.items(), strict=True):
        axis.contour(first, second, values, levels=25, cmap="viridis")
        points = np.asarray(result["best_points"])
        axis.plot(
            points[:, 0], points[:, 1], "r-", lw=0.65, alpha=0.8, label="лучшая точка"
        )
        axis.plot(result["x"][0], result["x"][1], "r*", ms=9, label="итог")
        axis.set_title(method.upper())
        axis.set_xlabel("x₁")
    axes[0].set_ylabel("x₂")
    fig.suptitle("Контуры Растригина и найденные решения")
    fig.tight_layout()
    fig.savefig(plots / "contours.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
