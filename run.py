"""Командный запуск оптимизаторов."""

import argparse
import json
from pathlib import Path

from config import FINAL_SEEDS, MAX_NFE
from experiments import run_method, save_series
from functions import BENCHMARKS


def main():
    """Разбирает аргументы и выполняет один запуск или серию."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", default="rastrigin", choices=BENCHMARKS)
    parser.add_argument("--method", default="hybrid", choices=("de", "nm", "hybrid"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--max-nfe", type=int, default=MAX_NFE)
    args = parser.parse_args()
    benchmark = BENCHMARKS[args.func]
    if args.runs:
        path = Path("results/raw") / f"{args.func}_{args.method}_{args.runs}.csv"
        seeds = FINAL_SEEDS if args.runs == len(FINAL_SEEDS) else range(args.runs)
        save_series(benchmark, [args.method], seeds, path, args.max_nfe)
        print(path)
    else:
        result = run_method(
            benchmark.function, benchmark.bounds, args.method, args.seed, args.max_nfe
        )
        print(
            json.dumps(
                {
                    k: (v.tolist() if hasattr(v, "tolist") else v)
                    for k, v in result.items()
                    if k not in ("history", "best_points", "snapshots")
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
