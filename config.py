"""Воспроизводимые конфигурации экспериментов."""

MAX_NFE = 10_000
SUCCESS_TOLERANCE = 1e-4
FINAL_SEEDS = tuple(range(10_001, 10_031))
DE_PARAMETERS = {"population_size": 40, "mutation": 0.6, "crossover": 0.7}
HYBRID_PARAMETERS = {**DE_PARAMETERS, "de_ratio": 0.7, "simplex_fraction": 0.05}
