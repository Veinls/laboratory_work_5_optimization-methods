"""Создаёт Markdown-отчёт только из сохранённых CSV-результатов."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

RESULTS = Path("results")
SUCCESS_TOLERANCE = 1e-4
LOG_ERROR_FLOOR = 1e-16


def read_csv(name: str) -> list[dict[str, str]]:
    """Читает CSV с результатами эксперимента."""
    with (RESULTS / "raw" / name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def format_number(value: float) -> str:
    """Форматирует числовое значение для таблицы Markdown."""
    return f"{value:.6g}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Создаёт Markdown-таблицу из заголовков и строк."""
    separator = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def method_summary(rows: list[dict[str, str]]) -> list[list[str]]:
    """Вычисляет сводные показатели отдельно для каждого метода."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    table = []
    for method in ("de", "nm", "hybrid"):
        chosen = grouped[method]
        errors = [float(row["error"]) for row in chosen]
        success = [str(row["success"]).lower() == "true" for row in chosen]
        reached = [
            float(row["nfe_to_success"]) for row in chosen if row["nfe_to_success"]
        ]
        table.append(
            [
                method.upper(),
                format_number(min(float(row["f"]) for row in chosen)),
                format_number(max(float(row["f"]) for row in chosen)),
                format_number(float(np.mean(errors))),
                format_number(float(median(errors))),
                format_number(float(np.std(errors, ddof=1))),
                format_number(
                    float(np.percentile(errors, 75) - np.percentile(errors, 25))
                ),
                format_number(
                    float(np.median(np.log10(np.maximum(errors, LOG_ERROR_FLOOR))))
                ),
                f"{100 * np.mean(success):.1f}%",
                format_number(float(np.mean(reached))) if reached else "—",
                format_number(
                    float(np.mean([float(row["seconds"]) for row in chosen]))
                ),
                format_number(float(np.mean([float(row["nfe"]) for row in chosen]))),
            ]
        )
    return table


def comparison_table(rows: list[dict[str, str]]) -> str:
    """Создаёт сравнительную таблицу с метриками в строках."""
    summary = method_summary(rows)
    metrics = [
        "Лучшее значение функции",
        "Худшее значение функции",
        "Средняя ошибка",
        "Медианная ошибка",
        "Стандартное отклонение ошибки",
        "Межквартильный размах",
        "Медиана lg(e)",
        "Доля успешных запусков",
        "Среднее NFE до успеха",
        "Среднее время работы, с",
        "Среднее фактическое NFE",
    ]
    values = [row[1:] for row in summary]
    return markdown_table(
        ["Метрика", "DE", "NM", "DE-NM"],
        [
            [metric, values[0][index], values[1][index], values[2][index]]
            for index, metric in enumerate(metrics)
        ],
    )


def read_environment() -> str:
    """Форматирует сохранённые метаданные среды вычислительных экспериментов."""
    with (RESULTS / "summary" / "environment.json").open(encoding="utf8") as stream:
        environment = json.load(stream)
    processor = environment["processor"] or "не зафиксирован"
    return ", ".join(
        [
            f"Python {environment['python']}",
            f"NumPy {environment['numpy']}",
            environment["operating_system"],
            f"архитектура {environment['architecture']}",
            f"процессор {processor}",
        ]
    )


def individual_tables(rows: list[dict[str, str]]) -> str:
    """Создаёт три таблицы с 30 индивидуальными запусками."""
    sections = []
    for method in ("de", "nm", "hybrid"):
        chosen = [row for row in rows if row["method"] == method]
        data = [
            [
                row["seed"],
                format_number(float(row["x1"])),
                format_number(float(row["x2"])),
                format_number(float(row["f"])),
                format_number(float(row["error"])),
                row["nfe"],
                format_number(float(row["seconds"])),
            ]
            for row in chosen
        ]
        sections.append(
            f"### {method.upper()}\n\n"
            + markdown_table(
                ["seed", "x₁", "x₂", "f(x)", "ошибка", "NFE", "время, с"], data
            )
        )
    return "\n\n".join(sections)


def budget_table(rows: list[dict[str, str]]) -> str:
    """Создаёт таблицу качества методов при разных вычислительных бюджетах."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["budget"], row["method"])].append(row)
    data = []
    for budget in (100, 250, 500, 1000, 2000, 5000, 10000):
        line = [str(budget)]
        for method in ("de", "nm", "hybrid"):
            chosen = grouped[(str(budget), method)]
            errors = [float(row["error"]) for row in chosen]
            success_rate = 100 * np.mean([row["success"] == "True" for row in chosen])
            line.append(f"{format_number(float(median(errors)))} / {success_rate:.0f}%")
        data.append(line)
    return markdown_table(
        [
            "NFE",
            "DE: мед. ошибка / успех",
            "NM: мед. ошибка / успех",
            "DE-NM: мед. ошибка / успех",
        ],
        data,
    )


def universality_table(rows: list[dict[str, str]]) -> str:
    """Создаёт сводку независимой проверки на дополнительных функциях."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["function"], row["method"])].append(row)
    data = []
    for function in (
        "sphere",
        "rastrigin",
        "rosenbrock",
        "ackley",
        "easom",
        "himmelblau",
        "bukin6",
        "beale",
    ):
        line = [function]
        for method in ("de", "nm", "hybrid"):
            chosen = grouped[(function, method)]
            line.append(
                f"{format_number(float(median([float(row['error']) for row in chosen])))} / {100 * np.mean([row['success'] == 'True' for row in chosen]):.0f}%"
            )
        data.append(line)
    return markdown_table(["Функция", "DE", "NM", "DE-NM"], data)


def main() -> None:
    """Собирает полный отчёт из финальных и исследовательских серий."""
    final_rows = read_csv("rastrigin_final.csv")
    budget_rows = read_csv("budget_study.csv")
    universality_rows = read_csv("universality.csv")
    environment = read_environment()
    summary = comparison_table(final_rows)
    report = rf"""# Битва методов оптимизации: DE-NM

Студент: **Уланова Елизавета Эдуардовна**  
Группа: **1.4**  
Поток: **не указан**  
Номер в группе: **35**; собственная комбинация DE + NM. Согласование собственной комбинации с преподавателем требуется уточнить.

## 1. Постановка задачи

Исследуется функция Растригина:

$$f(x)=20+\sum_{{i=1}}^2\left(x_i^2-10\cos(2\pi x_i)\right),\qquad x\in[-5.12,5.12]^2.$$ 

Известный глобальный минимум: $x^*=(0,0)$, $f^*=0$. Периодический член создаёт множество локальных минимумов, поэтому локальный поиск чувствителен к старту. В методичке условие успеха сформулировано с ошибкой: здесь запуск успешен при $|f(x)-f^*|\le10^{{-4}}$.

## 2. Реализация

Реализованы DE/rand/1/bin и классический Нелдер-Мид без готовых оптимизаторов. DE выполняет глобальное исследование; NM уточняет лучшую точку. В последовательной схеме DE использует 70% бюджета, затем NM получает остаток. Если NM завершился по критерию сходимости раньше общего лимита, остаток возвращается DE. Все вызовы функции проходят через `ObjectiveEvaluator`, поэтому $NFE_{{DE}}+NFE_{{NM}}\le NFE_{{max}}$.

Для DE: $v_i=x_{{r_1}}+F(x_{{r_2}}-x_{{r_3}})$ и биномиальное скрещивание. Для NM использованы $\alpha=1$, $\gamma=2$, $\rho=\sigma=0.5$, внешнее и внутреннее сжатия, а также редукция. Критерий остановки: одновременно малые диаметр симплекса и разброс значений. Штраф $+\infty$ получают только неконечные и недопустимые значения; ноль является допустимым глобальным минимумом Растригина.

```mermaid
flowchart TD
    A[Инициализация RNG и ObjectiveEvaluator] --> B[Создание популяции DE]
    B --> C[DE до 70 процентов NFE]
    C --> D{{Есть лучшая точка и не менее двух NFE?}}
    D -- да --> E[Симплекс из лучшей точки DE]
    E --> F[NM до сходимости или бюджета]
    D -- нет --> G{{Остался бюджет?}}
    F --> G
    G -- да --> H[Новая популяция DE]
    H --> I[DE до общего лимита]
    G -- нет --> J[Вернуть лучшую точку]
    I --> J
```

## 3. Подбор параметров

Настройка выполнена на seed 101–105, которые не пересекаются с финальными seed 10001–10030. Проверены $NP\in\{{10,20,40,80,160\}}$, $F\in\{{0.2,0.4,0.6,0.8,1.0\}}$, $CR\in\{{0.1,0.3,0.5,0.7,0.9\}}$, доля DE от 10% до 95% и размер симплекса от 1% до 20%. Полные данные: `results/raw/tuning_de.csv` и `results/raw/tuning_hybrid.csv`.

При 10 000 NFE большинство конфигураций решает простую двумерную Растригина; различимость параметров поэтому невелика. $NP=10$ дал только 80% успеха, а $NP=20,40,80,160$ — 100%. $NP=40$ выбран как рабочий компромисс между числом особей и числом поколений, а не как доказанно лучший размер: превосходство над $NP=20$ не установлено. Для $F=0.2,CR=0.9$ успешны 60% запусков, остальные комбинации из проверенной сетки — 100%. Значения $F=0.6,CR=0.7$, доля DE 70% и симплекс 5% — базовая воспроизводимая конфигурация, не уникальный оптимум.

## 4. Финальный эксперимент

Среда экспериментов: {environment}. Она сохранена в `results/summary/environment.json` одновременно с данными. Финальная серия: 30 одинаковых seed 10001–10030, $NFE_{{max}}=10000$. Сырые результаты сохранены в `results/raw/rastrigin_final.csv`. Для нулевой ошибки в $lg(e)$ технически используется $10^{{-16}}$ только при отображении логарифма; исходная ошибка остаётся нулевой.

{summary}

DE и DE-NM достигают точности во всех 30 запусках. NM из случайной точки не находит глобальную чашу Растригина. NM теперь завершает работу по реальной сходимости симплекса, поэтому его средний NFE равен около 120, а не искусственно установленным 10 000.

## 5. Все индивидуальные результаты

{individual_tables(final_rows)}

## 6. Исследование бюджета

Каждая ячейка содержит «медианная ошибка / доля успешных», пять seed 101–105.

{budget_table(budget_rows)}

Гибрид не имеет преимущества при 5 000–10 000 NFE, когда DE уже надёжен. При дефиците бюджета он полезнее: на 500 NFE DE-NM имеет 40% успеха, DE и NM — 0%; на 2 000 NFE DE-NM имеет 100%, DE — 20%, NM — 0%. Это объясняет, когда локальное уточнение оправдано.

## 7. Универсальность

Пять seed 201–205, 5 000 NFE. Ячейки: «медианная ошибка / успех».

{universality_table(universality_rows)}

DE-NM устойчив на гладких и многоэкстремальных функциях, но не достигает порога на негладкой Букина №6 при данном бюджете. Это честное ограничение итоговой конфигурации. Область Изома исправлена согласно таблице методички: $[-100,100]^2$, а не прежняя $[-10,10]^2$.

## 8. Визуализация

![Boxplot ошибок](results/plots/boxplot_errors.png)

![Сходимость](results/plots/convergence.png)

![Контуры и траектории](results/plots/contours.png)

## 9. Рефлексивный вывод

Работа показала, что сам факт гибридизации не гарантирует преимущества: при 10 000 NFE DE уже решает Растригина, поэтому NM не улучшает конечную долю успеха. При ограниченных бюджетах 500–2 000 NFE последовательная схема полезна, потому что NM быстрее уточняет перспективную чашу, найденную DE. На Букина №6 улучшение недостаточно, что указывает на необходимость другой обработки негладкости, а не на универсальность выбранного гибрида. Следующий обоснованный шаг — исследовать адаптивное переключение только если оно улучшит результат на независимой серии, а не добавлять сложность ради названия.

## Источники

1. Storn R., Price K. *Differential Evolution — A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces*, 1997. https://doi.org/10.1023/A:1008202821328
2. Nelder J. A., Mead R. *A simplex method for function minimization*, 1965. https://doi.org/10.1093/comjnl/7.4.308
"""
    Path("REPORT.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    main()
