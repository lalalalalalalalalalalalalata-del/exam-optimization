"""Воспроизводит расчёты и графики этапа Е. Запуск из корня через python -m."""

import argparse
import platform
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import exp, fsum
from pathlib import Path
from typing import Union

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from app.src.data_io import load_problem, write_json
from app.src.models import Criterion, Problem
from app.src.objective import evaluate_totals, exam_score
from app.src.solver import SolveResult, solve


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "app" / "data"
FIGURES = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "example_results.json"
SUBJECT_LABELS = ("Методы\nоптимизации", "Математическая\nстатистика", "Веб-\nпрограммирование", "Базы данных")
STRATEGIES = ("Математическое ожидание", "Гарантированный результат")
LINE_STYLES = ("-", "--", "-.", ":")
ENVELOPE_ITERATION = 8


@dataclass(frozen=True)
class Experiment:
    value: Union[int, float]
    problem: Problem
    result: SolveResult


def plans(result):
    return result.expected_plan, result.guaranteed_plan


def extrema(result):
    return tuple(plan.objective_value for plan in plans(result))


def time_cases(problem, baseline):
    original = problem.daily_limits[0]
    cases = []
    for hours in range(original - 2, original + 3):
        variant = replace(problem, daily_limits=(hours, *problem.daily_limits[1:]))
        cases.append(Experiment(hours, variant, baseline if hours == original else solve(variant)))
    return cases


def difficulty_cases(problem, baseline):
    # Меняется только q второго предмета в сценариях 2 и 4.
    original = problem.scenarios[1].difficulty[1]
    cases = []
    for difficulty in (1.1, 1.2, original, 1.4, 1.5):
        scenarios = tuple(
            replace(scenario, difficulty=(scenario.difficulty[0], difficulty, *scenario.difficulty[2:]))
            if index in (1, 3) else scenario
            for index, scenario in enumerate(problem.scenarios)
        )
        variant = replace(problem, scenarios=scenarios)
        cases.append(Experiment(difficulty, variant, baseline if difficulty == original else solve(variant)))
    return cases


def exhaustive_small_example(problem):
    """Независимый перебор декартова произведения и прямая формула этапа Б."""
    allocations = [list(product(range(limit + 1), repeat=len(problem.subjects))) for limit in problem.daily_limits]
    rows = []
    for schedule in product(*allocations):
        if any(
            sum(row) > limit or any(hours != 0 and day > subject.exam_day
                                    for subject, hours in zip(problem.subjects, row))
            for day, (row, limit) in enumerate(zip(schedule, problem.daily_limits), 1)
        ):
            continue
        totals = tuple(map(sum, zip(*schedule)))
        scores = tuple(
            fsum(
                subject.weight * (100 - (100 - subject.initial_knowledge)
                                  * exp(-subject.learning_rate * scenario.wellbeing * hours)) / difficulty
                for subject, hours, difficulty in zip(problem.subjects, totals, scenario.difficulty)
            )
            for scenario in problem.scenarios
        )
        rows.append({
            "schedule": schedule, "subject_hours": totals, "scenario_totals": scores,
            "expected_score": fsum(scenario.probability * score for scenario, score in zip(problem.scenarios, scores)),
            "guaranteed_score": min(scores),
        })
    return rows


def save_results(problem, baseline, guaranteed_run, small, small_result, rows, time, difficulty):
    def experiment_data(case):
        return {
            "value": case.value, "daily_limits": case.problem.daily_limits,
            "scenario_difficulties": [scenario.difficulty for scenario in case.problem.scenarios],
            "expected_plan": asdict(case.result.expected_plan), "guaranteed_plan": asdict(case.result.guaranteed_plan),
        }

    write_json(RESULTS, {
        "format_version": 1,
        "environment": {"python": platform.python_version(), "system": platform.system(), "arch": platform.machine()},
        "example": {
            "input": asdict(problem), "result": asdict(baseline),
            "guaranteed_auxiliary": asdict(guaranteed_run.auxiliary),
            "guaranteed_auxiliary_run_seconds": guaranteed_run.elapsed_seconds,
        },
        "small_example": {"input": asdict(small), "result": asdict(small_result), "exhaustive_search": rows},
        "sensitivity": {
            "first_day_limit": [experiment_data(case) for case in time],
            "statistics_difficulty_in_scenarios_2_and_4": [experiment_data(case) for case in difficulty],
        },
    })


def number(value, digits=8):
    return f"{value:.{digits}f}".replace(".", ",")


def vector(values):
    return "(" + "; ".join(str(value) for value in values) + ")"


def markdown_table(headers, rows):
    print("\n| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def print_baseline_tables(problem, baseline, guaranteed_run):
    names = baseline.subjects
    print("### Параметры предметов, лимиты и сценарии")
    markdown_table(("$i$", "Предмет", "$D_i$, день", "$b_i$, баллы", "$k_i$, ч⁻¹", "$w_i$"), (
        (i, subject.name, subject.exam_day, subject.initial_knowledge, number(subject.learning_rate, 2), subject.weight)
        for i, subject in enumerate(problem.subjects, 1)
    ))
    days = tuple(str(day) for day in range(1, len(problem.daily_limits) + 1))
    markdown_table(("День $t$", *days, "Всего"), [("Лимит $H_t$, ч", *problem.daily_limits, sum(problem.daily_limits))])
    markdown_table(("$s$", "Общий сценарий", "$q_{1s}$", "$q_{2s}$", "$q_{3s}$", "$q_{4s}$", "$u_s$", "$p_s$"), (
        (i, scenario.name, *(number(difficulty, 2) for difficulty in scenario.difficulty),
         number(scenario.wellbeing, 2), number(scenario.probability, 2))
        for i, scenario in enumerate(problem.scenarios, 1)
    ))

    for label, plan in zip(STRATEGIES, plans(baseline)):
        print(f"### {label}")
        rows = [(day, *allocation, sum(allocation), limit)
                for day, (allocation, limit) in enumerate(zip(plan.schedule, problem.daily_limits), 1)]
        rows.append(("Всего", *plan.subject_hours, sum(plan.subject_hours), sum(problem.daily_limits)))
        markdown_table(("День", *names, "Назначено, ч", "Лимит, ч"), rows)

    print("### Баллы по сценариям и статистика")
    for label, plan in zip(STRATEGIES, plans(baseline)):
        print(f"**{label}**")
        rows = [(i, *(number(score, 6) for score in scenario.subject_scores), number(scenario.weighted_total))
                for i, scenario in enumerate(plan.evaluation.scenarios, 1)]
        rows.append(("Ожидание", *(number(score, 6) for score in plan.evaluation.expected_subject_scores),
                     number(plan.evaluation.expected_score)))
        markdown_table(("Сценарий", *names, "Взвешенная сумма"), rows)

    markdown_table(("План", "$J_{\\mathrm{avg}}$", "$J_{\\mathrm{min}}$", "Состояния", "Прямые переходы",
                    "Обратные переходы", "Все переходы", "Время Беллмана, с"), (
        (label, number(plan.evaluation.expected_score), number(plan.evaluation.guaranteed_score),
         plan.stats.processed_states, plan.stats.reachability_transitions, plan.stats.backward_transitions,
         plan.stats.transitions, number(plan.stats.elapsed_seconds, 6))
        for label, plan in zip(STRATEGIES, plans(baseline))
    ))
    checks = ("Дневной лимит", "Неотрицательное время", "Часы после экзамена равны нулю",
              "Балл каждого экзамена от 0 до 100", "Часовой шаг")
    markdown_table(("№", "Ограничение", *STRATEGIES), (
        (left.number, label, *("Соблюдено" if check.passed else "Нарушено" for check in (left, right)))
        for label, left, right in zip(checks, baseline.expected_plan.constraints.checks,
                                      baseline.guaranteed_plan.constraints.checks)
    ))
    layers = baseline.expected_plan.stats.states_by_day
    markdown_table(("Номер слоя $t$", *(str(i) for i in range(1, len(layers) + 1))), [("Состояния", *layers)])
    auxiliary_runs = [(label, run, run.auxiliary) for label, run in zip(STRATEGIES, (baseline, guaranteed_run))]
    markdown_table(("Критерий", "$t_0$", "Целое назначение, ч", "Фиксированные часы $(B_i; B_j)$",
                    "Дробное назначение, ч", "$L$", "Итерации", "Время Пиявского, с", "Полное время, с"), (
        (label, aux.day, vector(aux.original_allocation), vector(aux.fixed_subject_hours),
         "(" + "; ".join(number(hours, 6) for hours in aux.fractional_allocation) + ")",
         number(aux.lipschitz), aux.result.iterations, number(aux.elapsed_seconds, 6), number(run.elapsed_seconds, 6))
        for label, run, aux in auxiliary_runs
    ))
    markdown_table(("Критерий", "Значение целого плана", "Лучшая точка $F(\\hat z)$", "Верхняя граница",
                    "Зазор", "Верхняя оценка выигрыша"), (
        (label, number(aux.discrete_value), number(aux.result.value), number(aux.result.upper_bound),
         number(aux.result.error_bound), number(aux.improvement_upper_bound))
        for label, _, aux in auxiliary_runs
    ))


def print_small_table(rows, result):
    print("### Независимый полный перебор")
    markdown_table(("День 1", "День 2", "$J_{\\mathrm{avg}}$", "$J_{\\mathrm{min}}$"), (
        (*map(vector, row["schedule"]), number(row["expected_score"]), number(row["guaranteed_score"])) for row in rows
    ))
    print("### Сравнение полного перебора с Беллманом")
    keys = ("expected_score", "guaranteed_score")
    best_rows = [(key, max(rows, key=lambda row: row[key])) for key in keys]
    markdown_table(("Метод", "План ожидания", "Максимум ожидания", "План гарантии", "Максимум гарантии"), [
        ("Независимый перебор", *(value for key, best in best_rows
                                  for value in ("; ".join(map(vector, best["schedule"])), number(best[key])))),
        ("Метод Беллмана", *(value for plan in plans(result)
                             for value in ("; ".join(map(vector, plan.schedule)), number(plan.objective_value)))),
    ])


def changed_days(schedule, baseline):
    return ", ".join(f"{day} → {vector(row)}" for day, (row, original) in enumerate(zip(schedule, baseline), 1)
                     if row != original) or "Без изменений"


def print_sensitivity_table(cases, baseline, label, digits):
    print(f"### {label}")
    markdown_table((label, "Максимум ожидания", "Максимум гарантии", "$\\mathbf T^{\\mathrm{avg}}$, ч",
                    "$\\mathbf T^{\\mathrm{min}}$, ч"), (
        (number(case.value, digits), *(number(score) for score in extrema(case.result)),
         *(vector(plan.subject_hours) for plan in plans(case.result))) for case in cases
    ))
    markdown_table((label, "Изменённые дни плана ожидания", "Изменённые дни гарантированного плана"), (
        (number(case.value, digits), *(changed_days(plan.schedule, reference.schedule)
                                       for plan, reference in zip(plans(case.result), plans(baseline)))) for case in cases
    ))


def print_strategy_differences(result):
    expected, guaranteed = (plan.evaluation for plan in plans(result))
    print("### Различия критериев")
    markdown_table(("Критерий", "План с преимуществом", "Абсолютное преимущество, баллы", "Относительное преимущество, %"), (
        (label, strategy, number(best - reference), number(100 * (best - reference) / reference, 6))
        for label, strategy, best, reference in (
            ("$J_{\\mathrm{avg}}$", "План ожидания", expected.expected_score, guaranteed.expected_score),
            ("$J_{\\mathrm{min}}$", "План гарантии", guaranteed.guaranteed_score, expected.guaranteed_score),
        )
    ))


def chart(y_label, x_label=""):
    figure = Figure(figsize=(8, 4.25), layout="constrained")
    axis = figure.subplots()
    axis.set(xlabel=x_label, ylabel=y_label)
    axis.grid(axis="y", color="0.84", linewidth=0.7)
    axis.set_axisbelow(True)
    return figure, axis


def subject_hours_chart(result):
    figure, axis = chart("Часы подготовки")
    positions = np.arange(len(result.subjects))
    for offset, hatch, label, plan in zip((-0.18, 0.18), ("///", "..."), STRATEGIES, plans(result)):
        bars = axis.bar(positions + offset, plan.subject_hours, 0.33, color="white", edgecolor="black",
                        hatch=hatch, label=label)
        axis.bar_label(bars, padding=3)
    axis.set_xticks(positions, SUBJECT_LABELS)
    axis.set_ylim(0, 10.1)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(loc="upper right", ncols=2)
    return figure


def daily_load_chart(problem, result):
    figure, axis = chart("Часы", "День подготовки")
    days = np.arange(1, len(problem.daily_limits) + 1)
    axis.bar(days, problem.daily_limits, width=0.72, color="white", edgecolor="0.4", label="Дневной лимит")
    for offset, marker, fill, label, plan in zip((-0.12, 0.12), ("o", "s"), ("black", "white"), STRATEGIES, plans(result)):
        axis.plot(days + offset, tuple(map(sum, plan.schedule)), linestyle="none", marker=marker,
                  markerfacecolor=fill, markeredgecolor="black", label=label)
    axis.set_xticks(days)
    axis.set_ylim(0, 5.1)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(loc="upper right", ncols=3, fontsize=9)
    return figure


def comparison_chart(result):
    figure = Figure(figsize=(8, 3.65), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for axis, title, field in zip(axes, ("Математическое ожидание", "Гарантированный результат"),
                                  ("expected_score", "guaranteed_score")):
        scores = [getattr(plan.evaluation, field) for plan in plans(result)]
        lower, upper = min(scores), max(scores)
        margin = 0.37 * (upper - lower)
        axis.set(xlabel="Взвешенные баллы", title=title, xlim=(lower - margin, upper + margin), ylim=(-0.45, 1.45))
        axis.set_yticks((0, 1), ("План\nожидания", "План\nгарантии"))
        axis.grid(axis="x", color="0.84", linewidth=0.7)
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 2)))
        for index, (score, marker, fill) in enumerate(zip(scores, ("o", "s"), ("black", "white"))):
            axis.plot(score, index, marker=marker, markerfacecolor=fill, markeredgecolor="black")
            axis.annotate(number(score, 4), (score, index), xytext=(0, 9), textcoords="offset points", ha="center")
    return figure


def saturation_chart(problem, result):
    figure, axis = chart("Балл отдельного экзамена", "Накопленные часы подготовки")
    scenario = problem.scenarios[-1]
    for subject, difficulty, used, style, marker in zip(
        problem.subjects, scenario.difficulty, result.expected_plan.subject_hours, LINE_STYLES, ("o", "s", "^", "D"),
    ):
        maximum = sum(problem.daily_limits[:subject.exam_day])
        grid = np.linspace(0, maximum, 160)
        axis.plot(grid, [exam_score(subject, hours, scenario.wellbeing, difficulty) for hours in grid],
                  linestyle=style, label=subject.name)
        axis.plot(used, exam_score(subject, used, scenario.wellbeing, difficulty), linestyle="none",
                  marker=marker, markerfacecolor="white", markeredgecolor="black")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(loc="lower right")
    return figure


def convergence_chart(auxiliaries, epsilon):
    figure, axis = chart("Зазор, взвешенные баллы", "Итерация")
    for aux, style, label in zip(auxiliaries, LINE_STYLES, STRATEGIES):
        steps = aux.result.history
        axis.semilogy([step.iteration for step in steps], [step.error_bound for step in steps],
                      linestyle=style, label=label)
    axis.axhline(epsilon, color="0.35", linestyle=":", label="Заданная точность")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(loc="upper right")
    return figure


def envelope(samples, lipschitz):
    points = sorted(samples, key=lambda sample: sample.point)
    # Вершины на стыках конусов добавляются явно, чтобы ломаная была точной.
    vertices = [sample.point for sample in points]
    for left, right in zip(points, points[1:]):
        intersection = (left.point + right.point + (right.value - left.value) / lipschitz) / 2
        vertices.append(min(max(intersection, left.point), right.point))
    x = np.array(sorted(vertices))
    return x, np.minimum.reduce([sample.value + lipschitz * np.abs(x - sample.point) for sample in points])


def envelope_chart(problem, result):
    aux = result.auxiliary
    outcome = aux.result
    first, second = (result.subjects.index(name) for name in aux.subjects)
    total = sum(aux.original_allocation)
    step_count = min(ENVELOPE_ITERATION, outcome.iterations)
    samples = (*outcome.initial_samples, *(step.sample for step in outcome.history[:step_count]))
    figure, axis = chart("Взвешенные баллы", f"Часы на предмет «{aux.subjects[0]}» в день {aux.day}")

    def objective(point):
        totals = list(result.expected_plan.subject_hours)
        totals[first] = aux.fixed_subject_hours[0] + point
        totals[second] = aux.fixed_subject_hours[1] + total - point
        return evaluate_totals(problem, totals).expected_score

    domain = np.linspace(0, total, 301)
    for label, style, points in (("Начальная ломаная", ":", outcome.initial_samples),
                                 (f"Ломаная после {step_count} итераций", "--", samples)):
        axis.plot(*envelope(points, aux.lipschitz), linestyle=style, label=label)
    axis.plot(domain, [objective(point) for point in domain], label="Целевая функция")
    axis.scatter([sample.point for sample in samples], [sample.value for sample in samples],
                 s=18, edgecolors="black", facecolors="white", zorder=3, label="Вычисленные точки")
    axis.set_xticks(np.linspace(0, total, 5))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
    axis.legend(loc="upper left")
    return figure


def sensitivity_chart(cases, x_label, digits):
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True)
    values = tuple(case.value for case in cases)
    score_series = tuple(zip(*(extrema(case.result) for case in cases)))
    for axis, scores, label, marker, style in zip(axes, score_series, ("Макс. ожидание", "Макс. гарантия"),
                                                 ("o", "s"), LINE_STYLES):
        axis.plot(values, scores, linestyle=style, marker=marker, markerfacecolor="white", markeredgecolor="black")
        axis.set_ylabel(f"{label}\nвзвешенные баллы")
        axis.axvline(values[len(values) // 2], linestyle=":", color="0.4", label="Базовый пример")
        axis.grid(axis="y", color="0.84", linewidth=0.7)
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
    axes[0].legend(loc="best")
    axes[-1].set_xticks(values, [number(value, digits) for value in values])
    axes[-1].set_xlabel(x_label)
    return figure


def save_figures(problem, baseline, guaranteed_run, time, difficulty):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.prop_cycle": matplotlib.cycler(color=["black"]),
        "legend.framealpha": 1, "legend.edgecolor": "0.65", "svg.fonttype": "none", "svg.hashsalt": "stage-e",
    }):
        figures = {
            "subject_hours": subject_hours_chart(baseline),
            "daily_load": daily_load_chart(problem, baseline),
            "strategy_comparison": comparison_chart(baseline),
            "saturation": saturation_chart(problem, baseline),
            "piyavskii_convergence": convergence_chart((baseline.auxiliary, guaranteed_run.auxiliary),
                                                      baseline.settings.epsilon),
            "piyavskii_envelope": envelope_chart(problem, baseline),
            "time_sensitivity": sensitivity_chart(time, "Дневной лимит первого дня, ч", 0),
            "difficulty_sensitivity": sensitivity_chart(difficulty, "Сложность билетов по математической статистике", 2),
        }
        for name, figure in figures.items():
            svg = FIGURES / f"{name}.svg"
            figure.savefig(FIGURES / f"{name}.png", dpi=200, facecolor="white")
            figure.savefig(svg, facecolor="white", metadata={"Date": None})
            svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                           encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true", help="вывести расчётные таблицы в Markdown")
    arguments = parser.parse_args()
    matplotlib.use("Agg")
    problem = load_problem(DATA / "example.json")
    baseline = solve(problem)
    guaranteed_run = solve(problem, auxiliary_criterion=Criterion.GUARANTEED)
    if baseline.auxiliary is None or guaranteed_run.auxiliary is None:
        raise RuntimeError("Для демонстрационного примера требуются результаты обеих вспомогательных подзадач.")
    small = load_problem(DATA / "small_example.json")
    small_result = solve(small)
    rows = exhaustive_small_example(small)
    time, difficulty = time_cases(problem, baseline), difficulty_cases(problem, baseline)
    save_results(problem, baseline, guaranteed_run, small, small_result, rows, time, difficulty)
    save_figures(problem, baseline, guaranteed_run, time, difficulty)
    if arguments.tables:
        print_baseline_tables(problem, baseline, guaranteed_run)
        print_small_table(rows, small_result)
        print_sensitivity_table(time, baseline, "$H_1$, ч", 0)
        print_sensitivity_table(difficulty, baseline, "$q_{2,2}=q_{2,4}$", 2)
        print_strategy_differences(baseline)
    else:
        print(f"Результаты записаны в {RESULTS.relative_to(ROOT)}, графики — в {FIGURES.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
