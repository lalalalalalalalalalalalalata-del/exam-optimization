"""Графики по данным математического ядра."""

from textwrap import fill
from typing import Optional

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from app.src.models import Problem, Scenario
from app.src.objective import exam_score
from app.src.solver import AuxiliaryResult, PlanResult, SolveResult

INK = "#26384B"
MUTED = "#536477"
BLUE = "#34536E"
SLATE = "#8798AA"
GRID = "#E8EDF2"
PALETTE = (BLUE, "#67838A", "#967661", "#777695", "#5B735F", "#7A665E")


def _axes(height: float = 3.2) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(7.1, height), layout="constrained", facecolor="white", dpi=125)
    ax = figure.subplots()
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
    return figure, ax


def _grid(ax: Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.85)


def _label(ax: Axes, *, x: str = "", y: str = "") -> None:
    ax.set_xlabel(x, color=MUTED, fontsize=10)
    ax.set_ylabel(y, color=MUTED, fontsize=10)


def _legend(ax: Axes, **options) -> None:
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, **options)


def _locale(value: float, precision: int = 2) -> str:
    return f"{value:.{precision}f}".replace(".", ",")


def subject_hours_chart(names: tuple[str, ...], plan: PlanResult) -> Figure:
    figure, ax = _axes(max(3.0, len(names) * 0.39 + 0.95))
    _grid(ax, "x")
    bars = ax.barh(
        list(range(len(names))), plan.subject_hours, height=0.52, color=BLUE,
    )
    ax.set_yticks(range(len(names)), labels=[fill(name, 25) for name in names])
    ax.invert_yaxis()
    ax.bar_label(bars, padding=6, fontsize=10, color=INK)
    ax.set_xlim(0, max(1.0, max(plan.subject_hours) * 1.20))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    _label(ax, x="Часы подготовки")
    return figure


def daily_load_chart(problem: Problem, plan: PlanResult) -> Figure:
    figure, ax = _axes()
    _grid(ax)
    days = np.arange(1, len(plan.schedule) + 1)
    used = [sum(row) for row in plan.schedule]
    ax.bar(days, used, width=0.60, color=BLUE, label="Запланировано")
    ax.plot(days, problem.daily_limits, color=SLATE, linestyle="--", marker="o",
            markersize=3.0, linewidth=1.6, label="Доступно")
    ax.set_ylim(0, max(1, max(problem.daily_limits) * 1.23))
    if len(days) <= 16:
        ax.set_xticks(days)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    _label(ax, x="День подготовки", y="Часы")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
    return figure


def comparison_chart(result: SolveResult) -> Figure:
    figure, ax = _axes()
    _grid(ax)
    categories = np.arange(2)
    width = 0.30
    expected = result.expected_plan.evaluation
    guaranteed = result.guaranteed_plan.evaluation
    for offset, evaluation, color, label in (
        (-width / 2, expected, BLUE, "План по ожиданию"),
        (width / 2, guaranteed, SLATE, "План по гарантии"),
    ):
        scores = [evaluation.expected_score, evaluation.guaranteed_score]
        bars = ax.bar(categories + offset, scores, width, color=color, label=label)
        ax.bar_label(bars, labels=[_locale(value) for value in scores], padding=4, color=INK, fontsize=9)
    ax.set_xticks(categories, labels=["Ожидаемый результат", "Гарантированный результат"])
    ax.set_ylim(0, max(1, expected.expected_score * 1.18, guaranteed.guaranteed_score * 1.18))
    _label(ax, y="Взвешенные баллы")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    return figure


def saturation_chart(problem: Problem, plan: PlanResult, scenario: Scenario) -> Figure:
    figure, ax = _axes(3.6)
    _grid(ax)
    for index, (subject, difficulty, planned) in enumerate(
        zip(problem.subjects, scenario.difficulty, plan.subject_hours)
    ):
        hours = np.linspace(0, sum(problem.daily_limits[:subject.exam_day]), 160)
        scores = [exam_score(subject, hour, scenario.wellbeing, difficulty) for hour in hours]
        color = PALETTE[index % len(PALETTE)]
        ax.plot(hours, scores, color=color, linewidth=2, label=fill(subject.name, 28))
        value = exam_score(subject, planned, scenario.wellbeing, difficulty)
        ax.scatter(planned, value, color=color, edgecolor="white", linewidth=1, s=35, zorder=4)
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    _label(ax, x="Часы подготовки по предмету", y="Балл экзамена")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(2, len(problem.subjects)))
    return figure


def convergence_chart(auxiliary: AuxiliaryResult, epsilon: float) -> Figure:
    figure, ax = _axes()
    _grid(ax)
    result = auxiliary.result
    iterations = [step.iteration for step in result.history] or [0]
    gaps = [step.error_bound for step in result.history] or [result.error_bound]
    if min(gaps) > 0:
        ax.set_yscale("log")
    ax.plot(iterations, gaps, color=BLUE, linewidth=1.8, label="Фактический зазор",
            marker="o" if len(iterations) == 1 else None)
    ax.axhline(epsilon, color=SLATE, linestyle="--", linewidth=1.5, label="Заданная точность")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    _label(ax, x="Итерация", y="Зазор, баллы")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
    return figure


def envelope_chart(auxiliary: AuxiliaryResult, iteration: Optional[int] = None) -> Figure:
    figure, ax = _axes(3.6)
    _grid(ax)
    result = auxiliary.result
    steps = result.history[:iteration] if iteration is not None else result.history
    samples = (*result.initial_samples, *(step.sample for step in steps))
    points = [sample.point for sample in samples]
    values = [sample.value for sample in samples]
    domain = np.unique(np.concatenate((np.linspace(0, sum(auxiliary.original_allocation), 480), points)))
    # Показываем U(z) по готовым точкам ядра, без поиска нового решения.
    envelope = np.full(domain.shape, np.inf)
    for point, value in zip(points, values):
        np.minimum(envelope, value + auxiliary.lipschitz * np.abs(domain - point), out=envelope)
    ax.plot(domain, envelope, color=BLUE, linewidth=1.9, label="Верхняя ломаная")
    ax.scatter(points, values, color=INK, s=15, zorder=4, label="Вычисленные точки")
    ax.axhline(max(values), color=SLATE, linestyle="--", linewidth=1.2, label="Лучшее значение")
    _label(ax, x=f"Часы на предмет «{fill(auxiliary.subjects[0], 38)}»", y="Взвешенные баллы")
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3)
    return figure
