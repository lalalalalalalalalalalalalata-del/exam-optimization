"""Единая точка входа для двух точных расчётов и вспомогательной оценки."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from math import fsum, inf, isfinite, nextafter
from pathlib import Path
from time import perf_counter
from typing import Optional

from .bellman import (
    DEFAULT_MAX_STATES,
    DEFAULT_MAX_TRANSITIONS,
    BellmanResult,
    BellmanStats,
    solve_bellman,
)
from .data_io import load_problem, write_json
from .logger import export_calculation_log
from .models import ConstraintReport, Criterion, Evaluation, Hours, Problem, Schedule
from .objective import (
    evaluate_totals,
    exam_score,
    scenario_scores,
    summarize_totals,
    weighted_score_slope,
)
from .piyavskii import DEFAULT_MAX_ITERATIONS, PiyavskiiResult, maximize_piyavskii
from .validation import (
    ValidationError,
    check_constraints,
    finite_number,
    validate_criterion,
    validate_integer,
)

DEFAULT_EPSILON = 1e-4


@dataclass(frozen=True)
class SolverSettings:
    auxiliary_criterion: Criterion
    epsilon: float
    max_states: int
    max_transitions: int
    max_iterations: int


@dataclass(frozen=True)
class PlanResult:
    criterion: Criterion
    schedule: Schedule
    subject_hours: Hours
    objective_value: float
    evaluation: Evaluation
    constraints: ConstraintReport
    stats: BellmanStats


@dataclass(frozen=True)
class AuxiliaryResult:
    criterion: Criterion
    day: int
    subjects: tuple[str, str]
    original_allocation: tuple[int, int]
    fractional_allocation: tuple[float, float]
    fixed_subject_hours: tuple[int, int]
    lipschitz: float
    discrete_value: float
    improvement_upper_bound: float
    result: PiyavskiiResult
    elapsed_seconds: float


@dataclass(frozen=True)
class SolveResult:
    settings: SolverSettings
    subjects: tuple[str, ...]
    expected_plan: PlanResult
    guaranteed_plan: PlanResult
    auxiliary: Optional[AuxiliaryResult]
    auxiliary_message: str
    elapsed_seconds: float


def _evaluate_plan(problem: Problem, plan: BellmanResult) -> PlanResult:
    subject_hours = tuple(map(sum, zip(*plan.schedule)))
    if subject_hours != plan.subject_hours:
        raise RuntimeError("Часы восстановленного расписания расходятся с конечным состоянием Беллмана.")
    evaluation = evaluate_totals(problem, subject_hours)
    constraints = check_constraints(problem, plan.schedule, evaluation.scenarios)
    if not constraints.passed:
        reasons = [reason for check in constraints.checks for reason in check.violations]
        raise RuntimeError(f"Нарушены ограничения итогового расписания. {' '.join(reasons)}")
    return PlanResult(
        plan.criterion, plan.schedule, subject_hours, plan.objective_value,
        evaluation, constraints, plan.stats,
    )


def _select_pair(problem: Problem, schedule: Schedule) -> Optional[tuple[int, int, int]]:
    for day, allocation in enumerate(schedule, 1):
        active = (index for index, subject in enumerate(problem.subjects) if day <= subject.exam_day)
        for first, second in combinations(active, 2):
            if allocation[first] + allocation[second] > 0:
                return day, first, second
    return None


def _solve_auxiliary(
    problem: Problem, plan: PlanResult, pair: tuple[int, int, int], settings: SolverSettings,
) -> AuxiliaryResult:
    started = perf_counter()
    day, first, second = pair
    first_subject = problem.subjects[first]
    second_subject = problem.subjects[second]
    first_hours, second_hours = plan.schedule[day - 1][first], plan.schedule[day - 1][second]
    total_hours = first_hours + second_hours
    first_fixed = plan.subject_hours[first] - first_hours
    second_fixed = plan.subject_hours[second] - second_hours

    constants = []
    scenario_bounds = []
    for scenario in problem.scenarios:
        scores = scenario_scores(problem, plan.subject_hours, scenario)
        constants.append(fsum(
            subject.weight * score for index, (subject, score) in enumerate(zip(problem.subjects, scores))
            if index not in (first, second)
        ))
        scenario_bounds.append(
            weighted_score_slope(first_subject, first_fixed, scenario.wellbeing, scenario.difficulty[first])
            + weighted_score_slope(second_subject, second_fixed, scenario.wellbeing, scenario.difficulty[second])
        )
    if any(not isfinite(bound) for bound in scenario_bounds):
        raise ValidationError("Константа Липшица подзадачи выходит за числовой диапазон.")
    if plan.criterion is Criterion.EXPECTED:
        lipschitz = fsum(s.probability * bound for s, bound in zip(problem.scenarios, scenario_bounds))
    else:
        lipschitz = max(scenario_bounds)
    if lipschitz > 0:
        lipschitz = nextafter(lipschitz, inf)

    def objective(z: float) -> float:
        scenario_totals = []
        for scenario, constant in zip(problem.scenarios, constants):
            point_first = exam_score(first_subject, first_fixed + z, scenario.wellbeing, scenario.difficulty[first])
            point_second = exam_score(
                second_subject, second_fixed + (total_hours - z), scenario.wellbeing, scenario.difficulty[second],
            )
            scenario_totals.append(fsum((
                constant, first_subject.weight * point_first, second_subject.weight * point_second,
            )))
        expected, guaranteed = summarize_totals(problem, scenario_totals)
        return expected if plan.criterion is Criterion.EXPECTED else guaranteed

    result = maximize_piyavskii(
        objective, 0.0, total_hours, lipschitz, settings.epsilon, max_iterations=settings.max_iterations,
    )
    discrete_value = objective(first_hours)
    return AuxiliaryResult(
        plan.criterion, day, (first_subject.name, second_subject.name), (first_hours, second_hours),
        (result.point, total_hours - result.point), (first_fixed, second_fixed), lipschitz,
        discrete_value, max(0.0, result.upper_bound - discrete_value), result, perf_counter() - started,
    )


def solve(
    problem: Problem,
    *,
    auxiliary_criterion: Criterion = Criterion.EXPECTED,
    epsilon: float = DEFAULT_EPSILON,
    max_states: int = DEFAULT_MAX_STATES,
    max_transitions: int = DEFAULT_MAX_TRANSITIONS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> SolveResult:
    """Рассчитать и проверить оба расписания, затем оценить одну пару предметов."""
    started = perf_counter()
    auxiliary_criterion = validate_criterion(auxiliary_criterion)
    epsilon = finite_number(epsilon, "Значение точности")
    if epsilon <= 0:
        raise ValidationError("Точность вспомогательного расчёта должна быть положительной.")
    validate_integer(max_iterations, "Ограничение числа итераций", 0)
    settings = SolverSettings(auxiliary_criterion, epsilon, max_states, max_transitions, max_iterations)

    expected = _evaluate_plan(problem, solve_bellman(
        problem, Criterion.EXPECTED, max_states=max_states, max_transitions=max_transitions,
    ))
    guaranteed = _evaluate_plan(problem, solve_bellman(
        problem, Criterion.GUARANTEED, max_states=max_states, max_transitions=max_transitions,
    ))
    selected = expected if auxiliary_criterion is Criterion.EXPECTED else guaranteed
    pair = _select_pair(problem, selected.schedule)
    auxiliary = None
    if pair is None:
        note = "Для вспомогательного расчёта нет пары предметов с выделенным временем до экзаменов."
    else:
        try:
            auxiliary = _solve_auxiliary(problem, selected, pair, settings)
        except (ValidationError, OverflowError) as error:
            reason = str(error) if isinstance(error, ValidationError) else "Превышен числовой диапазон."
            note = f"Вспомогательный расчёт не выполнен. {reason}"
        else:
            messages = {
                "converged": "Пиявский достиг заданной точности.",
                "iteration_limit": "Пиявский остановлен по лимиту итераций.",
                "precision_limit": "Пиявский остановлен на пределе машинной точности.",
            }
            note = messages[auxiliary.result.status]

    return SolveResult(
        settings, tuple(subject.name for subject in problem.subjects), expected, guaranteed,
        auxiliary, note, perf_counter() - started,
    )


def _print_summary(result: SolveResult) -> None:
    print("Критерий                   Ожидание          Гарантия         Состояния   Переходы")
    for label, plan in (("Ожидание", result.expected_plan), ("Гарантия", result.guaranteed_plan)):
        print(
            f"{label:<24}{plan.evaluation.expected_score:>12.8f}"
            f"{plan.evaluation.guaranteed_score:>18.8f}"
            f"{plan.stats.processed_states:>16}{plan.stats.transitions:>11}"
        )
        print(f"  Часы по предметам: {plan.subject_hours}. Ограничения: 5 из 5.")
    print(result.auxiliary_message)
    if result.auxiliary is not None:
        auxiliary = result.auxiliary
        print(
            f"  День {auxiliary.day}. Итераций: {auxiliary.result.iterations}. "
            f"Зазор: {auxiliary.result.error_bound:.8g} балла."
        )
    print(f"Время расчёта: {result.elapsed_seconds:.6f} с.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Распределение времени подготовки к экзаменам.")
    parser.add_argument("input", type=Path, help="входной JSON с календарём и сценариями")
    parser.add_argument("--output", type=Path, help="путь для экспорта результата")
    parser.add_argument("--log", type=Path, help="путь для экспорта журнала")
    parser.add_argument("--auxiliary-criterion", choices=[c.value for c in Criterion], default="avg")
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON, help="точность Пиявского")
    parser.add_argument("--max-states", type=int, default=DEFAULT_MAX_STATES, help="лимит состояний Беллмана")
    parser.add_argument("--max-transitions", type=int, default=DEFAULT_MAX_TRANSITIONS, help="лимит переходов Беллмана")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS, help="лимит итераций Пиявского")
    arguments = parser.parse_args()
    try:
        paths = [path.resolve() for path in (arguments.input, arguments.output, arguments.log) if path is not None]
        if len(set(paths)) != len(paths):
            raise ValidationError("Входной файл, результат и журнал должны иметь разные пути.")
        problem = load_problem(arguments.input)
        result = solve(
            problem, auxiliary_criterion=Criterion(arguments.auxiliary_criterion), epsilon=arguments.epsilon,
            max_states=arguments.max_states, max_transitions=arguments.max_transitions,
            max_iterations=arguments.max_iterations,
        )
        if arguments.output is not None:
            write_json(arguments.output, result)
        if arguments.log is not None:
            export_calculation_log(arguments.log, problem, result)
    except (ValidationError, RuntimeError) as error:
        parser.exit(2, f"Ошибка расчёта. {error}\n")
    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
