"""Точный расчёт расписания по конечным слоям достижимых состояний."""

from dataclasses import dataclass
from time import perf_counter
from typing import Iterator, Optional

from .models import Criterion, Hours, Problem, Schedule
from .objective import scenario_scores, summarize_totals, weighted_total
from .validation import validate_criterion, validate_integer, validate_problem

DEFAULT_MAX_STATES = 200_000
DEFAULT_MAX_TRANSITIONS = 5_000_000


class SearchLimitError(RuntimeError):
    """Поиск прерван без сертификата дискретного оптимума."""


@dataclass(frozen=True)
class BellmanStats:
    states_by_day: tuple[int, ...]
    processed_states: int
    transitions: int
    reachability_transitions: int
    backward_transitions: int
    elapsed_seconds: float


@dataclass(frozen=True)
class BellmanResult:
    criterion: Criterion
    schedule: Schedule
    subject_hours: Hours
    objective_value: float
    stats: BellmanStats


def _daily_actions(
    subject_count: int, active_subjects: tuple[int, ...], limit: int,
) -> Iterator[Hours]:
    """Лексикографический обход целых распределений без их накопления в памяти."""
    allocation = [0] * subject_count
    used = 0
    while True:
        yield tuple(allocation)
        # Увеличиваем правую доступную компоненту. При исчерпании
        # бюджета обнуляем её и переносим изменение влево.
        for index in reversed(active_subjects):
            if used < limit:
                allocation[index] += 1
                used += 1
                break
            used -= allocation[index]
            allocation[index] = 0
        else:
            return


def _next_state(state: Hours, allocation: Hours) -> Hours:
    return tuple(hours + added for hours, added in zip(state, allocation))


def solve_bellman(
    problem: Problem,
    criterion: Criterion,
    *,
    max_states: int = DEFAULT_MAX_STATES,
    max_transitions: int = DEFAULT_MAX_TRANSITIONS,
) -> BellmanResult:
    """Максимизировать выбранный критерий и восстановить целочасовой план."""
    started = perf_counter()
    validate_problem(problem)
    criterion = validate_criterion(criterion)
    validate_integer(max_states, "Ограничение числа состояний", 1)
    validate_integer(max_transitions, "Ограничение числа переходов", 1)

    subject_count = len(problem.subjects)
    initial = (0,) * subject_count
    active_by_day = [
        tuple(index for index, subject in enumerate(problem.subjects) if day <= subject.exam_day)
        for day in range(1, len(problem.daily_limits) + 1)
    ]

    # Ключ слоя — полный вектор накопленных часов. Значение указывает
    # на предшественника первого (лексикографически минимального) пути.
    predecessors: list[dict[Hours, Optional[Hours]]] = [{initial: None}]
    processed_states = 1
    transitions = 0
    for day_index, limit in enumerate(problem.daily_limits):
        reachable: dict[Hours, Optional[Hours]] = {}
        day = day_index + 1
        for state in predecessors[-1]:
            for allocation in _daily_actions(subject_count, active_by_day[day_index], limit):
                transitions += 1
                if transitions > max_transitions:
                    raise SearchLimitError(
                        f"Беллман: превышен лимит переходов ({max_transitions}) "
                        f"при построении достижимых состояний за день {day}."
                    )
                successor = _next_state(state, allocation)
                if successor not in reachable:
                    processed_states += 1
                    if processed_states > max_states:
                        raise SearchLimitError(
                            f"Беллман: превышен лимит состояний ({max_states}) "
                            f"при построении достижимых состояний за день {day}."
                        )
                    reachable[successor] = state
        predecessors.append(reachable)

    reachability_transitions = transitions
    # Наряду со значением V храним конечный вектор, реализующий это значение.
    # Поэтому после обратного прохода достаточно пройти по предшественникам.
    future_values: dict[Hours, tuple[float, Hours]] = {}
    for terminal in predecessors[-1]:
        scenario_totals = [
            weighted_total(problem, scenario_scores(problem, terminal, scenario))
            for scenario in problem.scenarios
        ]
        expected, guaranteed = summarize_totals(problem, scenario_totals)
        value = expected if criterion is Criterion.EXPECTED else guaranteed
        future_values[terminal] = (value, terminal)

    for day_index in reversed(range(len(problem.daily_limits))):
        current_values: dict[Hours, tuple[float, Hours]] = {}
        for state in predecessors[day_index]:
            best: Optional[tuple[float, Hours]] = None
            for allocation in _daily_actions(
                subject_count, active_by_day[day_index], problem.daily_limits[day_index],
            ):
                transitions += 1
                if transitions > max_transitions:
                    raise SearchLimitError(
                        f"Беллман: превышен лимит переходов ({max_transitions}) "
                        f"на обратном проходе для дня {day_index + 1}."
                    )
                successor = _next_state(state, allocation)
                candidate = future_values[successor]
                if best is None or candidate[0] > best[0]:
                    best = candidate
            # Нулевое управление обеспечивает хотя бы одного преемника.
            if best is None:
                raise RuntimeError("В достижимом состоянии отсутствует допустимое назначение.")
            current_values[state] = best
        future_values = current_values

    objective, terminal = future_values[initial]
    state = terminal
    reverse_schedule = []
    for layer in reversed(predecessors[1:]):
        previous = layer[state]
        if previous is None:
            raise RuntimeError("При восстановлении расписания потерян предшественник.")
        reverse_schedule.append(tuple(current - old for current, old in zip(state, previous)))
        state = previous

    stats = BellmanStats(
        tuple(map(len, predecessors)), processed_states, transitions,
        reachability_transitions, transitions - reachability_transitions, perf_counter() - started,
    )
    return BellmanResult(criterion, tuple(reversed(reverse_schedule)), terminal, objective, stats)
