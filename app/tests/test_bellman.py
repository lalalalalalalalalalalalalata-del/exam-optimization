from dataclasses import replace
from itertools import product
from math import exp, log
from pathlib import Path

import pytest

from app.src.bellman import SearchLimitError, solve_bellman
from app.src.data_io import load_problem
from app.src.models import Criterion, Problem, Scenario, Subject


DATA = Path(__file__).resolve().parents[1] / "data"


def small_problem():
    return load_problem(DATA / "small_example.json")


def crossed_scenarios_problem():
    return Problem(
        (Subject("Первый", 2, 20, log(2), 1.5), Subject("Второй", 3, 10, log(2), 1)),
        (2, 0, 1),
        (Scenario("Сложнее первый", 0.3, 1, (2, 1)),
         Scenario("Сложнее второй", 0.7, 0.75, (1, 3))),
    )


def enumerate_schedules(problem):
    subject_count = len(problem.subjects)
    # Полное декартово произведение с фильтрацией без слоёв и рекурсии Беллмана.
    for schedule in product(*(product(range(limit + 1), repeat=subject_count)
                              for limit in problem.daily_limits)):
        if all(
            sum(row) <= limit and all(day <= subject.exam_day or hours == 0
                                      for subject, hours in zip(problem.subjects, row))
            for day, (row, limit) in enumerate(zip(schedule, problem.daily_limits), 1)
        ):
            yield schedule


def score_schedule(problem, schedule, criterion):
    totals = tuple(map(sum, zip(*schedule)))
    scores = [
        sum(
            subject.weight / difficulty
            * (100 - (100 - subject.initial_knowledge) * exp(-subject.learning_rate * scenario.wellbeing * hours))
            for subject, difficulty, hours in zip(problem.subjects, scenario.difficulty, totals)
        )
        for scenario in problem.scenarios
    ]
    if criterion is Criterion.GUARANTEED:
        return min(scores)
    return sum(scenario.probability * score for scenario, score in zip(problem.scenarios, scores))


@pytest.mark.parametrize(
    ("criterion", "score", "schedule", "totals"),
    [
        (Criterion.EXPECTED, 121.51626282, ((1, 0), (0, 1)), (1, 1)),
        (Criterion.GUARANTEED, 105.03432125, ((0, 1), (0, 1)), (0, 2)),
    ],
    ids=("expected", "guaranteed"),
)
def test_small_example_matches_documented_optimum(criterion, score, schedule, totals):
    result = solve_bellman(small_problem(), criterion)

    assert result.criterion is criterion
    # Эталоны округлены до восьми знаков. Этап Б устанавливает допуск в 10⁻⁶ балла.
    assert result.objective_value == pytest.approx(score, abs=1e-6, rel=0)
    assert result.schedule == schedule
    assert result.subject_hours == totals


@pytest.mark.parametrize("criterion", list(Criterion), ids=("expected", "guaranteed"))
@pytest.mark.parametrize("make_problem", [small_problem, crossed_scenarios_problem], ids=("small", "crossed"))
def test_matches_independent_exhaustive_search(make_problem, criterion):
    problem = make_problem()
    feasible = tuple(enumerate_schedules(problem))
    best = max(score_schedule(problem, schedule, criterion) for schedule in feasible)

    result = solve_bellman(problem, criterion)

    assert result.schedule in feasible
    assert all(type(hours) is int for row in result.schedule for hours in row)
    assert tuple(map(sum, zip(*result.schedule))) == result.subject_hours
    assert score_schedule(problem, result.schedule, criterion) == pytest.approx(best, abs=1e-10, rel=0)
    assert result.objective_value == pytest.approx(best, abs=1e-10, rel=0)


@pytest.mark.parametrize("criterion", list(Criterion), ids=("expected", "guaranteed"))
def test_zero_daily_limits_leave_only_initial_knowledge(criterion):
    problem = replace(crossed_scenarios_problem(), daily_limits=(0, 0, 0))
    result = solve_bellman(problem, criterion)

    assert result.schedule == ((0, 0), (0, 0), (0, 0))
    assert result.subject_hours == (0, 0)
    assert result.objective_value == pytest.approx(score_schedule(problem, result.schedule, criterion), abs=1e-12)


@pytest.mark.parametrize("criterion", list(Criterion), ids=("expected", "guaranteed"))
def test_single_subject_uses_available_hours_through_exam_day(criterion):
    problem = Problem(
        (Subject("Один предмет", 2, 20, log(2), 1),), (2, 1, 5), (Scenario("Один сценарий", 1, 1, (1,)),),
    )
    result = solve_bellman(problem, criterion)

    assert result.schedule == ((2,), (1,), (0,))
    assert result.subject_hours == (3,)
    assert result.objective_value == pytest.approx(90, abs=1e-12, rel=0)


def test_lexicographically_first_schedule_when_totals_are_tied():
    problem = Problem(
        (Subject("Первый", 2, 0, log(2), 1), Subject("Второй", 2, 0, log(2), 1)),
        (1, 1), (Scenario("Общий", 1, 1, (1, 1)),),
    )

    assert solve_bellman(problem, Criterion.EXPECTED).schedule == ((0, 1), (1, 0))


def test_positive_gain_below_one_ulp_of_100_is_not_treated_as_a_tie():
    problem = Problem((Subject("Предмет", 1, 0, 1e-18, 1),), (1,), (Scenario("Общий", 1, 1, (1,)),))
    result = solve_bellman(problem, Criterion.EXPECTED)

    assert result.schedule == ((1,),)
    assert result.objective_value == pytest.approx(1e-16, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_states": 1}, "лимит состояний"),
        ({"max_transitions": 1}, "лимит переходов .* при построении"),
        ({"max_transitions": 9}, "лимит переходов .* на обратном проходе"),
    ],
    ids=("states", "forward-transitions", "backward-transitions"),
)
def test_search_limit_stops_without_an_optimum(limits, message):
    with pytest.raises(SearchLimitError, match=message):
        solve_bellman(small_problem(), Criterion.EXPECTED, **limits)
