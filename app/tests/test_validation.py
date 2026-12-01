from dataclasses import replace
from math import nan

import pytest

from app.src.models import Problem, Scenario, ScenarioResult, Subject
from app.src.validation import ValidationError, check_constraints, validate_problem


@pytest.fixture
def problem():
    return Problem(
        (Subject("Первый", 1, 50, 0.1, 1), Subject("Второй", 2, 60, 0.2, 1.5)),
        (2, 1), (Scenario("Общий", 1, 0.8, (1, 1.25)),),
    )


def test_accepts_valid_plan_with_unused_time_and_exam_day_preparation(problem):
    results = (ScenarioResult("Общий", 1, (0, 100), 150),)

    validate_problem(problem)
    report = check_constraints(problem, ((1, 0), (0, 1)), results)

    assert report.passed
    assert tuple(check.number for check in report.checks) == (1, 2, 3, 4, 5)
    assert all(check.passed and not check.violations for check in report.checks)


@pytest.mark.parametrize("limit", [-1, 1.5, 1.0, True], ids=("negative", "fraction", "float", "boolean"))
def test_daily_limit_requires_a_nonnegative_integer(problem, limit):
    with pytest.raises(ValidationError, match="Дневной лимит для дня 1.*целым числом"):
        validate_problem(replace(problem, daily_limits=(limit, 1)))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"exam_day": 0}, "День экзамена.*целым числом"),
        ({"exam_day": 3}, "День экзамена.*вне календаря"),
        ({"exam_day": 1.5}, "День экзамена.*целым числом"),
        ({"initial_knowledge": -1}, "Начальное знание"),
        ({"initial_knowledge": 101}, "Начальное знание"),
        ({"learning_rate": 0}, "скорости обучения"),
        ({"learning_rate": nan}, "скорости обучения.*конечным"),
        ({"weight": -1}, "Значение веса"),
    ],
    ids=("day-zero", "day-outside", "day-fraction", "low-knowledge", "high-knowledge", "zero-rate", "nan-rate", "weight"),
)
def test_rejects_invalid_subject_parameters(problem, changes, message):
    first, second = problem.subjects
    with pytest.raises(ValidationError, match=message):
        validate_problem(replace(problem, subjects=(replace(first, **changes), second)))


def test_rejects_empty_subject_list(problem):
    with pytest.raises(ValidationError, match="хотя бы один предмет"):
        validate_problem(replace(problem, subjects=()))


def test_rejects_duplicate_subject_names_with_case_and_whitespace_variations(problem):
    first, second = problem.subjects
    with pytest.raises(ValidationError, match="указан повторно"):
        validate_problem(replace(problem, subjects=(first, replace(second, name="  пЕРВЫЙ  "))))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"probability": -0.01}, "вероятности"),
        ({"probability": 1.01}, "вероятности"),
        ({"probability": 0.9}, "Сумма вероятностей"),
        ({"wellbeing": 0}, "самочувствия"),
        ({"wellbeing": 1.1}, "самочувствия"),
        ({"difficulty": (0.9, 1)}, "Значение сложности"),
        ({"difficulty": (1,)}, "сложность для каждого предмета"),
    ],
    ids=("negative-probability", "probability-over-one", "probability-sum", "zero-wellbeing", "high-wellbeing",
         "difficulty-below-one", "profile-size"),
)
def test_rejects_invalid_scenario_parameters(problem, changes, message):
    scenario = replace(problem.scenarios[0], **changes)
    with pytest.raises(ValidationError, match=message):
        validate_problem(replace(problem, scenarios=(scenario,)))


@pytest.mark.parametrize(
    ("schedule", "scores", "number", "message"),
    [
        (((2, 1), (0, 1)), (40, 50), 1, "превышен лимит"),
        (((-1, 1), (0, 1)), (40, 50), 2, "отрицательное время"),
        (((1, 0), (1, 0)), (40, 50), 3, "после экзамена"),
        (((1, 0), (0, 1)), (40, 101), 4, "балл вне"),
        (((0.5, 1), (0, 1)), (40, 50), 5, "целым числом часов"),
    ],
    ids=("daily-budget", "negative-hours", "after-exam", "score-range", "hour-grid"),
)
def test_reports_the_specific_violated_constraint(problem, schedule, scores, number, message):
    results = (ScenarioResult("Общий", 1, scores, 0),)
    report = check_constraints(problem, schedule, results)

    assert not report.passed
    failed, = (check for check in report.checks if not check.passed)
    assert failed.number == number
    assert message in failed.violations[0]


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        (((1, 0),), "строку для каждого дня"),
        (((1,), (0, 1)), "часы для каждого предмета"),
        ((("час", 0), (0, 1)), "должно быть числом"),
    ],
    ids=("row-count", "column-count", "nonnumeric-hours"),
)
def test_rejects_malformed_schedule(problem, schedule, message):
    with pytest.raises(ValidationError, match=message):
        check_constraints(problem, schedule, (ScenarioResult("Общий", 1, (40, 50), 115),))
