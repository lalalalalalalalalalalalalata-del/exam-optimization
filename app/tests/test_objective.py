from math import log

import pytest

from app.src.models import Problem, Scenario, Subject
from app.src.objective import (
    evaluate_totals,
    exam_score,
    scenario_scores,
    summarize_totals,
    weighted_score_slope,
    weighted_total,
)


def test_exponential_saturation_at_analytic_points():
    subject = Subject("Предмет", 1, 20, log(2), 1.5)

    # При u = 0,5 пробелы сокращаются вдвое за два часа. q = 2 делит результат пополам.
    assert [exam_score(subject, hours, 0.5, 2) for hours in (0, 2, 4, 6)] == pytest.approx(
        [10, 30, 40, 45], abs=1e-12, rel=0,
    )
    assert weighted_score_slope(subject, 2, 0.5, 2) == pytest.approx(15 * log(2), abs=1e-12, rel=0)


def test_marginal_gain_decreases_with_every_additional_hour():
    subject = Subject("Предмет", 1, 35, log(2), 1)
    scores = [exam_score(subject, hours, 1, 1) for hours in range(6)]
    gains = [later - earlier for earlier, later in zip(scores, scores[1:])]

    assert gains == pytest.approx([65 / 2**index for index in range(1, 6)], abs=1e-12, rel=0)
    assert all(earlier > later > 0 for earlier, later in zip(gains, gains[1:]))


@pytest.mark.parametrize("difficulty", [1, 1.25, 3], ids=("normal", "hard", "very-hard"))
def test_exam_scores_remain_in_range_including_saturation(difficulty):
    unprepared = Subject("Первый", 1, 0, 0.12, 1)
    prepared = Subject("Второй", 1, 100, 0.12, 1)

    assert exam_score(unprepared, 0, 1, difficulty) == 0
    assert 0 < exam_score(unprepared, 1, 0.8, difficulty) < 100 / difficulty
    assert exam_score(unprepared, 10_000, 1, difficulty) == 100 / difficulty
    assert exam_score(prepared, 0, 0.8, difficulty) == 100 / difficulty
    assert exam_score(prepared, 10_000, 0.8, difficulty) == 100 / difficulty


def test_tiny_initial_knowledge_and_learning_gain_are_preserved():
    subject = Subject("Предмет", 1, 1e-16, 1e-18, 1)

    assert exam_score(subject, 0, 1, 1) == subject.initial_knowledge
    # Остаток линейного разложения экспоненты при kT = 10⁻¹⁸ меньше 10⁻³³ балла.
    assert exam_score(subject, 1, 1, 1) == pytest.approx(2e-16, rel=1e-14, abs=0)


def crossing_problem():
    return Problem(
        (Subject("Первый", 1, 80, 0.1, 1.5), Subject("Второй", 1, 60, 0.2, 0.5)),
        (1,),
        (Scenario("Сложнее первый", 0.25, 1, (2, 1)), Scenario("Сложнее второй", 0.75, 1, (1, 3))),
    )


def test_expected_score_and_subject_weights_with_hand_calculated_totals():
    problem = crossing_problem()
    scenario_one, scenario_two = problem.scenarios

    assert scenario_scores(problem, (0, 0), scenario_one) == (40, 60)
    assert scenario_scores(problem, (0, 0), scenario_two) == (80, 20)
    assert weighted_total(problem, (40, 60)) == 90
    assert weighted_total(problem, (80, 20)) == 130

    evaluation = evaluate_totals(problem, (0, 0))
    assert evaluation.expected_subject_scores == (70, 30)
    assert evaluation.expected_score == 120
    assert tuple(result.weighted_total for result in evaluation.scenarios) == (90, 130)


def test_guarantee_uses_a_single_common_scenario():
    problem = crossing_problem()
    evaluation = evaluate_totals(problem, (0, 0))

    # Предметные минимумы 40 и 20 принадлежат разным сценариям. Их взвешенная сумма равна 70.
    assert evaluation.guaranteed_score == 90 > weighted_total(problem, (40, 20))


def test_zero_probability_scenario_still_counts_for_the_guarantee():
    problem = Problem(
        (Subject("Предмет", 1, 80, 0.1, 1),), (1,),
        (Scenario("Наблюдаемый", 1, 1, (1,)), Scenario("Худший допустимый", 0, 1, (2,))),
    )

    assert summarize_totals(problem, (80, 40)) == (80, 40)
