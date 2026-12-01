"""Функция насыщения и оценка единого плана в общих сценариях."""

from math import exp, expm1, fsum
from typing import Sequence

from .models import Evaluation, Problem, Scenario, ScenarioResult, Subject


def exam_score(subject: Subject, hours: float, wellbeing: float, difficulty: float) -> float:
    """Значение R_is из этапа Б для допустимых параметров и T_i >= 0."""
    gap = 100.0 - subject.initial_knowledge
    # expm1 сохраняет малый прирост без вычитания почти равных чисел.
    learned_fraction = -expm1(-(subject.learning_rate * wellbeing) * hours)
    knowledge = subject.initial_knowledge + gap * learned_fraction
    return knowledge / difficulty


def weighted_score_slope(subject: Subject, hours: float, wellbeing: float, difficulty: float) -> float:
    """Величина w_i R'_is в указанной точке непрерывной задачи."""
    rate = subject.learning_rate * wellbeing
    gap = (100.0 - subject.initial_knowledge) * exp(-rate * hours)
    return (subject.weight * (gap / difficulty)) * rate


def scenario_scores(problem: Problem, totals: Sequence[float], scenario: Scenario) -> tuple[float, ...]:
    return tuple(
        exam_score(subject, hours, scenario.wellbeing, difficulty)
        for subject, hours, difficulty in zip(problem.subjects, totals, scenario.difficulty)
    )


def weighted_total(problem: Problem, scores: Sequence[float]) -> float:
    return fsum(subject.weight * score for subject, score in zip(problem.subjects, scores))


def summarize_totals(problem: Problem, scenario_totals: Sequence[float]) -> tuple[float, float]:
    expected = fsum(s.probability * score for s, score in zip(problem.scenarios, scenario_totals))
    return expected, min(scenario_totals)


def evaluate_totals(problem: Problem, totals: Sequence[float]) -> Evaluation:
    scenarios = []
    for scenario in problem.scenarios:
        scores = scenario_scores(problem, totals, scenario)
        scenarios.append(ScenarioResult(scenario.name, scenario.probability, scores, weighted_total(problem, scores)))
    expected, guaranteed = summarize_totals(problem, [result.weighted_total for result in scenarios])
    expected_subject_scores = tuple(
        fsum(result.probability * score for result, score in zip(scenarios, by_subject))
        for by_subject in zip(*(result.subject_scores for result in scenarios))
    )
    return Evaluation(expected, guaranteed, expected_subject_scores, tuple(scenarios))
