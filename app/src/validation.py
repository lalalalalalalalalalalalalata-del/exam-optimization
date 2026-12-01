"""Проверка входных данных и пяти ограничений этапа Б."""

from math import fsum, isclose, isfinite
from typing import Optional, Sequence

from .models import (
    ConstraintCheck,
    ConstraintReport,
    Criterion,
    Problem,
    Scenario,
    ScenarioResult,
    Subject,
)


class ValidationError(ValueError):
    """Некорректные данные с пояснением для пользователя."""


def finite_number(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValidationError(f"{label} должно быть числом.")
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValidationError(f"{label} выходит за числовой диапазон.") from error
    if not isfinite(numeric):
        raise ValidationError(f"{label} должно быть конечным числом.")
    return numeric


def validate_integer(value: object, label: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValidationError(f"{label} должно быть целым числом не меньше {minimum}.")


def validate_criterion(value: object) -> Criterion:
    try:
        return Criterion(value)
    except (ValueError, TypeError) as error:
        raise ValidationError("Критерий должен быть «avg» (ожидание) или «min» (гарантия).") from error


def _validate_number(
    value: object, label: str, lower: float, upper: Optional[float] = None,
    *, strict_lower: bool = False,
) -> None:
    numeric = finite_number(value, label)
    if numeric < lower or (strict_lower and numeric == lower):
        bound = "больше" if strict_lower else "не меньше"
        raise ValidationError(f"{label} должно быть {bound} {lower:g}.")
    if upper is not None and numeric > upper:
        raise ValidationError(f"{label} должно быть не больше {upper:g}.")


def _validate_name(name: object, label: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValidationError(f"{label} должно быть непустой строкой.")


def validate_problem(problem: Problem) -> None:
    if not isinstance(problem, Problem):
        raise ValidationError("Ожидается набор параметров задачи Problem.")
    if not isinstance(problem.daily_limits, (list, tuple)) or not problem.daily_limits:
        raise ValidationError("Дневные лимиты должны быть непустым списком часов.")
    for day, limit in enumerate(problem.daily_limits, 1):
        validate_integer(limit, f"Дневной лимит для дня {day}", 0)

    if not isinstance(problem.subjects, (list, tuple)) or not problem.subjects:
        raise ValidationError("Укажите хотя бы один предмет.")
    names: set[str] = set()
    for index, subject in enumerate(problem.subjects, 1):
        if not isinstance(subject, Subject):
            raise ValidationError(f"Предмет № {index} должен быть описан параметрами Subject.")
        _validate_name(subject.name, f"Название предмета № {index}")
        normalized = subject.name.strip().casefold()
        if normalized in names:
            raise ValidationError(f"Предмет «{subject.name}» указан повторно.")
        names.add(normalized)
        validate_integer(subject.exam_day, f"День экзамена по предмету «{subject.name}»", 1)
        if subject.exam_day > len(problem.daily_limits):
            raise ValidationError(f"День экзамена по предмету «{subject.name}» вне календаря.")
        label = f"по предмету «{subject.name}»"
        _validate_number(subject.initial_knowledge, f"Начальное знание {label}", 0, 100)
        _validate_number(subject.learning_rate, f"Значение скорости обучения {label}", 0, strict_lower=True)
        _validate_number(subject.weight, f"Значение веса {label}", 0, strict_lower=True)

    try:
        fsum(subject.weight * 100.0 for subject in problem.subjects)
    except OverflowError as error:
        raise ValidationError("Сумма взвешенных баллов выходит за числовой диапазон.") from error
    if any(not isfinite(subject.weight * 100.0) for subject in problem.subjects):
        raise ValidationError("Максимум взвешенных баллов выходит за числовой диапазон.")

    if not isinstance(problem.scenarios, (list, tuple)) or not problem.scenarios:
        raise ValidationError("Укажите хотя бы один общий сценарий.")
    for index, scenario in enumerate(problem.scenarios, 1):
        label = f"сценария № {index}"
        if not isinstance(scenario, Scenario):
            raise ValidationError(f"Описание {label} должно содержать параметры Scenario.")
        _validate_name(scenario.name, f"Название {label}")
        _validate_number(scenario.probability, f"Значение вероятности {label}", 0, 1)
        _validate_number(scenario.wellbeing, f"Значение множителя самочувствия {label}", 0, 1, strict_lower=True)
        if not isinstance(scenario.difficulty, (list, tuple)) or len(scenario.difficulty) != len(problem.subjects):
            raise ValidationError(f"Профиль {label} должен содержать сложность для каждого предмета.")
        for subject, difficulty in zip(problem.subjects, scenario.difficulty):
            _validate_number(difficulty, f"Значение сложности «{subject.name}» для {label}", 1)
    if not isclose(fsum(s.probability for s in problem.scenarios), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValidationError("Сумма вероятностей общих сценариев должна быть равна 1.")


def check_constraints(
    problem: Problem, schedule: Sequence[Sequence[float]], results: Sequence[ScenarioResult],
) -> ConstraintReport:
    """Проверить назначения и диапазон баллов по всем общим сценариям."""
    if not isinstance(schedule, (list, tuple)) or len(schedule) != len(problem.daily_limits):
        raise ValidationError("Расписание должно содержать строку для каждого дня.")
    violations: list[list[str]] = [[] for _ in range(5)]
    for day, (row, limit) in enumerate(zip(schedule, problem.daily_limits), 1):
        if not isinstance(row, (list, tuple)) or len(row) != len(problem.subjects):
            raise ValidationError(f"Строка дня {day} должна содержать часы для каждого предмета.")
        for subject, hours in zip(problem.subjects, row):
            label = f"День {day}, предмет «{subject.name}»"
            finite_number(hours, f"Количество часов ({label})")
            if hours < 0:
                violations[1].append(f"{label}: отрицательное время.")
            if day > subject.exam_day and hours != 0:
                violations[2].append(f"{label}: назначение после экзамена.")
            if type(hours) is not int:
                violations[4].append(f"{label}: время должно быть целым числом часов.")
        if sum(row) > limit:
            violations[0].append(f"День {day}: превышен лимит {limit} ч.")

    if len(results) != len(problem.scenarios):
        raise ValidationError("Требуются баллы для каждого общего сценария.")
    for result in results:
        if len(result.subject_scores) != len(problem.subjects):
            raise ValidationError(f"Сценарий «{result.name}» должен содержать баллы всех предметов.")
        for subject, score in zip(problem.subjects, result.subject_scores):
            if not isfinite(score) or not 0 <= score <= 100:
                violations[3].append(f"«{subject.name}», сценарий «{result.name}»: балл вне [0, 100].")

    checks = tuple(ConstraintCheck(i, not items, tuple(items)) for i, items in enumerate(violations, 1))
    return ConstraintReport(all(check.passed for check in checks), checks)
