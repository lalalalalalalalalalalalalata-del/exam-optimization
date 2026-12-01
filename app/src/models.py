"""Входные данные и результаты расчёта на часовой сетке."""

from dataclasses import dataclass
from enum import Enum

Hours = tuple[int, ...]
Schedule = tuple[Hours, ...]  # Строка соответствует дню, столбец — предмету.


class Criterion(str, Enum):
    EXPECTED = "avg"
    GUARANTEED = "min"


@dataclass(frozen=True)
class Subject:
    name: str
    exam_day: int
    initial_knowledge: float
    learning_rate: float
    weight: float


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float
    wellbeing: float
    difficulty: tuple[float, ...]


@dataclass(frozen=True)
class Problem:
    subjects: tuple[Subject, ...]
    daily_limits: Hours
    scenarios: tuple[Scenario, ...]


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    probability: float
    subject_scores: tuple[float, ...]
    weighted_total: float


@dataclass(frozen=True)
class Evaluation:
    expected_score: float
    guaranteed_score: float
    expected_subject_scores: tuple[float, ...]
    scenarios: tuple[ScenarioResult, ...]


@dataclass(frozen=True)
class ConstraintCheck:
    number: int
    passed: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class ConstraintReport:
    passed: bool
    checks: tuple[ConstraintCheck, ...]
