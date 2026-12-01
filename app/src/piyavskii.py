"""Максимизация одномерной липшицевой функции методом ломаных Пиявского."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import fsum, inf, isfinite, nextafter, ulp
from typing import Callable

from .validation import ValidationError, finite_number, validate_integer

DEFAULT_MAX_ITERATIONS = 10_000


@dataclass(frozen=True)
class Sample:
    point: float
    value: float


@dataclass(frozen=True)
class PiyavskiiStep:
    iteration: int
    sample: Sample
    best: Sample
    upper_bound: float
    error_bound: float


@dataclass(frozen=True)
class PiyavskiiResult:
    point: float
    value: float
    upper_bound: float
    error_bound: float
    iterations: int
    converged: bool
    status: str
    initial_samples: tuple[Sample, ...]
    history: tuple[PiyavskiiStep, ...]


@dataclass(frozen=True)
class _Interval:
    left: Sample
    right: Sample
    next_point: float
    upper_bound: float


def _half_up(value: float) -> float:
    half = value / 2
    return nextafter(half, inf) if 2 * half < value else half


def _make_interval(left: Sample, right: Sample, lipschitz: float) -> _Interval:
    width = right.point - left.point
    variation = lipschitz * width
    change = right.value - left.value
    if not isfinite(variation) or not isfinite(change):
        raise ValidationError("Размах функции или липшицевой оценки выходит за числовой диапазон.")
    if abs(change) > variation:
        tolerance = 4 * max(ulp(left.value), ulp(right.value), ulp(variation))
        if abs(change) - variation > tolerance:
            raise ValidationError("Константа Липшица слишком мала для вычисленных значений функции.")

    # Пересечение двух верхних прямых с наклонами +L и −L.
    ratio = max(-1.0, min(1.0, change / variation)) if variation else 0.0
    point = left.point + width * ((1.0 + ratio) / 2.0)
    # Высота пересечения равна (F(a) + F(b) + L(b − a))/2.
    # Округление вверх сохраняет верхнюю оценку при вычислении в float.
    width_up = nextafter(width, inf)
    variation_up = nextafter(lipschitz * width_up, inf)
    try:
        height = fsum((_half_up(left.value), _half_up(right.value), _half_up(variation_up)))
    except OverflowError as error:
        raise ValidationError("Верхняя граница Пиявского выходит за числовой диапазон.") from error
    upper = max(left.value, right.value, nextafter(height, inf))
    if not isfinite(upper):
        raise ValidationError("Верхняя граница Пиявского выходит за числовой диапазон.")
    return _Interval(left, right, point, upper)


def maximize_piyavskii(
    function: Callable[[float], float], left: float, right: float, lipschitz: float,
    epsilon: float, *, max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> PiyavskiiResult:
    """Вернуть лучшую точку и зазор до верхней границы глобального максимума."""
    if not callable(function):
        raise ValidationError("Целевая функция должна быть вызываемой.")
    left = finite_number(left, "Значение левой границы")
    right = finite_number(right, "Значение правой границы")
    lipschitz = finite_number(lipschitz, "Значение константы Липшица")
    epsilon = finite_number(epsilon, "Значение точности")
    validate_integer(max_iterations, "Ограничение числа итераций", 0)
    if left > right or not isfinite(right - left):
        raise ValidationError("Интервал поиска должен иметь конечную неотрицательную длину.")
    if lipschitz < 0 or epsilon <= 0:
        raise ValidationError("Требуются неотрицательная константа Липшица и положительная точность.")

    def evaluate(point: float) -> Sample:
        return Sample(point, finite_number(function(point), f"Значение функции в точке {point:g}"))

    first = evaluate(left)
    if left == right:
        return PiyavskiiResult(left, first.value, first.value, 0.0, 0, True, "converged", (first,), ())
    last = evaluate(right)
    if lipschitz == 0:
        if first.value != last.value:
            raise ValidationError("Константа Липшица слишком мала для вычисленных значений функции.")
        return PiyavskiiResult(left, first.value, first.value, 0.0, 0, True, "converged", (first, last), ())
    best = first if first.value >= last.value else last
    intervals: list[tuple[float, float, _Interval]] = []

    def add_interval(start: Sample, end: Sample) -> None:
        interval = _make_interval(start, end, lipschitz)
        # При равных верхних оценках приоритет у левого отрезка.
        heappush(intervals, (-interval.upper_bound, start.point, interval))

    add_interval(first, last)
    history: list[PiyavskiiStep] = []
    while True:
        upper = max(best.value, -intervals[0][0])
        gap = upper - best.value
        if not isfinite(gap):
            raise ValidationError("Оценка погрешности Пиявского выходит за числовой диапазон.")
        if gap <= epsilon:
            status = "converged"
            break
        if len(history) >= max_iterations:
            status = "iteration_limit"
            break
        interval = intervals[0][2]
        if not interval.left.point < interval.next_point < interval.right.point:
            status = "precision_limit"
            break

        heappop(intervals)
        sample = evaluate(interval.next_point)
        if sample.value > best.value or (sample.value == best.value and sample.point < best.point):
            best = sample
        add_interval(interval.left, sample)
        add_interval(sample, interval.right)
        upper = max(best.value, -intervals[0][0])
        history.append(PiyavskiiStep(len(history) + 1, sample, best, upper, upper - best.value))

    return PiyavskiiResult(
        best.point, best.value, upper, gap, len(history), status == "converged",
        status, (first, last), tuple(history),
    )
