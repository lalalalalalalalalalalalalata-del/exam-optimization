from math import inf, nan, nextafter, sqrt

import pytest

from app.src.piyavskii import maximize_piyavskii
from app.src.validation import ValidationError


def quadratic(point):
    return 1.7 - (point - 0.37) ** 2


def test_interior_maximum_has_valid_global_error_certificate():
    # На [0, 1] максимум |F'| равен 2(1 − 0,37).
    epsilon = 1e-5
    result = maximize_piyavskii(quadratic, 0, 1, 1.26, epsilon)
    numeric_tolerance = 1e-12

    assert result.converged and result.status == "converged"
    assert result.value == quadratic(result.point)
    assert result.point == pytest.approx(0.37, abs=sqrt(epsilon + numeric_tolerance), rel=0)
    assert 0 <= result.error_bound <= epsilon
    assert 0 <= 1.7 - result.value <= result.error_bound + numeric_tolerance
    assert result.upper_bound + numeric_tolerance >= 1.7
    assert result.error_bound == pytest.approx(result.upper_bound - result.value, abs=numeric_tolerance, rel=0)
    assert result.iterations == len(result.history) > 0
    assert tuple(sample.point for sample in result.initial_samples) == (0, 1)

    for iteration, step in enumerate(result.history, 1):
        assert step.iteration == iteration
        assert 0 < step.sample.point < 1
        assert step.best.value <= 1.7 <= step.upper_bound + numeric_tolerance
        assert step.error_bound == pytest.approx(step.upper_bound - step.best.value, abs=numeric_tolerance, rel=0)


@pytest.mark.parametrize("lipschitz", [0, 1], ids=("exact", "overestimate"))
def test_constant_function(lipschitz):
    result = maximize_piyavskii(lambda point: -3.0, -2, 4, lipschitz, 0.05)

    assert result.converged
    assert -2 <= result.point <= 4
    assert result.value == -3.0
    assert 0 <= result.error_bound <= 0.05
    if lipschitz == 0:
        assert result.iterations == 0
        assert result.upper_bound == result.value


def test_degenerate_interval_evaluated_once():
    sampled = []

    def function(point):
        sampled.append(point)
        return 2 * point

    result = maximize_piyavskii(function, 3, 3, 2, 1e-7)

    assert sampled == [3]
    assert result.converged
    assert (result.point, result.value, result.upper_bound, result.error_bound) == (3, 6, 6, 0)
    assert result.iterations == 0


@pytest.mark.parametrize(("sign", "point"), [(1, 2), (-1, 0)], ids=("right", "left"))
def test_endpoint_maximum_with_tight_lipschitz_constant(sign, point):
    result = maximize_piyavskii(lambda x: sign * x, 0, 2, 1, 1e-8)

    assert result.converged
    assert result.point == point
    assert result.value == sign * point
    assert 0 <= result.error_bound <= 1e-8


def test_iteration_limit_reports_uncertainty_and_first_cone_intersection():
    result = maximize_piyavskii(lambda point: point, 0, 2, 2, 1e-6, max_iterations=1)

    assert not result.converged
    assert result.status == "iteration_limit"
    assert result.iterations == len(result.history) == 1
    # На [0, 2] прямые 2x и 2 + 2(2 − x) пересекаются при x = 1,5.
    assert result.history[0].sample.point == 1.5
    assert result.history[0].sample.value == 1.5
    assert result.value == 2
    assert result.upper_bound == pytest.approx(2.25, abs=1e-12, rel=0)
    assert result.error_bound == pytest.approx(0.25, abs=1e-12, rel=0)


def test_neighbouring_float_points_report_precision_limit():
    result = maximize_piyavskii(lambda point: 0.0, 1.0, nextafter(1.0, inf), 1.0, 1e-20)

    assert not result.converged
    assert result.status == "precision_limit"
    assert result.iterations == 0
    assert result.error_bound > 1e-20


@pytest.mark.parametrize(
    ("left", "right", "lipschitz", "epsilon", "iterations", "message"),
    [
        (1, 0, 2, 0.1, 10, "Интервал поиска"),
        (0, inf, 2, 0.1, 10, "правой границы"),
        (0, 1, -1, 0.1, 10, "неотрицательная константа"),
        (0, 1, nan, 0.1, 10, "константы Липшица"),
        (0, 1, 2, 0, 10, "положительная точность"),
        (0, 1, 2, 0.1, -1, "Ограничение числа итераций"),
        (0, 1, 0.25, 0.1, 10, "Константа Липшица слишком мала"),
        (0, 1, 0, 0.1, 10, "Константа Липшица слишком мала"),
    ],
    ids=("reversed", "infinite", "negative-L", "nan-L", "zero-epsilon", "iteration-limit", "underestimated-L", "zero-L"),
)
def test_invalid_search_parameters(left, right, lipschitz, epsilon, iterations, message):
    with pytest.raises(ValidationError, match=message):
        maximize_piyavskii(lambda point: point, left, right, lipschitz, epsilon, max_iterations=iterations)


def test_rejects_nonfinite_function_value():
    with pytest.raises(ValidationError, match="Значение функции.*конечным"):
        maximize_piyavskii(lambda point: nan, 0, 1, 1, 0.1)
