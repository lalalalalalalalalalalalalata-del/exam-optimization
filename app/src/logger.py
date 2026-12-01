"""Структурированный журнал для воспроизведения расчёта."""

from dataclasses import asdict
from typing import TYPE_CHECKING

from .data_io import FilePath, write_json
from .models import Problem

if TYPE_CHECKING:
    from .solver import SolveResult


def build_calculation_log(problem: Problem, result: "SolveResult") -> dict[str, object]:
    return {
        "format_version": 1,
        "input": asdict(problem),
        "calculation": asdict(result),
    }


def export_calculation_log(path: FilePath, problem: Problem, result: "SolveResult") -> None:
    write_json(path, build_calculation_log(problem, result))
