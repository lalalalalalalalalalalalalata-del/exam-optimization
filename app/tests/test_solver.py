import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path

import pytest

from app.src.data_io import load_problem, problem_from_dict
from app.src.models import Criterion
from app.src.solver import solve


APP = Path(__file__).resolve().parents[1]
SMALL_EXAMPLE = APP / "data" / "small_example.json"
SCORE_TOLERANCE = 1e-6


def without_timings(result):
    # Сравниваем все данные расчёта, включая журнал поиска, кроме замеров времени.
    calculation = asdict(result)
    del calculation["elapsed_seconds"]
    del calculation["expected_plan"]["stats"]["elapsed_seconds"]
    del calculation["guaranteed_plan"]["stats"]["elapsed_seconds"]
    if calculation["auxiliary"] is not None:
        del calculation["auxiliary"]["elapsed_seconds"]
    return calculation


@pytest.mark.parametrize(
    ("filename", "expected_scores", "guaranteed_scores"),
    [
        ("example.json", (290.93106438, 239.27100955), (290.71775410, 239.37622451)),
        ("small_example.json", (121.51626282, 104.83344813), (121.25923076, 105.03432125)),
    ],
    ids=("demonstration", "control"),
)
def test_examples_match_both_reference_plans_and_are_reproducible(filename, expected_scores, guaranteed_scores):
    problem = load_problem(APP / "data" / filename)
    result = solve(problem)

    for plan, criterion, scores, optimum in (
        (result.expected_plan, Criterion.EXPECTED, expected_scores, expected_scores[0]),
        (result.guaranteed_plan, Criterion.GUARANTEED, guaranteed_scores, guaranteed_scores[1]),
    ):
        assert plan.criterion is criterion
        assert plan.constraints.passed
        assert tuple(check.number for check in plan.constraints.checks if check.passed) == (1, 2, 3, 4, 5)
        assert len(plan.schedule) == len(problem.daily_limits)
        assert tuple(map(sum, zip(*plan.schedule))) == plan.subject_hours
        assert plan.objective_value == pytest.approx(optimum, abs=SCORE_TOLERANCE, rel=0)
        assert (plan.evaluation.expected_score, plan.evaluation.guaranteed_score) == pytest.approx(
            scores, abs=SCORE_TOLERANCE, rel=0,
        )
        assert [row.name for row in plan.evaluation.scenarios] == [scenario.name for scenario in problem.scenarios]

    assert without_timings(solve(problem)) == without_timings(result)


@pytest.mark.parametrize("criterion", list(Criterion), ids=("expected", "guaranteed"))
def test_auxiliary_solution_matches_selected_plan_and_keeps_the_pair_budget(criterion):
    problem = load_problem(SMALL_EXAMPLE)
    result = solve(problem, auxiliary_criterion=criterion)
    plan = result.expected_plan if criterion is Criterion.EXPECTED else result.guaranteed_plan
    auxiliary = result.auxiliary

    assert auxiliary is not None
    assert auxiliary.criterion is plan.criterion
    assert auxiliary.day == 1
    assert auxiliary.subjects == result.subjects
    assert auxiliary.original_allocation == plan.schedule[0]
    assert auxiliary.fixed_subject_hours == plan.schedule[1]
    assert auxiliary.discrete_value == pytest.approx(plan.objective_value, abs=1e-10, rel=0)
    assert all(0 <= hours <= 1 for hours in auxiliary.fractional_allocation)
    assert sum(auxiliary.fractional_allocation) == pytest.approx(1, abs=1e-12, rel=0)
    assert auxiliary.result.converged
    assert auxiliary.result.error_bound <= result.settings.epsilon
    assert auxiliary.result.upper_bound >= auxiliary.discrete_value
    assert auxiliary.improvement_upper_bound == pytest.approx(
        auxiliary.result.upper_bound - auxiliary.discrete_value, abs=1e-10, rel=0,
    )


def test_no_auxiliary_pair_leaves_both_discrete_plans_available():
    problem = replace(load_problem(SMALL_EXAMPLE), daily_limits=(0, 0))
    result = solve(problem)

    assert result.auxiliary is None
    assert "нет пары предметов" in result.auxiliary_message
    assert result.expected_plan.schedule == result.guaranteed_plan.schedule == ((0, 0), (0, 0))


def test_cli_exports_result_and_replayable_log_in_json(tmp_path):
    result_path = tmp_path / "результат.json"
    log_path = tmp_path / "журнал.json"
    completed = subprocess.run(
        [sys.executable, "-m", "app.src.solver", str(SMALL_EXAMPLE), "--output", str(result_path),
         "--log", str(log_path), "--auxiliary-criterion", "min", "--epsilon", "0.01"],
        cwd=APP.parent, capture_output=True, encoding="utf-8", timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    assert "121.51626282" in completed.stdout
    assert "105.03432125" in completed.stdout

    exported = json.loads(result_path.read_text(encoding="utf-8"))
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["format_version"] == 1
    assert log["calculation"] == exported
    restored = problem_from_dict(log["input"])
    assert restored == load_problem(SMALL_EXAMPLE)
    settings = exported["settings"]
    assert settings["auxiliary_criterion"] == "min"
    assert settings["epsilon"] == 0.01
    replay = solve(restored, **settings)
    for name in ("expected_plan", "guaranteed_plan"):
        plan = getattr(replay, name)
        assert list(map(list, plan.schedule)) == exported[name]["schedule"]
        assert plan.objective_value == exported[name]["objective_value"]


def test_streamlit_exports_csv_for_each_selected_strategy_and_two_json_files(monkeypatch, tmp_path):
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    downloads = {}
    download_button = DeltaGenerator.download_button

    def capture_download(widget, label, data, file_name, mime, **kwargs):
        downloads[file_name] = data, mime
        return download_button(widget, label, data, file_name, mime, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", capture_download)
    ui = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=20).run()
    ui.selectbox(key="source_choice").select("Малый контрольный пример").run()
    next(button for button in ui.button if button.label == "Загрузить пример").click().run()
    ui.button(key="calculate").click().run()
    assert not ui.exception
    ui.radio(key="result_strategy").set_value(Criterion.GUARANTEED).run()
    assert not ui.exception

    for criterion, expected_rows in (
        ("avg", [[1, 1, 0, 1, 1], [2, 0, 1, 1, 1]]),
        ("min", [[1, 0, 1, 1, 1], [2, 0, 1, 1, 1]]),
    ):
        content, mime = downloads[f"расписание-{criterion}.csv"]
        assert mime == "text/csv"
        header, *rows = csv.reader(StringIO(content.decode("utf-8-sig")), delimiter=";")
        assert header == ["День", "Предмет — Методы оптимизации", "Предмет — Веб-программирование",
                          "Всего, ч", "Доступно, ч"]
        assert [list(map(int, row)) for row in rows] == expected_rows

    result_data, result_mime = downloads["результат.json"]
    log_data, log_mime = downloads["журнал-расчёта.json"]
    assert result_mime == log_mime == "application/json"
    exported = json.loads(result_data)
    log = json.loads(log_data)
    assert log["calculation"] == exported
    assert problem_from_dict(log["input"]) == load_problem(SMALL_EXAMPLE)
    assert exported["expected_plan"]["objective_value"] == pytest.approx(121.51626282, abs=SCORE_TOLERANCE, rel=0)
    assert exported["guaranteed_plan"]["objective_value"] == pytest.approx(105.03432125, abs=SCORE_TOLERANCE, rel=0)
