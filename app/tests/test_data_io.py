import json
from pathlib import Path

import pytest

from app.src.data_io import load_problem, parse_problem_json, problem_from_dict, write_json
from app.src.models import Problem, Scenario, Subject
from app.src.validation import ValidationError


SMALL_EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "small_example.json"


@pytest.fixture
def input_data():
    return {
        "subjects": [{"name": "Предмет", "exam_day": 1, "initial_knowledge": 45, "learning_rate": 0.12, "weight": 1}],
        "daily_limits": [1],
        "scenarios": [{"name": "Сценарий", "probability": 1, "wellbeing": 0.8, "difficulty": [1.25]}],
    }


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_loads_input_with_or_without_utf8_bom(tmp_path, input_data, encoding):
    path = tmp_path / "пример.json"
    content = json.dumps(input_data, ensure_ascii=False).encode(encoding)
    path.write_bytes(content)
    expected = Problem((Subject("Предмет", 1, 45, 0.12, 1),), (1,), (Scenario("Сценарий", 1, 0.8, (1.25,)),))

    assert load_problem(path) == expected
    assert parse_problem_json(content) == expected
    assert problem_from_dict(input_data) == expected


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b'{"subjects":\n]', r"Некорректный JSON \(broken\.json\), строка 2, столбец 1"),
        (b'\xff', "должен быть в кодировке UTF-8"),
        (b'{"subjects": [], "subjects": []}', "Поле JSON «subjects» указано повторно"),
    ],
    ids=("malformed", "encoding", "duplicate-key"),
)
def test_rejects_damaged_json_bytes(content, message):
    with pytest.raises(ValidationError, match=message):
        parse_problem_json(content, "broken.json")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"unexpected": 1}, "неизвестные поля unexpected"),
        ({"subjects": {}}, "Описание предметов должно быть массивом"),
        ({"subjects": [{"name": "Предмет"}]}, "отсутствуют поля exam_day"),
        ({"daily_limits": [2.75]}, "Дневной лимит для дня 1.*целым числом"),
    ],
    ids=("unknown-field", "wrong-array-type", "missing-field", "fractional-limit"),
)
def test_json_schema_and_model_validation(input_data, changes, message):
    content = json.dumps({**input_data, **changes}).encode("utf-8")

    with pytest.raises(ValidationError, match=message):
        parse_problem_json(content)


def test_rejects_nonfinite_numeric_input(input_data):
    input_data["subjects"][0]["learning_rate"] = float("nan")

    with pytest.raises(ValidationError, match="скорости обучения.*конечным"):
        parse_problem_json(json.dumps(input_data).encode("utf-8"))


def test_missing_input_path_has_a_validation_error(tmp_path):
    with pytest.raises(ValidationError, match=r"Не удалось прочитать файл .*missing\.json"):
        load_problem(tmp_path / "missing.json")


def test_json_export_round_trips_problem(tmp_path):
    problem = load_problem(SMALL_EXAMPLE)
    path = tmp_path / "условия.json"

    write_json(path, problem)

    assert load_problem(path) == problem
    assert problem.subjects[0].name in path.read_text(encoding="utf-8")


def test_failed_json_write_preserves_previous_file(tmp_path):
    path = tmp_path / "result.json"
    previous = {"баллы": 42}
    write_json(path, previous)

    with pytest.raises(ValueError):
        write_json(path, {"баллы": float("nan")})

    assert json.loads(path.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.iterdir()) == [path]
