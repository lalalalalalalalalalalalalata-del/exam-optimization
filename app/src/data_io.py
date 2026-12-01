"""Загрузка входных параметров и запись результатов в JSON."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Union, cast

from .models import Hours, Problem, Scenario, Subject
from .validation import ValidationError, validate_problem

FilePath = Union[str, Path]


def _record(value: object, fields: set[str], label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValidationError(f"{label} должно быть объектом JSON.")
    if missing := fields - value.keys():
        raise ValidationError(f"{label}: отсутствуют поля {', '.join(sorted(missing))}.")
    if extra := value.keys() - fields:
        raise ValidationError(f"{label}: неизвестные поля {', '.join(sorted(extra))}.")
    return value


def _array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValidationError(f"{label} должно быть массивом JSON.")
    return value


def problem_from_dict(data: object) -> Problem:
    record = _record(data, {"subjects", "daily_limits", "scenarios"}, "Описание задачи")
    subjects = []
    for index, value in enumerate(_array(record["subjects"], "Описание предметов"), 1):
        label = f"Описание предмета № {index}"
        row = _record(value, {"name", "exam_day", "initial_knowledge", "learning_rate", "weight"}, label)
        subjects.append(Subject(
            name=cast(str, row["name"]), exam_day=cast(int, row["exam_day"]),
            initial_knowledge=cast(float, row["initial_knowledge"]),
            learning_rate=cast(float, row["learning_rate"]), weight=cast(float, row["weight"]),
        ))

    scenarios = []
    for index, value in enumerate(_array(record["scenarios"], "Описание сценариев"), 1):
        label = f"Описание сценария № {index}"
        row = _record(value, {"name", "probability", "wellbeing", "difficulty"}, label)
        difficulty = _array(row["difficulty"], f"Описание профиля сложности сценария № {index}")
        scenarios.append(Scenario(
            name=cast(str, row["name"]), probability=cast(float, row["probability"]),
            wellbeing=cast(float, row["wellbeing"]), difficulty=cast(tuple[float, ...], tuple(difficulty)),
        ))

    daily_limits = cast(Hours, tuple(_array(record["daily_limits"], "Описание дневных лимитов")))
    problem = Problem(tuple(subjects), daily_limits, tuple(scenarios))
    validate_problem(problem)
    return problem


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for name, value in pairs:
        if name in fields:
            raise ValidationError(f"Поле JSON «{name}» указано повторно.")
        fields[name] = value
    return fields


def parse_problem_json(content: bytes, source: str = "загруженный файл") -> Problem:
    """Прочитать входной JSON из файла или загрузки браузера."""
    try:
        data = json.loads(content.decode("utf-8-sig"), object_pairs_hook=_unique_json_fields)
    except json.JSONDecodeError as error:
        raise ValidationError(
            f"Некорректный JSON ({source}), строка {error.lineno}, столбец {error.colno}."
        ) from error
    except UnicodeError as error:
        raise ValidationError(f"Файл «{source}» должен быть в кодировке UTF-8.") from error
    except ValidationError:
        raise
    except (ValueError, RecursionError) as error:
        raise ValidationError(f"Структура или числовые значения JSON «{source}» слишком велики.") from error
    return problem_from_dict(data)


def load_problem(path: FilePath) -> Problem:
    try:
        content = Path(path).read_bytes()
    except OSError as error:
        raise ValidationError(f"Не удалось прочитать файл «{path}».") from error
    return parse_problem_json(content, str(path))


def write_json(path: FilePath, value: object) -> None:
    """Записать документ целиком, сохраняя прежний файл при сбое записи."""
    destination = Path(path)
    payload = asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
    temporary: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=f".{destination.name}.",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(destination)
    except OSError as error:
        raise ValidationError(f"Не удалось записать файл «{path}».") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
