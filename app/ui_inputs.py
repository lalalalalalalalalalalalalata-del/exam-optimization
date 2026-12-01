"""Редактируемые исходные данные Streamlit и их преобразование в модель."""

from dataclasses import asdict, dataclass
from math import fsum, isclose
from pathlib import Path
from typing import Optional, Union

import streamlit as st

from app.src.data_io import load_problem, parse_problem_json, problem_from_dict
from app.src.models import Criterion, Problem
from app.src.solver import DEFAULT_EPSILON
from app.src.bellman import DEFAULT_MAX_STATES
from app.src.validation import ValidationError

DEMO = "Демонстрационный пример"
SMALL = "Малый контрольный пример"
UPLOAD = "Собственный JSON"
PRESETS = {DEMO: "example.json", SMALL: "small_example.json"}
DATA_DIRECTORY = Path(__file__).with_name("data")
Record = Union[dict, list]


@dataclass
class Draft:
    subjects: dict[int, dict]
    limits: list[int]
    scenarios: dict[int, dict]
    source: str
    generation: int = 0
    revision: int = 0
    next_id: int = 0

    @classmethod
    def from_problem(cls, problem: Problem, source: str, generation: int = 0) -> "Draft":
        subjects = {i: asdict(subject) for i, subject in enumerate(problem.subjects)}
        scenarios = {}
        for i, scenario in enumerate(problem.scenarios):
            row = asdict(scenario)
            row["difficulty"] = dict(zip(subjects, scenario.difficulty))
            scenarios[i] = row
        return cls(subjects, list(problem.daily_limits), scenarios, source, generation,
                   next_id=max(len(subjects), len(scenarios)))

    def to_problem(self) -> Problem:
        scenarios = [
            {**row, "difficulty": [row["difficulty"][key] for key in self.subjects]}
            for row in self.scenarios.values()
        ]
        return problem_from_dict({
            "subjects": list(self.subjects.values()),
            "daily_limits": self.limits,
            "scenarios": scenarios,
        })

    def add_subject(self) -> None:
        key = self.next_id
        self.next_id += 1
        self.subjects[key] = {
            "name": _next_name(self.subjects, "Предмет"),
            "exam_day": len(self.limits),
            "initial_knowledge": 50.0, "learning_rate": 0.1, "weight": 1.0,
        }
        for row in self.scenarios.values():
            row["difficulty"][key] = 1.0
        self.revision += 1

    def remove_subject(self, key: int) -> None:
        del self.subjects[key]
        for row in self.scenarios.values():
            del row["difficulty"][key]
        self.revision += 1

    def add_scenario(self) -> None:
        key = self.next_id
        self.next_id += 1
        self.scenarios[key] = {
            "name": _next_name(self.scenarios, "Сценарий"),
            "probability": 0.0, "wellbeing": 1.0,
            "difficulty": {subject: 1.0 for subject in self.subjects},
        }
        self.revision += 1

    def remove_scenario(self, key: int) -> None:
        del self.scenarios[key]
        self.revision += 1


def _next_name(rows: dict[int, dict], prefix: str) -> str:
    names = {row["name"].strip().casefold() for row in rows.values()}
    number = 1
    while f"{prefix} {number}".casefold() in names:
        number += 1
    return f"{prefix} {number}"


def default_draft() -> Draft:
    return Draft.from_problem(load_problem(DATA_DIRECTORY / PRESETS[DEMO]), DEMO)


def _save(draft: Draft, record: Record, field: Union[str, int], key: str) -> None:
    value = st.session_state[key]
    if value != record[field]:
        record[field] = value
        draft.revision += 1


def _widget(
    draft: Draft, record: Record, field: Union[str, int], namespace: str, label: str,
    *, step: Optional[Union[float, int]] = None, **options,
) -> None:
    key = f"draft_{draft.generation}_{namespace}_{field}"
    if key not in st.session_state:
        value = record[field]
        st.session_state[key] = float(value) if isinstance(step, float) else value
    common = dict(
        key=key, on_change=_save,
        args=(draft, record, field, key), **options,
    )
    if step is None:
        st.text_input(label, **common)
    else:
        st.number_input(label, step=step, **common)


def _clear_source_error() -> None:
    st.session_state.pop("source_error", None)


def _load_source(draft: Draft, choice: str) -> None:
    try:
        if choice == UPLOAD:
            upload = st.session_state.get("json_upload")
            if upload is None:
                raise ValidationError("Выберите файл JSON для загрузки.")
            problem = parse_problem_json(upload.getvalue(), upload.name)
            source = upload.name
        else:
            problem = load_problem(DATA_DIRECTORY / PRESETS[choice])
            source = choice
    except ValidationError as error:
        st.session_state["source_error"] = str(error)
    else:
        st.session_state["draft"] = Draft.from_problem(problem, source, draft.generation + 1)
        _clear_source_error()


def source_controls(draft: Draft) -> None:
    choice = st.selectbox(
        "Источник данных", (*PRESETS, UPLOAD), key="source_choice", on_change=_clear_source_error,
    )
    if choice == UPLOAD:
        upload = st.file_uploader(
            "Файл исходных данных", type=["json"], key="json_upload", on_change=_clear_source_error,
        )
        st.button(
            "Загрузить JSON", disabled=upload is None, width="stretch",
            on_click=_load_source, args=(draft, choice),
        )
    else:
        st.button("Загрузить пример", width="stretch", on_click=_load_source, args=(draft, choice))
    if error := st.session_state.get("source_error"):
        st.error(error)


def subject_editor(draft: Draft) -> None:
    st.subheader("Учебные предметы")
    st.caption("День экзамена входит в период подготовки. Начальные знания измеряются по шкале от 0 до 100.")
    if draft.subjects:
        widths = [2.4, 1, 1.16, 1.15, 0.83, 1.08]
        for column, label in zip(
            st.container(key="subject_headers").columns(widths),
            ("Предмет", "Экзамен", "Знания", "Эффективность", "Вес", ""),
        ):
            column.markdown(f'<span class="column-label">{label}</span>', unsafe_allow_html=True)
        for key, row in draft.subjects.items():
            columns = st.container(key=f"subject_row_{key}").columns(widths, vertical_alignment="bottom")
            fields = (
                ("name", "Название предмета", None, {}),
                ("exam_day", "День экзамена", 1, {"min_value": 1}),
                ("initial_knowledge", "Начальный уровень знаний", 1.0, {"min_value": 0.0, "max_value": 100.0}),
                ("learning_rate", "Коэффициент эффективности", 0.01, {"min_value": 0.0}),
                ("weight", "Вес предмета", 0.05, {"min_value": 0.0}),
            )
            for column, (field, label, step, options) in zip(columns, fields):
                with column:
                    _widget(
                        draft, row, field, f"subject_{key}", label, step=step, **options,
                    )
            columns[-1].button(
                "Удалить", help=f"Удалить предмет «{row['name']}»",
                key=f"subject_remove_{key}", on_click=draft.remove_subject, args=(key,),
            )
    else:
        st.info("Добавьте хотя бы один учебный предмет.")
    st.button("Добавить предмет", key="subject_add", on_click=draft.add_subject)


def _resize_calendar(draft: Draft, key: str) -> None:
    days = st.session_state[key]
    previous = len(draft.limits)
    if days > previous:
        draft.limits.extend([0] * (days - previous))
    else:
        del draft.limits[days:]
        for index in range(days, previous):
            st.session_state.pop(f"draft_{draft.generation}_limit_{index}", None)
    draft.revision += 1


def calendar_editor(draft: Draft) -> None:
    st.subheader("Календарь подготовки")
    key = f"calendar_length_{draft.generation}"
    if key not in st.session_state:
        st.session_state[key] = len(draft.limits)
    st.number_input(
        "Количество дней подготовки", min_value=1, step=1,
        key=key, on_change=_resize_calendar, args=(draft, key), width=240,
    )
    st.caption("Доступное время указывается в целых часах. Нулевой лимит оставляет день свободным.")
    for start in range(0, len(draft.limits), 5):
        indexes = range(start, min(start + 5, len(draft.limits)))
        for column, index in zip(st.columns(5), indexes):
            with column:
                _widget(draft, draft.limits, index, "limit", f"День {index + 1}, ч", step=1, min_value=0)


def scenario_editor(draft: Draft) -> None:
    st.subheader("Случайные сценарии")
    probability = fsum(row["probability"] for row in draft.scenarios.values())
    if isclose(probability, 1.0, rel_tol=0, abs_tol=1e-12):
        st.caption("Сумма вероятностей равна 1. Сложность 1 соответствует обычным билетам.")
    else:
        st.warning(f"Сумма вероятностей равна {probability:g}. Для расчёта сумма должна быть равна 1.")
    for key, row in draft.scenarios.items():
        with st.expander(row["name"].strip() or "Сценарий без названия"):
            columns = st.columns([2.4, 1, 1.12])
            with columns[0]:
                _widget(draft, row, "name", f"scenario_{key}", "Название сценария")
            with columns[1]:
                _widget(draft, row, "probability", f"scenario_{key}", "Вероятность", step=0.01,
                        min_value=0.0, max_value=1.0)
            with columns[2]:
                _widget(draft, row, "wellbeing", f"scenario_{key}", "Самочувствие", step=0.05,
                        min_value=0.0, max_value=1.0)
            subjects = list(draft.subjects.items())
            if subjects:
                st.markdown("**Сложность билетов по предметам**")
                for start in range(0, len(subjects), 3):
                    for column, (subject_key, subject) in zip(st.columns(3), subjects[start:start + 3]):
                        with column:
                            _widget(
                                draft, row["difficulty"], subject_key, f"difficulty_{key}",
                                subject["name"].strip() or "Предмет без названия", step=0.05, min_value=1.0,
                            )
            st.button("Удалить сценарий", key=f"scenario_remove_{key}",
                      on_click=draft.remove_scenario, args=(key,))
    st.button("Добавить сценарий", key="scenario_add", on_click=draft.add_scenario)


def calculation_options() -> tuple[Criterion, float, int]:
    previous = st.session_state.get("solver_options", (Criterion.EXPECTED, DEFAULT_EPSILON, DEFAULT_MAX_STATES))
    for key, value in zip(("auxiliary_criterion", "epsilon", "max_states"), previous):
        if key not in st.session_state:
            st.session_state[key] = value
    with st.expander("Параметры расчёта"):
        criterion = st.selectbox(
            "Критерий для метода Пиявского", tuple(Criterion), key="auxiliary_criterion",
            format_func=lambda value: "Математическое ожидание" if value is Criterion.EXPECTED else "Гарантированный результат",
        )
        epsilon = st.number_input(
            "Точность Пиявского, балла", min_value=0.0, step=0.0001,
            format="%g", key="epsilon",
        )
        max_states = st.number_input(
            "Лимит состояний Беллмана", min_value=1, step=1000, key="max_states",
        )
    settings = (criterion, epsilon, max_states)
    st.session_state["solver_options"] = settings
    return settings
