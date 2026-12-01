"""Локальный интерфейс планирования подготовки к экзаменам."""

import base64
import json
import logging
from dataclasses import asdict, dataclass
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from app.src.bellman import SearchLimitError
from app.src.logger import build_calculation_log
from app.src.models import Criterion, Problem
from app.src.solver import PlanResult, SolveResult, solve
from app.src.validation import ValidationError
from app.ui_charts import (
    comparison_chart,
    convergence_chart,
    daily_load_chart,
    envelope_chart,
    saturation_chart,
    subject_hours_chart,
)
from app.ui_inputs import (
    Draft,
    calculation_options,
    calendar_editor,
    default_draft,
    scenario_editor,
    source_controls,
    subject_editor,
)

TITLE = "Оптимизация распределения времени при подготовке к экзаменам"
INPUTS, RESULTS, METHODS = "Исходные данные", "Результаты", "Методы оптимизации"
STRATEGIES = {
    Criterion.EXPECTED: "Математическое ожидание",
    Criterion.GUARANTEED: "Гарантированный результат",
}
CONSTRAINT_NAMES = {
    1: "Дневные лимиты",
    2: "Неотрицательное время",
    3: "Завершение подготовки в день экзамена",
    4: "Баллы экзамена от 0 до 100",
    5: "Целое количество часов",
}
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Calculation:
    problem: Problem
    result: SolveResult
    draft_version: tuple[int, int]


def _number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def _table(frame: pd.DataFrame) -> None:
    html = frame.to_html(index=False, border=0, classes="report-table", escape=True)
    st.html(f'<div class="report-scroll">{html}</div>')


def _plot(figure: Figure, description: str) -> None:
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    image = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.html(f'<img class="report-chart" src="data:image/png;base64,{image}" alt="{escape(description)}">')


def _metrics(items: tuple[tuple[str, str], ...]) -> None:
    cells = "".join(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div></div>' for label, value in items
    )
    st.html(f'<div class="metric-grid">{cells}</div>')


def _schedule_frame(problem: Problem, result: SolveResult, plan: PlanResult) -> pd.DataFrame:
    rows = [
        (day, *allocation, sum(allocation), limit)
        for day, (allocation, limit) in enumerate(zip(plan.schedule, problem.daily_limits), 1)
    ]
    return pd.DataFrame(rows, columns=["День", *result.subjects, "Всего, ч", "Доступно, ч"])


def _exports(calculation: Calculation, plan: PlanResult, schedule: pd.DataFrame) -> None:
    result = calculation.result
    csv = schedule.copy()
    csv.columns = ["День", *(f"Предмет — {name}" for name in result.subjects), "Всего, ч", "Доступно, ч"]
    documents = (
        ("Расписание · CSV", csv.to_csv(index=False, sep=";").encode("utf-8-sig"),
         f"расписание-{plan.criterion.value}.csv", "text/csv"),
        ("Полный результат · JSON", _json_bytes(asdict(result)), "результат.json", "application/json"),
        ("Журнал расчёта · JSON", _json_bytes(build_calculation_log(calculation.problem, result)),
         "журнал-расчёта.json", "application/json"),
    )
    with st.container(border=True):
        st.subheader("Скачать результаты")
        for column, (label, data, name, mime) in zip(st.columns(3), documents):
            column.download_button(label, data, name, mime, on_click="ignore", width="stretch")


def _json_bytes(content: dict) -> bytes:
    return (json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _compute(draft: Draft, criterion: Criterion, epsilon: float, max_states: int) -> None:
    try:
        problem = draft.to_problem()
        with st.spinner("Вычисляем расписания для обеих стратегий…"):
            result = solve(problem, auxiliary_criterion=criterion, epsilon=epsilon, max_states=max_states)
    except (ValidationError, SearchLimitError) as error:
        st.error(str(error))
    except Exception:
        LOGGER.exception("Ошибка во время расчёта расписания")
        st.error("Расчёт прерван. Проверьте параметры и повторите попытку.")
    else:
        st.session_state["calculation"] = Calculation(problem, result, (draft.generation, draft.revision))
        st.session_state["next_section"] = RESULTS
        st.rerun()


def _render_inputs(draft: Draft) -> None:
    editor, controls = st.container(key="input_layout").columns([3.05, 1.15], gap="medium")
    with editor:
        with st.container(border=True):
            subjects, calendar, scenarios = st.tabs(["Предметы", "Календарь", "Сценарии"])
            with subjects:
                subject_editor(draft)
            with calendar:
                calendar_editor(draft)
            with scenarios:
                scenario_editor(draft)
    with controls:
        with st.container(border=True):
            st.subheader("Загрузка данных")
            source_controls(draft)
            st.html(f'<p class="source-note">Загружено · {escape(draft.source)}</p>')
        with st.container(border=True):
            st.subheader("Расчёт расписания")
            calculate = st.button(
                "Рассчитать оптимальное расписание", type="primary", width="stretch", key="calculate",
            )
            summary = (
                ("Предметы", len(draft.subjects)),
                ("Дни подготовки", len(draft.limits)),
                ("Доступные часы", sum(draft.limits)),
            )
            st.html(
                '<dl class="input-summary">' +
                "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in summary) +
                "</dl>"
            )
            criterion, epsilon, max_states = calculation_options()
            if calculate:
                _compute(draft, criterion, epsilon, max_states)


def _stale_notice(draft: Draft, calculation: Calculation) -> None:
    result = calculation.result
    options = st.session_state.get("solver_options")
    prior = (result.settings.auxiliary_criterion, result.settings.epsilon, result.settings.max_states)
    if calculation.draft_version != (draft.generation, draft.revision) or (options and options != prior):
        st.warning("Показан предыдущий расчёт. После изменения данных запустите расчёт снова.")


def _subject_scores(calculation: Calculation, plan: PlanResult) -> None:
    with st.container(border=True):
        st.subheader("Прогноз по предметам")
        _table(pd.DataFrame({
            "Предмет": calculation.result.subjects,
            "День экзамена": [subject.exam_day for subject in calculation.problem.subjects],
            "Часы подготовки": plan.subject_hours,
            "Ожидаемый балл экзамена": [_number(value) for value in plan.evaluation.expected_subject_scores],
        }))
    with st.container(border=True):
        st.subheader("Результаты по сценариям")
        rows = [
            (row.name, f"{_number(100 * row.probability, 2)} %", *map(_number, row.subject_scores),
             _number(row.weighted_total)) for row in plan.evaluation.scenarios
        ]
        _table(pd.DataFrame(rows, columns=[
            "Сценарий", "Вероятность", *calculation.result.subjects, "Взвешенная сумма",
        ]))
    with st.container(border=True):
        st.subheader("Сравнение стратегий")
        _plot(comparison_chart(calculation.result), "Ожидаемые и гарантированные баллы для обеих стратегий")


def _constraints(plan: PlanResult) -> None:
    with st.container(border=True):
        st.subheader("Проверка ограничений")
        _table(pd.DataFrame(
            [(CONSTRAINT_NAMES[check.number], "Соблюдено" if check.passed else "Нарушено",
              " ".join(check.violations) or "—") for check in plan.constraints.checks],
            columns=["Ограничение", "Статус", "Замечания"],
        ))


def _select_index(label: str, values: tuple[str, ...], key: str) -> int:
    return st.selectbox(label, range(len(values)), format_func=values.__getitem__, key=key)


def _render_results(draft: Draft, calculation: Optional[Calculation]) -> None:
    if calculation is None:
        st.info("Укажите исходные данные и выполните расчёт. Здесь появятся расписания и прогнозы.")
        return
    _stale_notice(draft, calculation)
    problem, result = calculation.problem, calculation.result
    strategy = st.radio(
        "Стратегия расписания", tuple(STRATEGIES), format_func=STRATEGIES.__getitem__,
        horizontal=True, key="result_strategy",
    )
    plan = result.expected_plan if strategy is Criterion.EXPECTED else result.guaranteed_plan
    evaluation = plan.evaluation
    _metrics((
        ("Часы подготовки", f"{sum(plan.subject_hours)} ч"),
        ("Учебные предметы", str(len(result.subjects))),
        ("Ожидаемый взвешенный результат", _number(evaluation.expected_score)),
        ("Гарантированный взвешенный результат", _number(evaluation.guaranteed_score)),
        ("Время всего расчёта", f"{_number(result.elapsed_seconds, 3)} с"),
    ))
    schedule = _schedule_frame(problem, result, plan)
    timetable, scores, saturation = st.tabs(["Расписание", "Баллы и сценарии", "Функция насыщения"])
    with timetable:
        load, hours = st.columns(2, gap="medium")
        with load, st.container(border=True):
            st.subheader("Нагрузка по дням")
            _plot(daily_load_chart(problem, plan), "Назначенные и доступные часы подготовки по дням")
        with hours, st.container(border=True):
            st.subheader("Часы по предметам")
            _plot(subject_hours_chart(result.subjects, plan), "Распределение времени подготовки по предметам")
        with st.container(border=True):
            st.subheader("Ежедневное расписание")
            _table(schedule)
        _constraints(plan)
    with scores:
        _subject_scores(calculation, plan)
    with saturation, st.container(border=True):
        scenario_names = tuple(scenario.name for scenario in problem.scenarios)
        index = _select_index("Сценарий для графика", scenario_names, "saturation_scenario")
        _plot(saturation_chart(problem, plan, problem.scenarios[index]), "Зависимость балла экзамена от часов подготовки")
        st.caption("Точками отмечены баллы при количестве часов из выбранного расписания.")
    _exports(calculation, plan, schedule)


def _render_methods(draft: Draft, calculation: Optional[Calculation]) -> None:
    with st.container(border=True):
        st.subheader("Математическая модель")
        st.markdown(
            "Для каждого предмета накапливаются часы до дня экзамена включительно. Дневные назначения "
            "целые, неотрицательные и укладываются в лимит дня. Экспоненциальное насыщение описывает "
            "убывающую отдачу от дополнительного часа."
        )
        st.latex(r"R_{is}(T_i)=\frac{100-(100-b_i)e^{-k_i u_s T_i}}{q_{is}}")
        st.markdown(
            "Здесь $b_i$ — начальные знания, $k_i$ — скорость обучения, $u_s$ — множитель "
            "самочувствия, $q_{is}$ — сложность билетов. Сценарий общий для всех предметов."
        )
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.subheader("Метод Беллмана")
        st.markdown(
            "Состояние задаётся днём и накопленными часами по предметам. Для каждого допустимого "
            "назначения ядро оценивает продолжение и восстанавливает оптимальный целочасовой план."
        )
    with right, st.container(border=True):
        st.subheader("Два критерия")
        st.markdown(
            "**Математическое ожидание** взвешивает суммарные результаты общих сценариев по их вероятностям.\n\n"
            "**Гарантированный результат** выбирает наименьшую взвешенную сумму из всех сценариев."
        )
    with st.container(border=True):
        st.subheader("Метод ломаных Пиявского")
        st.markdown(
            "Метод оценивает перераспределение фиксированного времени между двумя предметами в одном дне. "
            "Верхняя ломаная ограничивает непрерывный максимум, а зазор до лучшей найденной точки "
            "показывает точность. Итоговое целочасовое расписание формирует метод Беллмана."
        )
    if calculation is None:
        st.info("После расчёта здесь появятся статистика поиска и графики метода Пиявского.")
        return
    _stale_notice(draft, calculation)
    result = calculation.result
    with st.container(border=True):
        st.subheader("Статистика расчёта")
        _table(pd.DataFrame([
            (STRATEGIES[plan.criterion], plan.stats.processed_states, plan.stats.transitions,
             _number(plan.stats.elapsed_seconds, 3)) for plan in (result.expected_plan, result.guaranteed_plan)
        ], columns=["Стратегия", "Состояния", "Переходы", "Время, с"]))
    auxiliary = result.auxiliary
    if auxiliary is None:
        st.info(result.auxiliary_message)
        return
    with st.container(border=True):
        st.subheader("Вспомогательный расчёт")
        status = st.success if auxiliary.result.converged else st.warning
        status(result.auxiliary_message)
        _table(pd.DataFrame(
            [(auxiliary.day, name, old, _number(new, 4))
             for name, old, new in zip(auxiliary.subjects, auxiliary.original_allocation, auxiliary.fractional_allocation)],
            columns=["День", "Предмет", "По расписанию, ч", "Дробный вариант, ч"],
        ))
        _metrics((
            ("Итерации Пиявского", str(auxiliary.result.iterations)),
            ("Заданный зазор, баллы", _number(result.settings.epsilon, 6)),
            ("Достигнутый зазор, баллы", _number(auxiliary.result.error_bound, 8)),
            ("Верхняя граница, баллы", _number(auxiliary.result.upper_bound, 4)),
        ))
    convergence, envelope = st.columns(2, gap="medium")
    with convergence, st.container(border=True):
        st.subheader("Сходимость")
        _plot(convergence_chart(auxiliary, result.settings.epsilon), "Зазор и заданная точность по итерациям Пиявского")
    with envelope, st.container(border=True):
        st.subheader("Оценочная ломаная")
        iterations = auxiliary.result.iterations
        iteration = st.slider(
            "Шаг построения", 0, iterations, min(8, iterations), key="envelope_iteration",
        ) if iterations else 0
        _plot(envelope_chart(auxiliary, iteration), "Верхняя ломаная и вычисленные точки на выбранной итерации")


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(f"<style>{Path(__file__).with_name('ui_styles.css').read_text(encoding='utf-8')}</style>")
    st.html(
        '<header class="planner-heading">'
        '<p class="project-label">Учебный проект по методам оптимизации</p>'
        '<h1>Оптимизация распределения времени<br class="heading-break"> при подготовке к экзаменам</h1>'
        '<p class="project-description">Распределите часы между предметами с учётом сроков экзаменов, '
        'сложности билетов и самочувствия.</p></header>'
    )
    if "draft" not in st.session_state:
        try:
            st.session_state["draft"] = default_draft()
        except ValidationError as error:
            st.error(str(error))
            return
    draft = st.session_state["draft"]
    target = st.session_state.pop("next_section", None)
    if target or "section" not in st.session_state:
        st.session_state["section"] = target or INPUTS
    section = st.radio(
        "Раздел приложения", (INPUTS, RESULTS, METHODS), index=None,
        key="section", horizontal=True, label_visibility="collapsed",
    )
    calculation = st.session_state.get("calculation")
    if section == RESULTS:
        _render_results(draft, calculation)
    elif section == METHODS:
        _render_methods(draft, calculation)
    else:
        _render_inputs(draft)


if __name__ == "__main__":
    main()
