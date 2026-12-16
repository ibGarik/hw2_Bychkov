"""
Комплексна демонстрація та тестування всіх 4 завдань ДЗ №2:
1. Plan-and-Execute (planner -> executor -> replanner) з structured outputs.
2. Checkpointer (SqliteSaver у agent_state.db): зупинка посередині, перезапуск,
   відновлення за thread_id та незалежність різних thread_id.
3. Agentic RAG (ChromaDB + search_knowledge): самостійний вибір RAG vs інші tools.
4. HITL (interrupt / Command(resume=...)): approve, reject та edit сценарії.
"""

import json
from pathlib import Path
from typing import Any

from hitl import create_hitl_app, run_hitl_scenario
from knowledge import search_knowledge
from plan_execute import (
    DEFAULT_DB_PATH,
    build_plan_execute_graph,
    create_sqlite_saver,
    make_initial_state,
)
from tools import SAFE_TOOLS


def run_task1_demo() -> dict[str, Any]:
    """Завдання 1: Plan-and-Execute на 2 прикладах різної складності."""
    print("\n" + "=" * 70)
    print("ЗАВДАННЯ 1: Plan-and-Execute (planner -> executor -> replanner)")
    print("=" * 70)

    app = build_plan_execute_graph()

    # Приклад 1: Багатокроковий запит
    q1 = (
        "Розпізнай продукти на фото fridge_02.jpg, підбери рецепт до 30 хвилин, "
        "перевір його на глютен і порахуй калорійність на 2 порції."
    )
    res1 = app.invoke(make_initial_state(q1))
    print(f"\n[Приклад 1] Ціль: {res1['goal']}")
    print(f"План ({len(res1['plan'])} кроків): {res1['plan']}")
    print(f"Виконано кроків: {res1['current_step']}/{len(res1['plan'])}")
    for item in res1["results"]:
        print(f"  * {item}")

    # Приклад 2: Порожній холодильник (перевірка адаптації/перепланування)
    q2 = "Розпізнай продукти на фото empty_fridge.jpg і підбери швидкий сніданок до 15 хвилин."
    res2 = app.invoke(make_initial_state(q2))
    print(f"\n[Приклад 2] Ціль: {res2['goal']}")
    print(f"План ({len(res2['plan'])} кроків): {res2['plan']}")
    print(f"Виконано кроків: {res2['current_step']}/{len(res2['plan'])}")
    for item in res2["results"]:
        print(f"  * {item}")

    assert res1["completed"] is True
    assert len(res1["plan"]) >= 2
    assert res2["completed"] is True

    return {
        "example_1": {
            "goal": res1["goal"],
            "plan": res1["plan"],
            "steps_done": res1["current_step"],
            "results": res1["results"],
        },
        "example_2": {
            "goal": res2["goal"],
            "plan": res2["plan"],
            "steps_done": res2["current_step"],
            "results": res2["results"],
        },
    }


def run_task2_demo(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Завдання 2: SqliteSaver, зупинка посередині, перезапуск і незалежність thread_id."""
    print("\n" + "=" * 70)
    print("ЗАВДАННЯ 2: Persistence (SqliteSaver) та відновлення стану")
    print("=" * 70)

    config_1 = {"configurable": {"thread_id": "session-persist-001"}}
    config_2 = {"configurable": {"thread_id": "session-independent-002"}}

    # ── Етап A: Перший запуск і примусова зупинка після 1-го кроку ───────────
    conn1, saver1 = create_sqlite_saver(db_path)
    app1 = build_plan_execute_graph(checkpointer=saver1)

    query_1 = (
        "Розпізнай продукти на фото fridge_01.jpg, підбери рецепт до 20 хвилин "
        "та розрахуй калорійність на 3 порції."
    )
    stopped_after_step = 0
    for event in app1.stream(make_initial_state(query_1), config=config_1, stream_mode="updates"):
        node_name = next(iter(event.keys()))
        print(f"  [Запуск 1] Виконано вузол: {node_name}")
        if node_name == "replanner":
            state_mid = app1.get_state(config_1)
            stopped_after_step = state_mid.values.get("current_step", 0)
            print(f"  [Запуск 1] ЗУПИНКА посередині плану після кроку {stopped_after_step}!")
            break

    state_before_restart = app1.get_state(config_1)
    print(
        f"  [Стан до перезапуску] step={state_before_restart.values.get('current_step')}, "
        f"next={state_before_restart.next}, completed={state_before_restart.values.get('completed')}"
    )
    conn1.close()

    # ── Етап B: Імітація перезапуску процесу (нове з'єднання + новий граф) ──
    conn2, saver2 = create_sqlite_saver(db_path)
    app2 = build_plan_execute_graph(checkpointer=saver2)

    restored = app2.get_state(config_1)
    print(
        f"  [Після перезапуску] Відновлено thread_id='session-persist-001': "
        f"step={restored.values.get('current_step')}, next={restored.next}"
    )
    assert restored.values.get("current_step") == stopped_after_step

    # Продовжуємо з місця зупинки (input=None)
    resumed = app2.invoke(None, config=config_1)
    print(
        f"  [Після відновлення] Виконано кроків: {resumed['current_step']}/{len(resumed['plan'])}, "
        f"completed={resumed['completed']}"
    )
    assert resumed["completed"] is True
    assert resumed["current_step"] >= stopped_after_step

    # ── Етап C: Незалежний thread_id ─────────────────────────────────────────
    query_2 = "Порахуй калорійність страви 'Борщ український класичний' на 2 порції."
    res_indep = app2.invoke(make_initial_state(query_2), config=config_2)
    s1 = app2.get_state(config_1).values
    s2 = app2.get_state(config_2).values
    print(f"  [Незалежність] thread-1 goal: {s1['goal']} (кроків: {s1['current_step']})")
    print(f"  [Незалежність] thread-2 goal: {s2['goal']} (кроків: {s2['current_step']})")
    assert s1["goal"] != s2["goal"]
    conn2.close()

    return {
        "stopped_after_step": stopped_after_step,
        "resumed_steps_total": resumed["current_step"],
        "thread_1_goal": s1["goal"],
        "thread_2_goal": s2["goal"],
    }


def run_task3_demo() -> dict[str, Any]:
    """Завдання 3: Agentic RAG — самостійний вибір search_knowledge vs інший tool."""
    print("\n" + "=" * 70)
    print("ЗАВДАННЯ 3: Agentic RAG (ChromaDB + search_knowledge)")
    print("=" * 70)

    app = build_plan_execute_graph(tools=[*SAFE_TOOLS, search_knowledge])

    # Запит А: Довідковий кулінарний (агент має обрати search_knowledge)
    q_rag = (
        "Чим можна замінити коров'яче молоко та вершкове масло у стравах без лактози "
        "і яка безпечна внутрішня температура приготування курки?"
    )
    res_rag = app.invoke(make_initial_state(q_rag))
    rag_results_text = "\n".join(res_rag["results"])
    used_rag = "search_knowledge" in rag_results_text
    print(f"\n[Запит А — довідковий] Використано search_knowledge: {used_rag}")
    for r in res_rag["results"]:
        print(f"  * {r[:220]}{'...' if len(r) > 220 else ''}")

    # Запит Б: Обчислення калорій (агент має обрати calculate_dish_nutrition, а не RAG)
    q_calc = "Порахуй калорійність і БЖВ страви 'Омлет із сиром та помідорами' на 3 порції."
    res_calc = app.invoke(make_initial_state(q_calc))
    calc_results_text = "\n".join(res_calc["results"])
    used_calc = "calculate_dish_nutrition" in calc_results_text
    used_rag_in_calc = "search_knowledge" in calc_results_text
    print(
        f"\n[Запит Б — обчислення] Використано calculate_dish_nutrition: {used_calc}, "
        f"search_knowledge: {used_rag_in_calc}"
    )
    for r in res_calc["results"]:
        print(f"  * {r}")

    assert used_rag is True, "Очікувалось використання search_knowledge для довідкового запиту!"
    assert used_calc is True, "Очікувалось використання calculate_dish_nutrition!"
    assert used_rag_in_calc is False, "search_knowledge не мав викликатися для простого розрахунку калорій!"

    return {
        "rag_query_used_search_knowledge": used_rag,
        "calc_query_used_calculate_nutrition": used_calc,
        "calc_query_used_search_knowledge": used_rag_in_calc,
        "rag_results": res_rag["results"],
        "calc_results": res_calc["results"],
    }


def run_task4_demo(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Завдання 4: HITL interrupt() + approve / reject / edit."""
    print("\n" + "=" * 70)
    print("ЗАВДАННЯ 4: Human-in-the-Loop (approve / reject / edit)")
    print("=" * 70)

    conn, hitl_app = create_hitl_app(db_path)
    try:
        r_approve = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-approve-001",
            query=(
                "Замов із доставкою відсутні продукти: вершки, пармезан "
                "на адресу Київ, вул. Хрещатик 10, бюджет до 400 грн."
            ),
            resume_payload={"approved": True},
        )
        print(f"\n[HITL Approve] interrupted={r_approve['interrupted']}, results={r_approve['results']}")
        assert r_approve["interrupted"] is True
        assert any("Замовлення успішно оформлено" in r for r in r_approve["results"])

        r_reject = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-reject-001",
            query=(
                "Замов із доставкою продукти: трюфель чорний, лобстер "
                "на адресу Львів, пл. Ринок 1, бюджет до 4500 грн."
            ),
            resume_payload={"approved": False, "reason": "Занадто дорого"},
        )
        print(f"\n[HITL Reject] interrupted={r_reject['interrupted']}, results={r_reject['results']}")
        assert r_reject["interrupted"] is True
        assert any("скасовано" in r.lower() for r in r_reject["results"])
        assert not any("Замовлення успішно оформлено" in r for r in r_reject["results"])

        r_edit = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-edit-001",
            query=(
                "Замов із доставкою продукти: яйця, молоко, сир твердий "
                "на адресу Одеса, вул. Дерибасівська 5, бюджет до 600 грн."
            ),
            resume_payload={
                "approved": True,
                "action": "edit",
                "edited_args": {
                    "ingredients": ["яйця", "молоко"],
                    "delivery_address": "Одеса, вул. Дерибасівська 5, кв. 12",
                    "max_budget_uah": 250.0,
                },
            },
        )
        print(f"\n[HITL Edit] interrupted={r_edit['interrupted']}, results={r_edit['results']}")
        assert r_edit["interrupted"] is True
        assert any("250.0 грн" in r and "кв. 12" in r for r in r_edit["results"])

        return {
            "approve": r_approve,
            "reject": r_reject,
            "edit": r_edit,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    # Очищаємо попередню БД перед чистою демонстрацією, щоб agent_state.db містив актуальні сесії
    if DEFAULT_DB_PATH.exists():
        DEFAULT_DB_PATH.unlink()

    summary = {
        "task_1_plan_execute": run_task1_demo(),
        "task_2_persistence": run_task2_demo(DEFAULT_DB_PATH),
        "task_3_agentic_rag": run_task3_demo(),
        "task_4_hitl": run_task4_demo(DEFAULT_DB_PATH),
    }

    out_path = Path(__file__).resolve().parent / "demo_results.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n" + "=" * 70)
    print(f"Усі 4 завдання успішно перевірено! Звіт збережено у {out_path}")
    print(f"База стану SQLite збережена у {DEFAULT_DB_PATH}")
    print("=" * 70)
