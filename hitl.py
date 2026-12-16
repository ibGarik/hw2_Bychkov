"""
Модуль Human-in-the-Loop (HITL) для Plan-and-Execute агента.

Використовує `interrupt()` перед виконанням ризикового інструмента
`order_missing_ingredients` (платне замовлення доставки продуктів) та
`Command(resume=...)` для сценаріїв:
1. approve — підтвердження без змін;
2. reject — відхилення оператором;
3. edit — редагування параметрів (наприклад, бюджету чи списку продуктів) і виконання.
"""

from pathlib import Path
from typing import Any

from langgraph.types import Command

from knowledge import search_knowledge
from plan_execute import (
    DEFAULT_DB_PATH,
    build_plan_execute_graph,
    create_sqlite_saver,
    make_initial_state,
)
from tools import RISKY_TOOLS, SAFE_TOOLS


def create_hitl_app(db_path: Path | str = DEFAULT_DB_PATH):
    """Створює Plan-and-Execute граф із підключеним SqliteSaver та HITL."""
    conn, saver = create_sqlite_saver(db_path)
    app = build_plan_execute_graph(
        tools=[*SAFE_TOOLS, search_knowledge, *RISKY_TOOLS],
        checkpointer=saver,
        enable_hitl=True,
    )
    return conn, app


def run_hitl_scenario(
    app: Any,
    thread_id: str,
    query: str,
    resume_payload: dict[str, Any],
) -> dict[str, Any]:
    """Запускає HITL-сценарій: старт -> interrupt -> перегляд деталей -> resume."""
    config = {"configurable": {"thread_id": thread_id}}

    # 1. Перший запуск — граф зупиниться на interrupt() перед ризиковим tool
    initial_out = app.invoke(make_initial_state(query), config=config)
    interrupts = initial_out.get("__interrupt__", [])
    if not interrupts:
        state_snapshot = app.get_state(config)
        if state_snapshot.tasks and state_snapshot.tasks[0].interrupts:
            interrupts = state_snapshot.tasks[0].interrupts

    interrupt_info = interrupts[0].value if interrupts else None

    # 2. Відновлення виконання з рішенням людини через Command(resume=...)
    final_out = app.invoke(Command(resume=resume_payload), config=config)
    return {
        "thread_id": thread_id,
        "interrupted": bool(interrupt_info),
        "interrupt_payload": interrupt_info,
        "resume_payload": resume_payload,
        "current_step": final_out.get("current_step"),
        "results": final_out.get("results", []),
        "completed": final_out.get("completed", False),
    }


if __name__ == "__main__":
    print("=== Демонстрація HITL (Завдання 4: approve / reject / edit) ===\n")
    conn, hitl_app = create_hitl_app()
    try:
        # Сценарій 1: Approve
        res_approve = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-demo-approve",
            query=(
                "Замов із доставкою відсутні продукти: вершки, пармезан "
                "на адресу Київ, вул. Хрещатик 10, бюджет до 400 грн."
            ),
            resume_payload={"approved": True},
        )
        print("1) APPROVE:")
        print(f"   Interrupted: {res_approve['interrupted']}")
        print(f"   Payload: {res_approve['interrupt_payload']}")
        print(f"   Results: {res_approve['results']}\n")

        # Сценарій 2: Reject
        res_reject = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-demo-reject",
            query=(
                "Замов із доставкою продукти: трюфель чорний, лобстер "
                "на адресу Львів, пл. Ринок 1, бюджет до 4500 грн."
            ),
            resume_payload={"approved": False, "reason": "Занадто дорого, не замовляємо"},
        )
        print("2) REJECT:")
        print(f"   Interrupted: {res_reject['interrupted']}")
        print(f"   Payload: {res_reject['interrupt_payload']}")
        print(f"   Results: {res_reject['results']}\n")

        # Сценарій 3: Edit
        res_edit = run_hitl_scenario(
            hitl_app,
            thread_id="hitl-demo-edit",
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
        print("3) EDIT:")
        print(f"   Interrupted: {res_edit['interrupted']}")
        print(f"   Payload: {res_edit['interrupt_payload']}")
        print(f"   Results: {res_edit['results']}\n")
    finally:
        conn.close()
