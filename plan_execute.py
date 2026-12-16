"""
Модуль Plan-and-Execute агента у LangGraph з persistence (SqliteSaver)
та підтримкою Agentic RAG (`search_knowledge`) і HITL (`interrupt`).

Архітектура графа:
    START -> planner -> executor -> replanner -> (executor або END)
"""

import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from knowledge import search_knowledge
from tools import RISKY_TOOL_NAMES, SAFE_TOOLS

# Завантажуємо змінні середовища (.env поруч із модулем)
load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "agent_state.db"


# ==============================================================================
# Structured Output Models (Pydantic v2)
# ==============================================================================


class Plan(BaseModel):
    """Структурований план виконання задачі користувача."""

    goal: str = Field(description="Головна ціль задачі, яку потрібно досягти")
    steps: list[str] = Field(
        description="Послідовний список із 1–5 конкретних, виконуваних кроків"
    )


class ReplanDecision(BaseModel):
    """Рішення вузла replanner щодо подальшого виконання плану."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue — виконати наступний крок поточного плану; "
            "replan — оновити залишкові кроки плану; "
            "finish — завершити виконання, бо ціль уже досягнута"
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Новий список залишкових кроків (обов'язковий лише якщо action='replan')",
    )
    reasoning: str = Field(
        description="Коротке обґрунтування прийнятого рішення українською мовою"
    )


# ==============================================================================
# State
# ==============================================================================


class PlanExecuteState(TypedDict):
    """Стан графа Plan-and-Execute."""

    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool


# ==============================================================================
# Допоміжні функції
# ==============================================================================


def _extract_text(message: Any) -> str:
    """Акуратно витягує текстовий вміст із повідомлення LangChain/Gemini."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return " ".join(p for p in parts if p).strip()
    return str(content).strip()


def create_sqlite_saver(db_path: Path | str = DEFAULT_DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Створює файловий SqliteSaver для збереження стану між запусками."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    return conn, saver


def build_plan_execute_graph(
    tools: list | None = None,
    checkpointer: SqliteSaver | None = None,
    enable_hitl: bool = False,
    model_name: str = DEFAULT_MODEL,
):
    """Створює та компілює LangGraph для архітектури Plan-and-Execute.

    Args:
        tools: Список інструментів для executor. За замовчуванням SAFE_TOOLS + search_knowledge.
        checkpointer: Опціональний checkpointer (SqliteSaver) для persistence та HITL.
        enable_hitl: Якщо True, перед викликом інструментів із RISKY_TOOL_NAMES
            виконується `interrupt()` для підтвердження людиною.
        model_name: Назва моделі Google Gemini.
    """
    active_tools = tools if tools is not None else [*SAFE_TOOLS, search_knowledge]
    tools_by_name = {t.name: t for t in active_tools}
    tool_descriptions = "\n".join(
        f"- {t.name}: {(t.description or '').splitlines()[0]}" for t in active_tools
    )

    llm = ChatGoogleGenerativeAI(model=model_name)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    llm_with_tools = llm.bind_tools(active_tools)

    # ── 1. Planner Node ──────────────────────────────────────────────────────
    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Генерує початковий структурований план виконання задачі."""
        # Якщо план уже існує (наприклад, при відновленні) — не перезаписуємо
        if state.get("plan") and state.get("current_step", 0) > 0:
            return {}

        user_msg = _extract_text(state["messages"][0]) if state.get("messages") else ""
        prompt = (
            "Ти — кулінарний AI-планувальник. Склади чіткий план виконання запиту користувача.\n"
            f"Запит користувача: {user_msg}\n\n"
            f"Доступні інструменти:\n{tool_descriptions}\n\n"
            "Правила:\n"
            "1. Розбий задачу на 1–5 конкретних, послідовних кроків (якщо задачу можна виконати "
            "одним інструментом — створи 1 крок, не додавай зайвих кроків).\n"
            "2. Для довідкових кулінарних питань (заміна продуктів, правила безпеки, температури, "
            "зберігання, спеції) плануй звернення до бази знань `search_knowledge`.\n"
            "3. Для роботи з фото, підбору рецептів, перевірки алергенів, підрахунку калорій "
            "або замовлення продуктів плануй відповідні спеціалізовані інструменти. "
            "НЕ плануй `search_knowledge`, якщо задача вирішується напряму через "
            "`calculate_dish_nutrition`, `search_recipes_by_ingredients`, "
            "`check_allergens_and_diet` або `recognize_ingredients_from_photo`.\n"
            "4. Пиши українською мовою."
        )
        plan: Plan = planner_llm.invoke(prompt)
        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "messages": [
                AIMessage(content=f"Ціль: {plan.goal}\nПлан: {plan.steps}")
            ],
        }

    # ── 2. Executor Node ─────────────────────────────────────────────────────
    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Виконує один поточний крок плану за допомогою доступних інструментів."""
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])
        if step_idx >= len(plan):
            return {"completed": True}

        current_step = plan[step_idx]
        prior_results = "\n".join(state.get("results", [])) or "Немає"
        user_msg = _extract_text(state["messages"][0]) if state.get("messages") else ""

        prompt = (
            "Ти — виконавець одного кроку кулінарного плану.\n"
            f"Початковий запит користувача: {user_msg}\n"
            f"Головна ціль: {state.get('goal', '')}\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {current_step}\n"
            f"Результати попередніх кроків:\n{prior_results}\n\n"
            "Виконай ЛИШЕ поточний крок. Виклич потрібний інструмент (або кілька, якщо це "
            "необхідно саме для цього кроку), або сформулюй відповідь на основі попередніх даних."
        )
        response = llm_with_tools.invoke(prompt)

        step_outputs: list[str] = []
        if getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]

                # Перевірка HITL для ризикових інструментів
                if enable_hitl and tool_name in RISKY_TOOL_NAMES:
                    decision = interrupt(
                        {
                            "action": tool_name,
                            "args": tool_args,
                            "step": current_step,
                            "message": (
                                f"Підтвердіть ризикову дію перед виконанням:\n"
                                f"Інструмент: {tool_name}\n"
                                f"Параметри: {tool_args}"
                            ),
                        }
                    )

                    # Підтримка approve / edit / reject через Command(resume=...)
                    if isinstance(decision, dict):
                        decision_type = str(decision.get("action", "")).lower()
                        approved = bool(decision.get("approved", False)) or decision_type in {
                            "approve",
                            "edit",
                        }
                        if decision_type == "reject":
                            approved = False

                        if approved:
                            final_args = decision.get("edited_args") or decision.get("args") or tool_args
                            tool_fn = tools_by_name.get(tool_name)
                            if tool_fn is None:
                                step_outputs.append(f"{tool_name}: інструмент не знайдено")
                            else:
                                try:
                                    out = tool_fn.invoke(final_args)
                                    prefix = (
                                        f"{tool_name} (змінені параметри: {final_args})"
                                        if final_args != tool_args
                                        else tool_name
                                    )
                                    step_outputs.append(f"{prefix}: {out}")
                                except Exception as exc:
                                    step_outputs.append(f"{tool_name} (помилка): {exc}")
                        else:
                            reason = decision.get("reason", "відхилено користувачем")
                            step_outputs.append(
                                f"{tool_name}: Дію скасовано оператором (причина: {reason})."
                            )
                    else:
                        step_outputs.append(
                            f"{tool_name}: Дію скасовано (некоректне рішення оператора)."
                        )
                else:
                    tool_fn = tools_by_name.get(tool_name)
                    if tool_fn is None:
                        step_outputs.append(f"{tool_name}: інструмент не знайдено")
                    else:
                        try:
                            out = tool_fn.invoke(tool_args)
                            step_outputs.append(f"{tool_name}: {out}")
                        except Exception as exc:
                            step_outputs.append(f"{tool_name} (помилка): {exc}")
        else:
            text_out = _extract_text(response)
            step_outputs.append(text_out or "Крок виконано без виклику інструментів.")

        combined_result = " | ".join(step_outputs)
        new_results = [*state.get("results", []), f"Крок {step_idx + 1} ({current_step}): {combined_result}"]
        return {
            "current_step": step_idx + 1,
            "results": new_results,
            "messages": [AIMessage(content=f"Виконано крок {step_idx + 1}: {combined_result}")],
        }

    # ── 3. Replanner Node ────────────────────────────────────────────────────
    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Оцінює прогрес і вирішує: продовжити, перепланувати чи завершити."""
        plan = state.get("plan", [])
        step_idx = state.get("current_step", 0)
        results = state.get("results", [])

        if step_idx >= len(plan):
            summary = "\n".join(results)
            return {
                "completed": True,
                "messages": [AIMessage(content=f"Усі кроки плану виконано.\nПідсумок:\n{summary}")],
            }

        remaining = plan[step_idx:]
        prompt = (
            "Ти — контролер виконання плану (replanner).\n"
            f"Головна ціль: {state.get('goal', '')}\n"
            f"Поточний план: {plan}\n"
            f"Виконано кроків: {step_idx} із {len(plan)}\n"
            f"Отримані результати:\n" + ("\n".join(results) or "Немає") + "\n"
            f"Залишилось виконати: {remaining}\n\n"
            "Прийми рішення:\n"
            "- 'continue', якщо залишкові кроки ще актуальні і їх потрібно виконати далі;\n"
            "- 'replan', якщо через отримані результати (наприклад, порожній холодильник, "
            "невідповідність алергенам або відмова користувача) потрібно змінити залишкові кроки "
            "(тоді заповни `updated_steps`);\n"
            "- 'finish', якщо головна ціль уже повністю досягнута."
        )
        decision: ReplanDecision = replanner_llm.invoke(prompt)

        if decision.action == "finish":
            return {
                "completed": True,
                "messages": [AIMessage(content=f"Завершено ({decision.reasoning})")],
            }

        if decision.action == "replan" and decision.updated_steps:
            # Оновлюємо лише залишкові кроки, зберігаючи вже виконану частину
            new_plan = [*plan[:step_idx], *decision.updated_steps]
            return {
                "plan": new_plan,
                "messages": [
                    AIMessage(
                        content=f"План оновлено ({decision.reasoning}): {decision.updated_steps}"
                    )
                ],
            }

        return {
            "messages": [AIMessage(content=f"Продовжуємо план ({decision.reasoning})")]
        }

    def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("completed"):
            return "__end__"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_end)

    return graph.compile(checkpointer=checkpointer)


def make_initial_state(query: str) -> PlanExecuteState:
    """Формує початковий стан для запуску Plan-and-Execute агента."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
    }


if __name__ == "__main__":
    print("=== Демонстрація Plan-and-Execute (Завдання 1) ===")
    app = build_plan_execute_graph()
    res = app.invoke(
        make_initial_state(
            "Перевір, що є на фото fridge_01.jpg, підбери швидкий рецепт до 20 хв і порахуй калорійність на 2 порції."
        )
    )
    print(f"Ціль: {res['goal']}")
    print(f"План: {res['plan']}")
    print(f"Виконано кроків: {res['current_step']}/{len(res['plan'])}")
    print("Результати:")
    for r in res["results"]:
        print(f"  - {r}")
