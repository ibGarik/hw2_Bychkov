# Кулінарний Plan-and-Execute AI-агент з пам'яттю, Agentic RAG та HITL (ДЗ №2)

## 1. Опис проєкту та архітектура

Проєкт розширює кулінарного ReAct-агента з ДЗ №1 (**«Що приготувати з продуктів на фото»**) до production-орієнтованої архітектури **Plan-and-Execute** у **LangGraph** із трьома ключовими можливостями:
1. **Persistence (`SqliteSaver`)** — збереження стану виконання у файлі `agent_state.db` між запусками процесу та ізоляція сесій через `thread_id`.
2. **Agentic RAG (`ChromaDB`)** — кулінарна база знань із 10 документів; агент самостійно вирішує, коли звертатися до `search_knowledge`, а коли викликати спеціалізовані інструменти.
3. **Human-in-the-Loop (`HITL`)** — зупинка графа через `interrupt()` перед виконанням ризикової дії та відновлення через `Command(resume=...)` зі сценаріями `approve`, `reject` і `edit`.

### Схема графа (`plan_execute.py`)

```text
START ──▶ planner ──▶ executor ──▶ replanner ──▶ END (completed=True)
                         ▲              │
                         └──────────────┘ (continue / replan)
```

- **`planner`** — формує структурований план `Plan(goal, steps)` через `llm.with_structured_output(Plan)`.
- **`executor`** — виконує один поточний крок плану (`plan[current_step]`) за ітерацію, викликаючи відповідний інструмент або формуючи проміжний результат. Якщо ввімкнено HITL і викликано ризиковий інструмент, зупиняє виконання через `interrupt()`.
- **`replanner`** — оцінює прогрес виконання та приймає структуроване рішення `ReplanDecision(action, updated_steps, reasoning)`:
  - `continue` — перейти до наступного кроку;
  - `replan` — оновити залишкові кроки плану (наприклад, коли страва не пройшла перевірку на алергени або холодильник порожній);
  - `finish` — завершити виконання, якщо ціль досягнута.

---

## 2. Структура проєкту

```text
hw2_Bychkov/
├── tools.py            # 4 інструменти з ДЗ №1 + ризиковий tool order_missing_ingredients (Pydantic v2)
├── knowledge.py        # ChromaDB PersistentClient (10 документів) + search_knowledge tool
├── plan_execute.py     # LangGraph: planner, executor, replanner + SqliteSaver
├── hitl.py             # Human-in-the-Loop: interrupt() + approve / reject / edit
├── demo.py             # Комплексна демонстрація та перевірка всіх 4 завдань
├── demo_results.json   # Збережені фактичні результати запуску demo.py
├── agent_state.db      # SQLite-база збережених станів (генерується SqliteSaver)
├── requirements.txt    # Залежності проєкту
├── .env                # Ключ GOOGLE_API_KEY (не комітиться)
└── README.md           # Документація проєкту
```

---

## 3. База знань (`knowledge.py`)

Для **Agentic RAG** використано `chromadb.PersistentClient(path="./chroma_db")` із колекцією `culinary_knowledge`, що містить **10 змістовних документів** (по 2–4 речення кожен):
- `doc_01_substitutions_lactose` — заміна молока, вершкового масла та сиру без лактози;
- `doc_02_substitutions_eggs_gluten` — веганська заміна яєць і безглютенові альтернативи;
- `doc_03_poultry_safety` — безпечна внутрішня температура курки (74°C) та зберігання;
- `doc_04_mushrooms_prep` — правильна підготовка та обсмажування печериць;
- `doc_05_pasta_al_dente` — технологія варіння пасти *al dente*;
- `doc_06_omelet_technique` — техніка приготування ніжного омлету;
- `doc_07_oils_smoke_point` — точки димлення різних олій та вершкового масла;
- `doc_08_spices_pairing` — поєднання спецій і прянощів;
- `doc_09_borscht_rules` — правила приготування українського борщу;
- `doc_10_storage_and_allergens` — зберігання готових страв і контроль алергенів.

Інструмент `search_knowledge(query: str)` повертає топ-3 найрелевантніші документи з ChromaDB.

---

## 4. Ризиковий інструмент та HITL flow (`hitl.py`)

Як незворотну (фінансову) дію у кулінарному домені реалізовано інструмент `order_missing_ingredients(ingredients, delivery_address, max_budget_uah)` із Pydantic-валідацією адреси, непустого списку продуктів і бюджету (`50..5000` грн).

Потік виконання HITL:
1. Граф компілюється з `checkpointer=SqliteSaver(...)` та `enable_hitl=True`.
2. Коли `executor` бачить виклик інструмента з `RISKY_TOOL_NAMES`, він викликає `interrupt({...})` із деталями дії та параметрами.
3. Оператор переглядає запит у `__interrupt__` (або `app.get_state(config).tasks`) та відновлює граф через `app.invoke(Command(resume=...), config)`:
   - **Approve:** `{"approved": True}` — інструмент виконується з вихідними параметрами.
   - **Reject:** `{"approved": False, "reason": "..."}` — інструмент **не виконується**, у результат записується причина відмови.
   - **Edit:** `{"approved": True, "action": "edit", "edited_args": {...}}` — інструмент виконується зі зміненими оператором параметрами.

---

## 5. Інструкція запуску

1. Встановіть залежності:
   ```bash
   pip install -r requirements.txt
   ```
2. Переконайтеся, що у файлі `.env` задано ключ API Gemini:
   ```env
   GOOGLE_API_KEY=ваш_ключ_gemini
   ```
3. Запустіть окремі модулі або повну комплексну перевірку всіх 4 завдань:
   ```bash
   python tools.py
   python knowledge.py
   python plan_execute.py
   python hitl.py
   python demo.py
   ```

---

## 6. Аналіз результатів виконання (`demo.py`)

Усі 4 завдання успішно пройшли перевірку (фактичні результати збережено у `demo_results.json` та `agent_state.db`):

1. **Plan-and-Execute (Завдання 1):**
   - На запиті з `fridge_02.jpg` (`без глютену`, до 30 хв, на 2 порції) агент виявив, що `Паста з куркою та печерицями у вершковому соусі` містить глютен, **перепланував** кроки через `replanner` та перейшов до безглютенової страви `Куряче філе з печерицями та часником на сковороді`, підтвердив `gluten_free` і розрахував калорійність (`580 ккал` на 2 порції).
   - На запиті з `empty_fridge.jpg` коректно обробив порожній холодильник і завершив виконання.
2. **Persistence та `SqliteSaver` (Завдання 2):**
   - Сесія `session-persist-001` була примусово зупинена після 1-го кроку (`step=1, next=('executor',), completed=False`).
   - Після закриття з'єднання та створення нового екземпляра `SqliteSaver` і графа стан успішно відновився (`step=1`), і виклик `invoke(None, config)` завершив решту кроків (`3/3`, `completed=True`).
   - Паралельний `thread_id='session-independent-002'` зберіг власний незалежний стан.
3. **Agentic RAG (Завдання 3):**
   - На довідковому запиті (безлактозні замінники та температура курки) агент самостійно обрав `search_knowledge`.
   - На запиті підрахунку калорійності омлету (`calculate_dish_nutrition`) агент **не викликав** `search_knowledge`, а одразу використав спеціалізований інструмент (`960 ккал` на 3 порції).
4. **Human-in-the-Loop (Завдання 4):**
   - Усі 3 сценарії (`hitl-approve-001`, `hitl-reject-001`, `hitl-edit-001`) зупинялися на `interrupt()`.
   - Після `Command(resume=...)` сценарій `approve` оформив замовлення (`230.0 грн`), `reject` скасував дію без виклику інструмента, а `edit` виконав замовлення зі зміненими параметрами (`['яйця', 'молоко']`, `кв. 12`, ліміт `250.0 грн`).
