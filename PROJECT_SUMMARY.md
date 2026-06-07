# AgentEval — итоговое описание проекта

**Версия:** 0.5.3  
**Дата:** июнь 2025  
**Лицензия:** MIT  
**Python:** 3.10+

---

## Одной строкой

**AgentEval — это «git blame для поведения AI-агента».**

Не eval-фреймворк и не observability-платформа. Система **behavioral regression testing**: один вопрос после каждого изменения кода, промпта или модели:

> **«Я сломал агента?»**

Ответ — в терминале, за одну команду, с объяснением *что* изменилось и *почему*.

---

## Проблема, которую решаем

LLM-агенты — недетерминированные программы без компилятора. `git diff` показывает **ваши** правки, но не **новое поведение** агента: другой tool path, пропавший retrieval, новые ошибки при «нормальном» тексте ответа.

Команды узнают о регрессиях в проде, в Slack или вручную перезапуская промпты. AgentEval даёт тот же regression gate, что pytest для кода — но для **поведения** агента.

---

## Продуктовая модель

### Главный артефакт

```
.agent-eval/baseline.json
```

Baseline = pytest snapshot для поведения агента. Коммитится в git. Сравнивается в CI. Обновляется только когда изменение **намеренное**.

### Три команды — ядро продукта

```bash
agent-eval baseline create --agent NAME   # снимок «когда работало»
agent-eval check --agent NAME             # сломал ли я?
agent-eval explain --agent NAME           # что и почему изменилось
```

### Что AgentEval **не** делает (осознанно)

- Не marketplace метрик и judge-orchestration (это DeepEval / Ragas)
- Не A/B матрицы промптов (это Promptfoo)
- Не дашборды и real-time мониторинг (это Langfuse / LangSmith)
- Не оркестрация агента (не фреймворк)

---

## Как это работает

```
┌─────────────────┐     Trace() / @trace      ┌──────────────┐
│  Ваш агент      │ ─────────────────────────► │  SQLite      │
│  (in-process)   │   steps, prompt, manifest  │  .agent-eval │
└─────────────────┘                            └──────┬───────┘
                                                       │
              baseline create                          │
                       ▼                               │
              ┌─────────────────┐                      │
              │ baseline.json   │◄── committed to git  │
              └────────┬────────┘                      │
                       │                               │
              check / explain                          │
                       ▼                               │
              ┌─────────────────┐     latest run ◄─────┘
              │ Diff engine     │
              │ + Root cause    │
              │ + Verdict       │
              └─────────────────┘
```

1. **Capture** — `Trace()` записывает шаги (tool calls, retrieval, LLM), prompt hash, git manifest, модель.
2. **Baseline** — `baseline create` сериализует fingerprint + output + scores в JSON.
3. **Compare** — `check` сравнивает последний run с baseline → **OK / WARN / FAIL**.
4. **Explain** — полный отчёт: path diff, output diff, git blame на промпт, impact metrics.

---

## Что детектируется

### Verdicts

| Verdict | Exit code | Когда |
|---------|-----------|-------|
| **OK** | 0 | Path, signature, output, RAG metrics, scores — в норме |
| **WARN** | 0 | Мягкая деградация: efficiency или quality ниже drift threshold, но path и output те же |
| **FAIL** | 1 | Регрессия: path, output, score drift, RAG structural, **error drift** |

### Типы регрессий

1. **Path change** — изменилась последовательность tools/steps (`retrieve → search_orders` → `search_web → answer`)
2. **Signature change** — изменился behavioral fingerprint (частота tools, retrieval count, error patterns)
3. **Output change** — другой финальный текст при том же path
4. **Score drift** — `tr.score("quality", N)` упал ниже порога (`score_drift_threshold`, default 0.05)
5. **Error drift** — новые error patterns или ERROR status там, где baseline был чистым
6. **RAG structural** (mode `rag`) — chunks, citations, grounding, empty retrieval

### Root cause (git blame для агентов)

При регрессии система пытается указать **почему**:

- Prompt modified → файл:строка + snippet + unified diff промпта
- Model changed / git commit changed / RAG config changed
- Evidence: prompt hash, git stat, model name

---

## Behavioral Fingerprint v2

Сердце сравнения — структурный отпечаток поведения, а не только текст ответа:

- `behavior_signature` — быстрая проверка равенства в CI
- `tool_sequence` — путь агента
- `tool_frequency`, `tool_argument_patterns`
- `retrieval_count`, `reasoning_steps_count`
- `error_patterns`
- `rag` block (в RAG mode): chunks, sources, citations, grounded_span_ratio

Агент может вернуть «правдоподобный» текст, но **path уже другой** — fingerprint это ловит без LLM-as-judge.

---

## Слои качества (opt-in)

AgentEval **не** строится вокруг LLM-as-judge, но поддерживает три уровня:

| Уровень | Что | Когда включать |
|---------|-----|----------------|
| **Core** | Path + output + fingerprint + blame | Всегда, без API keys |
| **Tier 1 RAG** | Structural metrics (retrieval, citations, grounding) | `--mode rag` |
| **Tier 2 Ragas** | faithfulness, answer_relevancy, context_precision | `baseline create --with-quality-metrics`, extra `[rag]` |
| **LLM Judge** | Вторая модель: score 1–10, summary, issues | `--with-judge`, секция `[judge]` в config, extra `[judge]` |

**LLM Judge (v0.5.3)** — «second opinion», **не меняет exit code**:

```toml
# .agent-eval/config.toml
[judge]
model = gpt-4o-mini
api_key = sk-...              # или AGENT_EVAL_JUDGE_API_KEY / OPENAI_API_KEY
base_url = https://api.openai.com/v1
```

```bash
pip install agent-eval[judge]
agent-eval check --agent order-bot --with-judge
```

Behavioral FAIL + judge «6/10 — answer ignores context» — типичная связка.

---

## CLI — полный список команд

| Команда | Назначение |
|---------|------------|
| `agent-eval init` | Создать `.agent-eval/` и `config.toml` |
| `baseline create` | Snapshot known-good behavior |
| `baseline history` | История версий baseline |
| `baseline diff v1 v2` | Сравнение двух версий |
| `baseline promote v2` | Активировать версию (+ diff report) |
| `check [--json] [--with-judge]` | Regression gate (exit 1 на FAIL) |
| `explain [--json] [--with-judge]` | Полный отчёт с output diff |
| `list` / `show` | Просмотр captured runs |
| `export` | JSON / JSONL / OpenTelemetry |
| `view` | Интерактивный TUI |
| `serve` | Read-only HTTP API |
| `run-tests` | Batch YAML suites + check |

### Флаги и режимы

- `--branch` — baseline per git branch (`.agent-eval/branches/`)
- `--mode rag` — RAG structural fingerprint (`sig_rag_v1`)
- `--json` — structured output для CI / PR bots
- `--with-judge` — дополнительный прогон judge-моделью
- `--with-quality-metrics` — Ragas при создании baseline

---

## Конфигурация

```toml
# .agent-eval/config.toml
[check]
score_drift_threshold = 0.05

[judge]
model = gpt-4o-mini
api_key = sk-...
base_url = https://api.openai.com/v1
```

Переменные окружения:

| Переменная | Назначение |
|------------|------------|
| `AGENT_EVAL_SCORE_DRIFT` | Override порога score drift |
| `AGENT_EVAL_JUDGE_MODEL` | Override модели judge |
| `AGENT_EVAL_JUDGE_API_KEY` | API key для judge |

---

## Интеграция в код

### Trace API (минимум)

```python
from agent_eval.core.trace import Trace

with Trace(agent_name="order-bot") as tr:
    tr.set_prompt(SYSTEM_PROMPT)
    tr.set_model("gpt-4o")
    tr.set_input(user_query)
    tr.step("retrieve", type="retrieval", input=q, output=docs)
    tr.step("search_orders", type="tool_call", input={...}, output=order)
    tr.step("answer", type="llm", output=answer)
    tr.score("quality", 0.82)
```

### Instrument (framework adapters)

```python
import agent_eval

bot = agent_eval.instrument(bot, agent_name="order-bot", framework="pydanticai")
```

Поддерживаемые framework extras: **pydanticai**, **langgraph**, **openai**, **crewai**, **langchain**, **openclaw** (stub-level callbacks).

### Evaluators

`exact_match`, `contains`, `json_schema` — для `run-tests` YAML suites.

---

## Примеры в репозитории

| Пример | Описание |
|--------|----------|
| `examples/order_bot/` | Offline demo, без API keys |
| `examples/rag_pipeline/` | RAG mode + structural metrics |
| `examples/pydanticai_bot/` | PydanticAI integration |
| `examples/langchain_bot/` | LangChain integration |
| `tests/agents/order_bot.yaml` | YAML test suite для `run-tests` |

---

## CI / GitHub Actions

**Committed baseline** в репозитории: `.agent-eval/baseline.json`, `.agent-eval/baselines/v1.json`.

**Composite action** (`action.yml`):

```yaml
- uses: ./
  with:
    agent: order-bot
    install: .
```

**Workflow:** `.github/workflows/agent-eval.yml` — run agent → check → run-tests → explain JSON validation.

**Publish workflow:** `.github/workflows/publish.yml` — `python -m build`, twine check (upload — manual).

---

## Архитектура кодовой базы

```
agent_eval/
├── core/           # Trace, models, manifest, evaluators, prompt_source
├── storage/        # SQLite backend (+ InMemory для тестов)
├── fingerprint/    # Behavioral Fingerprint v2
├── baseline/       # create, versions, history, promote, diff, schema
├── diff/           # compare_run_to_baseline, verdict logic
├── check/          # verdict, score_drift, regression (error drift, WARN)
├── blame/          # root_cause, git_diff
├── explain/        # text report, JSON report, judge report
├── judge/          # LLM judge (optional [judge] extra)
├── rag/            # structural metrics, Ragas bridge
├── cli/            # Typer CLI + TUI view
├── server/         # FastAPI read-only API ([server])
├── export/         # JSON, JSONL, OTel
├── integrations/   # pydanticai, langgraph, openai, crewai, langchain, openclaw
└── runner/         # run-tests YAML runner
```

---

## Optional dependencies

| Extra | Пакеты | Для чего |
|-------|--------|----------|
| `[judge]` | openai | LLM judge (`--with-judge`) |
| `[rag]` | ragas, datasets | Tier 2 quality metrics |
| `[server]` | fastapi, uvicorn | `agent-eval serve` |
| `[pydanticai]` / `[langgraph]` / … | framework SDK | instrument() adapters |
| `[dev]` | pytest, ruff, build, twine, httpx | разработка |
| `[docs]` | mkdocs | документация |

Core install: только `typer` + `pyyaml`. Offline demo работает без API keys.

---

## История версий (кратко)

| Версия | Ключевое |
|--------|----------|
| **0.1** | Core: Trace, baseline create/check/explain, fingerprint v2, git blame |
| **0.2** | Baseline versioning, RAG mode, run-tests, evaluators, GitHub Action |
| **0.3** | Branch baselines, git prompt diff, framework integrations |
| **0.4** | TUI view, OTel export, FastAPI server, Ragas bridge |
| **0.5.0** | baseline diff, score drift, RAG manifest |
| **0.5.1** | `--json`, config.toml, MkDocs |
| **0.5.2** | Error drift, WARN verdict |
| **0.5.3** | LLM judge (`[judge]` + `--with-judge`) |

---

## Тесты и качество

- **47 pytest tests** — regression, integrations, server, JSON, judge, RAG, branch baselines
- **ruff** — lint clean
- **build + twine check** — готовность к PyPI upload

```bash
pip install -e ".[dev]"
pytest
ruff check .
python -m build && twine check dist/*
```

---

## Позиционирование vs конкуренты

| Инструмент | Фокус | AgentEval |
|------------|-------|-----------|
| **Promptfoo** | Authored test cases, prompt A/B | AgentEval: baseline = test, ловит tool path |
| **DeepEval / Ragas** | LLM-as-judge, metric library | AgentEval: behavioral regression, blame |
| **Langfuse / LangSmith** | Observability, dashboards | AgentEval: terminal-first, git-native baseline |

**Правило выбора:**

- Нужен regression gate на **поведение** агента после каждого PR → **AgentEval**
- Нужна библиотека метрик / judge suite → DeepEval / Ragas
- Нужны authored assertions и A/B → Promptfoo
- **Идеально:** AgentEval (behavior) **+** один из eval tools (quality)

Подробнее: [COMPETITION.md](./COMPETITION.md)

---

## Что сделано vs что осталось

### ✅ Реализовано (spec v0.1–v0.5)

- Trace API + SQLite storage
- Behavioral Fingerprint v2 + behavior_signature
- baseline create / check / explain / history / promote / diff
- Git blame root cause + prompt diff
- Branch-aware baselines
- RAG mode (structural Tier 1 + Ragas Tier 2)
- Verdicts OK / WARN / FAIL + error drift
- Score drift из config
- JSON output для CI
- LLM judge (informational)
- TUI view, OTel export, read-only server
- Framework integrations (stub-level)
- run-tests YAML runner
- GitHub Action composite + workflows
- MkDocs docs, CHANGELOG, publish prep

### ⏳ Не сделано / partial

- Multi-case baselines (несколько сценариев в одном baseline)
- Deep integrations (real callbacks вместо stubs)
- PyPI live upload (build готов, upload — manual)
- Hero screenshot в README
- Marketplace publish GitHub Action
- Judge score в baseline для drift comparison

---

## Типичный workflow разработчика

```bash
# 1. Интеграция
pip install agent-eval
# обернуть агента в Trace() или instrument()

# 2. Первый хороший прогон
python my_agent/run.py
agent-eval baseline create --agent my-bot

# 3. Закоммитить baseline
git add .agent-eval/baseline.json
git commit -m "Add behavior baseline for my-bot"

# 4. После каждого изменения
python my_agent/run.py
agent-eval check --agent my-bot          # CI gate
agent-eval explain --agent my-bot        # debug
agent-eval check --agent my-bot --with-judge  # + second opinion

# 5. Намеренное изменение поведения
python my_agent/run.py
agent-eval baseline promote <run-id>     # или create с новым tag
```

---

## Итог

**AgentEval v0.5.3** — рабочий behavioral regression testing toolkit для AI-агентов:

- Отвечает на один вопрос: **«сломал ли я агента?»**
- Детерминированный CI gate без обязательных LLM calls
- Git-native baseline + blame при регрессии
- Опциональные слои качества: Ragas, LLM judge
- Terminal-first, без vendor lock-in

Это не замена DeepEval для «насколько хорош ответ», и не замена Langfuse для прод-мониторинга. Это **pytest + git blame для поведения агента** — ниша, которую eval-фреймворки закрывают слабо.

---

*Спецификация: [agent_eval_spec.md](./agent_eval_spec.md)*  
*Quick start: [README.md](./README.md)*  
*Changelog: [CHANGELOG.md](./CHANGELOG.md)*
