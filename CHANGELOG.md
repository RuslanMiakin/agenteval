# Changelog

## 0.5.3

- Optional LLM judge: `[judge]` in config (model, api_key, base_url) + `--with-judge` on `check`/`explain`
- Judge review is informational only (does not change exit code); requires `pip install agent-eval[judge]`

## 0.5.2

- Error drift: new error patterns fail `check` (spec regression type #4)
- WARN verdict when only tool efficiency degrades (path/output unchanged); exit code 0

## 0.5.1

- Structured JSON output: `check --json`, `explain --json`, server `?format=json`
- Project config: `.agent-eval/config.toml` via `agent-eval init`
- Score drift threshold from config or `AGENT_EVAL_SCORE_DRIFT`
- MkDocs site (`docs/`, `mkdocs.yml`)
- CI: `run-tests` and explain JSON validation jobs

## 0.5.0

- `baseline diff v1 v2` — compare baseline versions
- Score drift detection on quality metrics
- RAG manifest attribution (`set_rag_config`)
- Promote prints diff vs previous active baseline

## 0.4.x

- OpenClaw and LangChain adapters
- TUI `agent-eval view`
- OTel / JSONL export
- Ragas bridge (`[rag]` extra)
- FastAPI read-only server (`[server]` extra)

## 0.3.x

- Branch-aware baselines (`--branch`)
- Git prompt diff in blame engine
- Runtime integrations: pydanticai, langgraph, openai, crewai

## 0.2.x

- Baseline versioning: history, promote, versioned dir
- RAG mode (`--mode rag`, `sig_rag_v1`)
- `run-tests`, evaluators, GitHub Action workflow

## 0.1.x

- Core product: `baseline create`, `check`, `explain`
- Fingerprint v2 + `behavior_signature`
- Trace API, SQLite storage, git-blame root cause
