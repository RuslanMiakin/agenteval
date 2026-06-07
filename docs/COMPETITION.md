# AgentEval vs the Landscape

Honest comparison. No marketing fluff. For each tool: what it does well, where AgentEval wins, where AgentEval loses, and **when to use which**.

---

## TL;DR — Why install AgentEval?

Install AgentEval when you need to answer after every change:

> **"Did I just break my agent?"**

Not "what's the BLEU score?" Not "browse traces in a dashboard." Not "run my 200 authored test cases."

Install AgentEval when you want **pytest snapshots for agent behavior** — with **git blame** when something regresses.

| You need… | Use |
|-----------|-----|
| Regression gate on agent behavior (path + output) | **AgentEval** |
| Authored eval cases + prompt A/B matrices | Promptfoo |
| RAG/LLM metric library + LLM-as-judge | DeepEval or Ragas |
| Production observability + team dashboard | Langfuse or LangSmith |
| All of the above | AgentEval **+** one of the others (they complement) |

---

## Promptfoo

**What it is:** CLI-first prompt testing. YAML configs, assertions, A/B providers, red-teaming plugins, CI integration.

**What it does well:**

- Mature assertion language (`contains`, `javascript`, `llm-rubric`, …)
- Matrix testing across prompts × models × datasets
- Strong CI story; widely adopted for prompt iteration
- You **define** expected behavior explicitly

### Where Promptfoo wins

| Scenario | Why Promptfoo |
|----------|---------------|
| Prompt A/B before picking a winner | Built for comparing variants side-by-side |
| Red-teaming / safety evals | Plugin ecosystem |
| You already have 50 authored test cases | Sunk cost; Promptfoo runs them well |
| Non-agent prompts (single-shot completion) | Lighter weight than agent regression |

### Where AgentEval wins

| Scenario | Why AgentEval |
|----------|---------------|
| Agent with tools — output OK but **path changed** | Fingerprint catches `retrieve → search_web` even if answer similar |
| Don't want to maintain `expected:` per case | Baseline **is** the test; first good run snapshots behavior |
| "Who broke this?" in a PR | `Root cause: Prompt modified 3 lines above.` — Promptfoo says `assertion failed` |
| Artifact in repo | `baseline.json` next to code — same as pytest snapshots |

### Honest weakness of AgentEval vs Promptfoo

- AgentEval is **weaker** for deliberate prompt experimentation (A/B grids, provider matrices)
- AgentEval **does not** replace hand-written adversarial test cases for safety
- Promptfoo has larger community and more examples today

### Verdict

**Use Promptfoo** if you're optimizing prompts with authored assertions and A/B tests.

**Use AgentEval** if you have a running agent and want regression detection without maintaining an eval suite — especially when **tool routing** matters.

**Use both:** Promptfoo for curated safety/quality cases; AgentEval as behavioral regression gate on the full agent.

---

## DeepEval

**What it is:** Python evaluation framework. 50+ metrics, LLM-as-judge, pytest integration, benchmark datasets.

**What it does well:**

- Rich metric library (hallucination, faithfulness, toxicity, …)
- `deepeval test run` feels like pytest for LLM outputs
- LLM-as-judge built in
- Good for RAG pipeline quality scoring

### Where DeepEval wins

| Scenario | Why DeepEval |
|----------|--------------|
| "Is this answer faithful to context?" | Faithfulness / hallucination metrics |
| Benchmark against published datasets | MMLU, etc. via integrations |
| Team wants numeric quality scores | Metric-first design |
| Unit-test style assertions on LLM output | `@assert_test` decorators |

### Where AgentEval wins

| Scenario | Why AgentEval |
|----------|---------------|
| Behavior path regression | DeepEval scores output; rarely diffs tool sequences |
| Zero eval authoring | DeepEval requires test cases + metric wiring |
| CI output humans paste in PRs | `Expected: retrieve → search_orders` vs `score: 0.71` |
| Git-native behavior versioning | `baseline history` / `promote` — not DeepEval's model |
| Local, no judge API costs for core flow | DeepEval often needs LLM calls for metrics |

### Honest weakness of AgentEval vs DeepEval

- AgentEval **does not** ship 50 metrics or LLM-as-judge in core
- AgentEval is **not** a research benchmark runner
- DeepEval is better when quality **measurement** (not regression) is the goal

### Verdict

**Use DeepEval** when you need metric suites and LLM judges to **score** quality.

**Use AgentEval** when you need to **detect and explain** behavior drift after code/prompt/model changes.

**Not either/or:** DeepEval scores can feed AgentEval baseline as optional `quality` dimension.

---

## RAGAS

**What it is:** RAG-focused evaluation library. Faithfulness, answer relevance, context precision/recall. Academic lineage.

**What it does well:**

- RAG-specific metrics that practitioners actually use
- Integrates with LangChain, LlamaIndex
- Good for evaluating retrieval + generation pipeline quality
- Clear focus: does RAG work?

### Where Ragas wins

| Scenario | Why Ragas |
|----------|-----------|
| Evaluate retrieval quality | Context precision/recall |
| RAG faithfulness scoring | Core competency |
| Research / paper reproducibility | Published metric definitions |
| Pipeline tuning (chunk size, embedder) | Metric deltas guide tuning |

### Where AgentEval wins

| Scenario | Why AgentEval |
|----------|---------------|
| Agent stopped retrieving entirely | Ragas may score one run; AgentEval fails `check` on path change |
| Regression in CI without metric interpretation | Pass/fail + explain, not "context recall 0.62" |
| Non-RAG agents (tool-calling, multi-step) | Ragas is RAG-centric |
| Behavior snapshot in git | Ragas produces run scores, not committed behavior contract |

### Honest weakness of AgentEval vs Ragas

- AgentEval **does not** specialize in RAG retrieval metrics
- Ragas is **better** for diagnosing *why* RAG quality is low (retrieval vs generation)
- AgentEval won't replace Ragas for RAG pipeline optimization

### Verdict

**Use Ragas** to tune and measure RAG pipeline quality (chunk size, embedder, retrieval strategy).

**Use AgentEval** to ensure RAG behavior doesn't regress when you change config — including cases where the answer still looks fine but retrieval collapsed.

**Use AgentEval RAG Mode (`--mode rag`)** for committed baseline regression on chunks, sources, citations, and grounding — with optional Ragas scores as Tier 2 dimensions. See [agent_eval_spec.md §5](./agent_eval_spec.md).

**Stack:** Ragas for tuning sessions; AgentEval RAG Mode as CI gate on `baseline.json`.

---

## Langfuse

**What it is:** Open-source LLM engineering platform. Tracing, prompts, evals, datasets, self-hosted or cloud.

**What it does well:**

- Unified trace UI for LLM apps
- Prompt management + versioning
- Dataset + eval runs linked to traces
- Self-hostable observability
- Good SDK coverage

### Where Langfuse wins

| Scenario | Why Langfuse |
|----------|--------------|
| Team needs shared trace dashboard | Core product |
| Debug production incidents | Search traces, see latency/cost |
| Prompt versioning in platform | Built-in prompt registry |
| Long-running eval campaigns on datasets | UI + storage for history |

### Where AgentEval wins

| Scenario | Why AgentEval |
|----------|---------------|
| Regression gate in CI without SaaS | Local `check`; baseline in repo |
| No account / no UI setup | `pip install` → terminal output |
| Behavior diff as PR artifact | Expected/Actual paths in CI log |
| Tool path regression | Langfuse shows spans; doesn't default to behavioral regression vs committed baseline |
| Offline / air-gapped | SQLite + JSON, no server |

### Honest weakness of AgentEval vs Langfuse

- AgentEval **has no dashboard** — bad for exploring 1000 production traces
- AgentEval **does not** manage prompts centrally
- Langfuse is **better** for ongoing production monitoring
- AgentEval is single-developer / CI scale, not team observability

### Verdict

**Use Langfuse** for observability, prompt registry, and team debugging.

**Use AgentEval** for behavioral regression testing in git workflow.

**Complementary:** Langfuse watches production; AgentEval blocks regressions before merge.

---

## LangSmith

**What it is:** LangChain's commercial LLM ops platform. Tracing, evals, datasets, monitoring, playground.

**What it does well:**

- Deep LangChain / LangGraph integration
- Enterprise features, access control
- Evaluator marketplace
- Production monitoring for LangChain apps
- Playground for iteration

### Where LangSmith wins

| Scenario | Why LangSmith |
|----------|---------------|
| Already all-in on LangChain ecosystem | Native integration |
| Enterprise compliance + hosted | LangSmith's business |
| Dataset eval at scale with UI | Mature workflow |
| Real-time production monitoring | Alerting, dashboards |

### Where AgentEval wins

| Scenario | Why AgentEval |
|----------|---------------|
| Framework-agnostic regression | Not locked to LangChain |
| Baseline committed in **your** repo | LangSmith data lives in their platform |
| Viral-local demo: blame output in terminal | LangSmith → open dashboard |
| Detect tool routing regression vs snapshot | LangSmith traces; AgentEval diffs against baseline |
| No vendor account | Local-first |

### Honest weakness of AgentEval vs LangSmith

- AgentEval **no** enterprise SSO, RBAC, hosted SLA
- AgentEval **weaker** LangGraph story until v0.2 adapter ships
- LangSmith **better** if org already pays for LangChain stack
- AgentEval won't replace production monitoring

### Verdict

**Use LangSmith** if you're a LangChain shop wanting hosted ops.

**Use AgentEval** for portable, git-native behavioral regression — any framework, no account.

---

## Summary Matrix

| Capability | Promptfoo | DeepEval | Ragas | Langfuse | LangSmith | **AgentEval** |
|------------|-----------|----------|-------|----------|-----------|---------------|
| Authored test cases | ✅ core | ✅ core | ✅ core | ✅ | ✅ | ❌ optional |
| Snapshot baseline (no tests to write) | ❌ | ❌ | ❌ | partial | partial | **✅ core** |
| Tool path regression | partial | ❌ | ❌ | partial | partial | **✅ core** |
| Git blame root cause | ❌ | ❌ | ❌ | ❌ | ❌ | **✅ core** |
| LLM-as-judge metrics | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ v0.2+ optional |
| RAG-specific metrics | partial | ✅ | **✅** | ✅ | ✅ | **✅ RAG mode** |
| RAG regression vs baseline | ❌ | ❌ | ❌ | ❌ | ❌ | **✅ `--mode rag`** |
| Trace dashboard | ❌ | ❌ | ❌ | **✅** | **✅** | ❌ |
| Baseline in git repo | ❌ | ❌ | ❌ | ❌ | ❌ | **✅** |
| Local, no account | ✅ | ✅ | ✅ | self-host | ❌ | **✅** |
| CI regression gate | ✅ | ✅ | partial | partial | partial | **✅ core** |
| Prompt A/B matrices | **✅** | partial | ❌ | ✅ | ✅ | ❌ |

---

## The Strong Answer (one paragraph per competitor)

**vs Promptfoo:** Promptfoo makes you write and maintain tests. AgentEval snapshots behavior once and diffs every run — including tool paths Promptfoo assertions often miss. Choose Promptfoo for A/B; choose AgentEval for "did my edit break the agent?"

**vs DeepEval:** DeepEval tells you the score went down. AgentEval tells you **what changed** (`retrieve → search_web`) and **who caused it** (`Prompt modified 3 lines above`). Choose DeepEval to measure quality; AgentEval to catch regressions.

**vs Ragas:** Ragas optimizes RAG quality metrics on a single run. AgentEval RAG Mode snapshots retrieval behavior (chunks, sources, citations, grounding) and fails CI when it regresses — even if the answer text still looks acceptable. Choose Ragas for tuning; AgentEval for regression gates.

**vs Langfuse:** Langfuse is where you **watch** agents run. AgentEval is how you **block** bad behavior from merging. Choose Langfuse for observability; AgentEval for git-native regression testing.

**vs LangSmith:** LangSmith is LangChain's hosted ops platform. AgentEval is portable, local, framework-agnostic behavioral regression with baseline in your repo. Choose LangSmith if you're bought into LangChain enterprise; AgentEval if you want pytest-for-agents without a vendor.

---

## Is AgentEval viable?

**Yes — if positioned correctly.**

AgentEval is **not** a replacement for eval frameworks or observability platforms. It occupies an empty slot:

> **Behavioral regression testing with git semantics**

The viability test:

| Question | Strong answer? |
|----------|----------------|
| Does a clear gap exist? | ✅ No tool defaults to snapshot + path diff + blame |
| Is the artifact obvious? | ✅ `baseline.json` in repo |
| Is the wow moment screenshot-able? | ✅ Expected / Actual / Root cause |
| Can it coexist with incumbents? | ✅ Complements, doesn't replace |
| Is MVP scoped? | ✅ `baseline create` · `check` · `explain` |

**Failure mode:** positioning as "another eval tool." **Win condition:** "git blame for agents" — a category the five competitors above don't own.

---

## When NOT to use AgentEval

Be honest with users:

- You need a trace dashboard for production → Langfuse / LangSmith
- You need 50 RAG metrics → Ragas / DeepEval
- You need prompt A/B grids → Promptfoo
- You need LLM-as-judge quality scoring as primary output → DeepEval
- Your agent has no tools and output is the only behavior → simpler tools may suffice (but blame + snapshot still help)

---

## Recommended stack (2026)

```
Development:     AgentEval check on every PR
Quality depth:   DeepEval or Ragas on curated dataset (weekly)
Prompt iteration: Promptfoo for A/B when rewriting prompts
Production:      Langfuse or LangSmith for traces
```

AgentEval is the **regression gate**. Everything else is **measurement** or **observability**.
