# RAG mode

Structural regression profile for retrieval pipelines (not a Ragas replacement).

```bash
python examples/rag_pipeline/run.py
agent-eval baseline create --agent docs-bot --mode rag
agent-eval check --agent docs-bot
```

Track chunking and embedder config:

```python
tr.set_rag_config(chunk_size=512, embedder="mock-embed-v1", top_k=5)
```

Optional Tier-2 quality metrics:

```bash
pip install agent-eval[rag]
agent-eval baseline create --agent docs-bot --mode rag --with-quality-metrics
```
