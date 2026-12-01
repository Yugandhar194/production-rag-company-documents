# Performance Metrics

**Status: pending measured execution.** Targets below are gates or reporting goals, not measured results.

| Metric | Measured result | Target / gate | Method |
|---|---:|---:|---|
| Recall@5 | TBD | >= 0.80 | Expected source document appears in top five |
| MRR | TBD | >= 0.70 | Reciprocal rank of first expected source |
| Answer correctness | TBD | Report measured | Human-labelled answer comparison |
| Citation accuracy | TBD | Report measured | Citation points to supporting source chunk |
| Faithfulness | TBD | Report measured | Every factual claim supported by cited context |
| Permission leak rate | TBD | 0.00 | Unauthorized document returned or disclosed |
| p50 / p95 end-to-end latency | TBD | Report measured | Complete question-to-answer time |

Retrieval latency excludes answer generation. Report hardware, model, warm/cold status and whether LLM generation was enabled.
