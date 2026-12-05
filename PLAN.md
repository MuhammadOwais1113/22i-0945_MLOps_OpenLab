# Plan (initial)

Goal: unattended NVDA next-session direction service (probability + auditable evidence).

1. Data: extract NVDA from the supplied multi-ticker CSV; version two snapshots with DVC.
2. ML: scale-free price/volume features; compare simple CPU models by walk-forward Brier score
   against a rolling base rate; prefer the simplest model that is competitive.
3. Agent: poll -> fetch -> verify -> validate -> drift check -> predict/abstain -> submit
   (persist before send) -> settle matured labels -> retrain in the background on new alerts.
4. Lifecycle: MLflow runs, file registry with hashes, quality gate, automatic promote/reject, fallback.
5. Ops: FastAPI, Docker Compose, Prometheus, Grafana, Alertmanager->Slack, GitHub Actions->GHCR.
6. Verify: pytest, local mock of the instructor API, evidence export.

Risks: little predictive signal in daily direction; malformed replay data; deadline misses while
training; duplicate submissions after restart; secrets leaking into Git or logs.

## Evolution
