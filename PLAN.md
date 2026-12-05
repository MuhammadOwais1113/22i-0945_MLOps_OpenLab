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

- Data: two DVC snapshots (data-v1, data-v2); fixed the packaged remote path.
- ML: compared logistic, random forest and boosting; chose strongly regularised logistic regression.
- Gate: changed to compare with the incumbent only on rows it never saw (a test exposed the bias).
- Agent: training moved after submission and into the background to protect deadlines.
- State: isolated per session after reviewing how mock data would persist.
- Verification: end-to-end run against the local mock; Docker and Slack checks run on the student PC.
