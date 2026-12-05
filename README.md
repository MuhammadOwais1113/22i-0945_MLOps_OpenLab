# NVDA Market Intelligence (22i-0945)

## Instructor review

**NVDA MLOps open lab · Roll number 22i-0945**

**Live (Azure):** [API page](http://20.204.18.79:8000/docs) · [Health](http://20.204.18.79:8000/health) · [Readiness](http://20.204.18.79:8000/ready) · [Agent status](http://20.204.18.79:8000/agent/status) · [Metrics](http://20.204.18.79:8000/metrics)

[GitHub build and tests](https://github.com/MuhammadOwais1113/22i-0945_MLOps_OpenLab/actions/workflows/ci.yml) · [Azure deployment record](evidence/deployment/azure_vm.md) · [Mock replay traces](evidence/mock_e2e) · [Gate: promote and reject](evidence/gate_promote_and_reject.json)

[Training lineage and MLflow runs](evidence/offline_lineage) · [Deployed model manifest](evidence/model_manifest.json) · [DVC cache](dvc_storage) · [Model results](#8-model-and-results)

[Start, test and train](#2-commands) · [Decisions](DECISIONS.md) · [Plan](PLAN.md) · [AI log](prompts.jsonl) · [Submission manifest](submission.json) · [Individual exercise](challenge.md)

The live service is a temporary demo in offline mode over plain HTTP (section 14).

An unattended service that estimates, at each session close, the probability that NVIDIA (NVDA) closes
higher on the next trading session. It submits one auditable prediction (or a justified abstention) per
event, monitors data quality and drift, retrains itself and promotes only candidates that pass a gate.

**This is a simulated research service. It is not investment advice and executes no trades.**

## 1. Quick start

Requirements: Docker Desktop (running) and Git.

```bash
cp .env.example .env            # Windows PowerShell: copy .env.example .env
docker compose up --build -d
docker compose ps
curl http://localhost:8000/ready
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000 | `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status` |
| MLflow | http://localhost:5000 | experiment `nvda-direction` |
| Prometheus | http://localhost:9090 | targets and alert rules |
| Alertmanager | http://localhost:9093 | routes to Slack |
| Grafana | http://localhost:3000 | dashboard "NVDA Market Intelligence" (login `admin`/`admin`, change on first use) |

## 2. Commands

| Task | make | Without make (Windows) |
|---|---|---|
| Start | `make up` | `docker compose up --build -d` |
| Test | `make test` | `docker compose run --rm --no-deps app pytest -q -p no:cacheprovider` |
| Train (candidate + gate) | `make train` | `docker compose exec app python -m nvda.cli train` |
| Logs | `make logs` | `docker compose logs -f app` |
| Export evidence | `make export` | `docker compose exec app python -m nvda.cli export-evidence /evidence/export` then `docker compose cp app:/evidence/. evidence/runtime` |
| Stop (keeps data) | `make down` | `docker compose down` |

## 3. Configuration (`.env`)

| Variable | Meaning |
|---|---|
| `ROLL_NO` | roll number, kept as a string |
| `DATA_MODE` | `offline` (never calls the API) or `replay` |
| `DATASET_PATH` | development CSV; if absent it is rebuilt from the packaged DVC cache |
| `MARKET_API_URL` | base URL without `/v1` |
| `MARKET_API_TOKEN`, `SESSION_ID` | required in replay mode; startup fails clearly without them |
| `POLL_SECONDS` | fallback interval; the server's `poll_seconds` wins |
| `BARS_LIMIT` | 1 to 1500, default 750 |
| `EVIDENCE_PATH` | persistent evidence directory |
| `SLACK_WEBHOOK_URL` | secret, only passed to Alertmanager |

Drift and gate thresholds are constants in code, so runtime settings cannot override them.

## 4. Local replay demo (mock instructor API)

All mock replay bars are fabricated test fixtures. Set in `.env`:

```
DATA_MODE=replay
MARKET_API_URL=http://mock:9000
MARKET_API_TOKEN=mock-token
SESSION_ID=demo-01
```

then `docker compose --profile mock up --build -d`. The scenario is 30 events of 15 s: normal bars, a
volatility and volume shift from event 8, one malformed bar at event 20 (repaired next release), then
FINISHED. Watch Grafana and Slack. Reset the demo with `docker compose --profile mock down -v`
(this **deletes** the volumes, so never do it after a real replay).

## 5. Live replay day

Put the instructor's URL, token and session ID in `.env`, keep `DATA_MODE=replay`, run
`docker compose up --build -d` (no `mock` profile). Nothing else is manual. State is isolated per
`SESSION_ID`, so demo data cannot leak into the real session. Keep the laptop awake until the evidence
cutoff.

## 6. Architecture

```
instructor API <-- poll -- Agent --> validate --> drift check --> predict/abstain --> persist --> submit
                             |                        |                                          |
                             |                  new alert: retrain (background) --> gate --> promote/reject
                             +--> JSONL evidence + durable outbox --> POST /v1/agent-events
FastAPI /metrics --> Prometheus --> Alertmanager --> Slack
                          +--> Grafana
```

| Path | Role |
|---|---|
| `src/nvda/data.py` | validation, canonical hash, DVC cache restore |
| `src/nvda/features.py` | past-only features and labels |
| `src/nvda/model.py` | training, quality gate, registry, fallback, MLflow |
| `src/nvda/drift.py` | data drift and prediction bias |
| `src/nvda/agent.py` | decision policy and listener |
| `src/nvda/evidence.py` | traces and evidence delivery |
| `src/nvda/api.py`, `metrics.py` | REST API and Prometheus metrics |
| `tools/mock_server.py` | local mock of the instructor contract |

**Agent states** (`/agent/status`): `STARTING`, `IDLE`, `WAITING`, `PROCESSING`, `CLOSED`, `FINISHED`,
`OFFLINE_IDLE`. **Actions** use the contract enum (`FETCH`, `VALIDATE`, `DRIFT_CHECK`, ...).

**Persistence:** the `state` volume holds models, registry, history, per-event decisions, the evidence
outbox and MLflow; the `evidence` volume holds JSONL logs and raw snapshots.

## 7. Data and DVC

Source: the instructor-supplied multi-ticker CSV, filtered to NVDA with columns
`date,open,high,low,close,volume` (no other adjustment applied).

| Tag | Content | Rows |
|---|---|---:|
| `data-v1` | 2013-02-08 to 2017-06-30 | 1107 |
| `data-v2` | 2013-02-08 to 2018-02-07 | 1259 |

The DVC remote is packaged in `dvc_storage/`, so no cloud account is needed:

```bash
pip install dvc==3.67.1
dvc pull
git checkout data-v1 -- data/nvda.csv.dvc && dvc checkout   # older snapshot
git checkout main -- data/nvda.csv.dvc && dvc checkout
```

## 8. Model and results

Standardised logistic regression (C=0.003) on nine scale-free features, fitted on the latest 750
labelled sessions. Walk-forward evaluation, 12 blocks of 50 sessions, each fitted only on earlier data:

| Data v2, n=600 | Brier | Accuracy | Balanced accuracy | Log loss |
|---|---:|---:|---:|---:|
| Model | 0.2462 | 0.553 | 0.497 | 0.686 |
| Rolling 60-day base rate | 0.2494 | 0.547 | 0.492 | 0.692 |

Brier skill is about **1.3%**. This is a very small edge, and balanced accuracy near 0.5 shows the model
does not reliably separate up days from down days. Treat probabilities as close to a base rate.

## 9. Monitoring

Metrics include the six required ones plus `nvda_data_quality_ok`, `nvda_invalid_rows`,
`nvda_drift_score`, `nvda_model_info`, `nvda_model_ready`, `nvda_matured_brier`,
`nvda_pending_evidence`, `nvda_last_poll_timestamp_seconds`.
Alerts: data-quality failure, drift detected, submission failures, service down.

**Slack setup:** api.slack.com/apps, Create New App (from scratch), Incoming Webhooks, enable, Add New
Webhook, choose a channel, copy the URL into `.env` as `SLACK_WEBHOOK_URL`, then
`docker compose up -d alertmanager`. Save a redacted screenshot of the delivered alert in `evidence/`.

## 10. CI/CD

`.github/workflows/ci.yml`: `dvc pull`, pytest, image build, tests inside the image, offline smoke test,
compose validation, then publish to `ghcr.io/muhammadowais1113/22i-0945_mlops_openlab` with tags
`1.0.<run>`, `sha-<commit>` and `latest`. It uses the built-in `GITHUB_TOKEN`; no secrets are stored.

## 11. Optional Kubernetes

```bash
docker compose build && minikube start && minikube image load nvda-service:local
kubectl apply -f k8s/nvda.yaml && kubectl scale deployment/nvda --replicas=3 && kubectl get pods
```

## 12. Evidence

| File | What it shows |
|---|---|
| `evidence/model_manifest.json` | model, hashes, cutoff, DVC revision, MLflow run, metrics |
| `evidence/offline_lineage/` | initial (data-v1) and subsequent (data-v2) training runs and models |
| `evidence/gate_promote_and_reject.json` | one promotion and one rejection on development data |
| `evidence/mock_e2e/` | traces and receipts from an end-to-end run against the local mock |
| `evidence/test_run.txt` | pytest output |

## 13. Limitations

- Daily direction is close to unpredictable from price and volume alone; no return is guaranteed.
- The incumbent comparison needs at least 20 sessions it has not seen; before that only the baseline,
  sample-size and sanity checks apply.
- The serving model is the gated recipe refitted on all matured labels, not the exact gate object.
- A single replica and a laptop host: sleep or network loss causes missed events.
- If the data is unavailable or the latest 21 sessions contain a bad row, the service abstains.
- The API has no authentication and no HTTPS. All its routes are read-only; the demo deployment exposes
  port 8000 publicly for a limited period only (section 14).

## 14. Cloud deployment (Azure VM)

Deployed on 2026-12-05 for a two-week demo. Record: `evidence/deployment/azure_vm.md`.

| Item | Value |
|---|---|
| VM | Standard B2als_v2 (2 vCPU, 4 GB), Ubuntu 24.04, Central India |
| Public API | `http://20.204.18.79:8000/health`, `/ready`, `/docs` |
| Image | `ghcr.io/muhammadowais1113/22i-0945_mlops_openlab:sha-b967a0b4af4d` (built by CI) |
| Mode | offline, no Slack webhook |
| Open ports | 22 (SSH key only) and 8000; Grafana, MLflow, Prometheus listen on localhost only |

Start or update on the server (building there timed out downloading from PyPI, so use the CI image):

```bash
git clone https://github.com/MuhammadOwais1113/22i-0945_MLOps_OpenLab.git app && cd app
cp .env.example .env
I=ghcr.io/muhammadowais1113/22i-0945_mlops_openlab:sha-b967a0b4af4d
docker pull $I && docker tag $I nvda-service:local && docker compose up -d --no-build
```

Dashboard (Grafana, "NVDA Market Intelligence") through an SSH tunnel, then open `http://localhost:3000`:

```bash
ssh -i nvda-vm_key.pem -L 3000:localhost:3000 azureuser@20.204.18.79
```

For replay on the server, set the section 5 variables in `.env` and run `docker compose up -d --no-build`.

## 15. Optional web console

A form for starting a replay without editing `.env`: access code, market API base URL (HTTPS, no `/v1`),
session ID and token. It shows agent state, drift, the latest prediction and the receipt. The graded
path remains `.env` plus `docker compose up --build -d` (section 5).

Set `CONSOLE_CODE` (12 or more characters) in `.env`, then:

```bash
docker compose -f compose.yaml -f compose.console.yaml up -d --no-build console   # http://localhost:8080
```

For public HTTPS also set `CONSOLE_DOMAIN` (a DNS name for the server), open ports 80 and 443, and run
`docker compose -f compose.yaml -f compose.console.yaml --profile https up -d --no-build console https`.

Limitations: the token is kept in memory only, so after a restart the form must be submitted again.
The console has its own state and evidence volumes; its metrics are not in Prometheus or Grafana and it
sends no Slack alerts. Run either the console or `DATA_MODE=replay`, never both for the same session.
