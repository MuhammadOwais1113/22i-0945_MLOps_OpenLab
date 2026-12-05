# Decisions, alternatives, risks and debugging

## Model
Compared by walk-forward Brier skill (n=600, data v2) against the rolling base rate:

| Candidate | Skill |
|---|---:|
| Logistic C=0.001 / 0.003 | +1.3% |
| Logistic C=0.01 | +0.9% |
| Logistic C=0.1 / 1 | -0.1% / -0.5% |
| Random forest, depth 3 | +0.1% |
| Histogram gradient boosting, depth 2 | +0.3% |

Chosen: logistic C=0.003: strongest in this comparison, calibrated, trains in well under a second.
Caveat: C was selected on the same walk-forward period that is reported, so the figure is optimistic.
Probabilities are clipped to [0.05, 0.95]. One model, not an ensemble.

## Features
Returns (1, 5, 20), volatility (10, 20), range, close position, volume ratio, SMA gap. All are ratios,
so they survive price-level changes. Row t uses data through t only (tested).

## Quality gate (frozen in `model.py`)
- at least 250 fit rows; 60-row holdout unseen by the gate candidate
- candidate Brier <= holdout base-rate Brier + 0.003
- candidate Brier <= incumbent Brier + 0.001, on holdout rows the incumbent never saw (>= 20 needed)
- all probabilities finite and inside [0.05, 0.95]

Tolerances allow for noise on a 60-row sample. A passing recipe is refitted on all matured labels
(latest 750) so the served model includes the newest regime.

## Drift and bias (frozen in `drift.py`)
Last 20 sessions against the model's last 250 training returns:
volatility ratio above 2 or below 0.5; mean-return z above 3; median volume ratio above 2 or below 0.5.
Bias on matured forecasts (last 30, at least 20): Brier worse than base rate by 0.03, or
|mean probability - UP share| above 0.25.

Calibration: over 859 historical sessions of the development data these data thresholds produced 13 new
alerts, mostly volatility and volume. An alert is "new" when a signal turns on; it must clear before it
can trigger again. This avoids retraining on every event of one episode. Trade-off: a long episode is
retrained once.

## Failure handling
- Malformed row inside the 21-session feature window or at as_of: abstain INVALID_DATA, never fill.
- Older malformed rows are excluded from history.
- Envelope persisted before the first POST; restart resends the identical payload.
- 429/503/network: retry within the deadline, honouring Retry-After. 401/403/409/422: stop and log.
- Training runs after submission in a background thread, so it cannot cause a missed deadline.
- Too little data: retrain recorded as BLOCKED and stays pending.
- Corrupt active model: hash check fails and the previous promoted version serves.
- State is namespaced per session so mock or earlier data never enters another session.

## Alternatives not taken
Airflow (not required; one process is enough), a model server separate from the API, remote DVC storage
(a packaged cache needs no credentials).

## Debugging log
1. `dvc remote add ../dvc_storage` resolved the path outside the repository; the packaged cache was
   empty. Fixed the relative path and pushed both versions again.
2. `test_fallback_when_active_artifact_is_corrupt` failed: an identical retrain was rejected because the
   incumbent was scored on rows it had trained on. The comparison now uses unseen rows only, with a new
   test for the worse-than-incumbent rejection.
3. Review of the demo flow showed mock bars would persist into the next session's history. State is now
   isolated per `SESSION_ID`.
4. First Docker run: `mlflow` stayed unhealthy because it inherited the image healthcheck on port 8000
   (connection refused, while `:5000/health` answered 200). `mock` shares the image and listens on 9000.
   Gave both a healthcheck on their own port in `compose.yaml`.
5. First Docker run: `mlflow` crashed once with `AttributeError: dimension_attributes` while migrating a
   fresh SQLite database, then restarted. The log timestamps showed `app` (bootstrap training) migrating
   the same file at the same time, because `mlflow` started as soon as `/health` answered. A single
   process on a fresh database migrated cleanly. Compose now marks `app` healthy on `/ready`. Checked on
   new volumes under a separate project name: 0 restarts, 0 migration errors.
6. CI run 2 failed with no jobs: the edit adding publish error reporting wrote a real line break inside
   a quoted string, so `ci.yml` was not valid YAML, and it was pushed without being parsed. Replaced the
   command with `paste -sd ' ' -`; checked with a YAML parse, `bash -n` and a stubbed failing push.
7. Commit `a0ef4f6` added `healthcheck: {disable: true}` to `mlflow` and `mock`, which already had a
   `healthcheck` key, so `docker compose config` failed with "mapping key already defined". Removed the
   two added lines, keeping the real healthchecks; `docker compose config -q` then passed.

## Risks
Small edge; laptop availability; instructor shifts unlike any calibrated period; retraining on a short
new regime can be noisy, which is why the gate can reject it.

## Deployment: single Azure VM running Docker Compose

- Choice: one B2als_v2 VM in Central India, same compose file as local. Alternatives: keeping the laptop on
  (sleep and network loss), or a managed container service (would need changes for volumes and sidecars).
- Region: Sweden Central failed validation with the subscription's region policy (RequestDisallowedByAzure).
- Exposure: only SSH and port 8000 are open; monitoring UIs stay on localhost and are reached by SSH tunnel.
- Risks: no HTTPS or authentication on the read-only API; single replica; student credit.
- Debugging: `docker compose up --build` on the VM failed twice, the second time with host networking,
  because PyPI downloads timed out. Fix: run the image CI published for commit b967a0b with `--no-build`.
  Root cause of the timeouts was not established.

## Optional web console as a separate process

- A browser form was added so connection values can be entered without shell access. It is a separate
  service so the graded API and replay path are unchanged.
- Risks: a public form could be abused, so it needs an access code of 12+ characters, accepts only HTTPS
  market URLs and never stores the token. There is no rate limit; stop it when not in use.
