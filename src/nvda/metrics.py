from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self):
        self.registry = r = CollectorRegistry()
        self.predictions = Counter("nvda_predictions_total", "Accepted records", ["status"], registry=r)
        self.validation_failures = Counter("nvda_data_validation_failures_total",
                                           "Snapshots that failed validation", registry=r)
        self.drift = Gauge("nvda_drift_detected", "1 while a drift or bias alert is active", registry=r)
        self.retrains = Counter("nvda_model_retrains_total", "Retraining results", ["outcome"], registry=r)
        self.latency = Histogram("nvda_prediction_latency_seconds", "Event processing duration",
                                 buckets=(.05, .1, .25, .5, 1, 2, 5, 10, 30, 60, 90), registry=r)
        self.submission_failures = Counter("nvda_submission_failures_total",
                                           "Failed submission attempts", registry=r)
        self.data_quality_ok = Gauge("nvda_data_quality_ok", "1 if the last snapshot was clean", registry=r)
        self.invalid_rows = Gauge("nvda_invalid_rows", "Invalid rows in the last snapshot", registry=r)
        self.drift_score = Gauge("nvda_drift_score", "Signal / threshold", ["signal"], registry=r)
        self.model_info = Gauge("nvda_model_info", "Serving model", ["version"], registry=r)
        self.ready = Gauge("nvda_model_ready", "1 if a model is loaded", registry=r)
        self.matured = Gauge("nvda_matured_brier", "Rolling Brier on matured outcomes", ["source"], registry=r)
        self.pending_evidence = Gauge("nvda_pending_evidence", "Undelivered evidence records", registry=r)
        self.last_poll = Gauge("nvda_last_poll_timestamp_seconds", "Last successful poll", registry=r)
        for s in ("PREDICTED", "ABSTAINED"):
            self.predictions.labels(s)
        for o in ("promoted", "rejected", "failed"):
            self.retrains.labels(o)
        self.data_quality_ok.set(1)

    def set_model(self, version):
        self.model_info.clear()
        self.ready.set(1 if version else 0)
        if version:
            self.model_info.labels(version).set(1)
