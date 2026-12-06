"""In-process service metrics and structured prediction logging.

Three metric types:
- counters: total predictions and total errors;
- a gauge: share of the last 100 cancel-risk predictions that were flagged;
- a latency distribution: every request's latency in milliseconds, summarised as percentiles.

Each prediction is written as one JSON line to logs/predictions.jsonl with the timestamp,
model version, endpoint, prediction, a confidence value and the latency. The raw request
body, personal data and keys are never logged.
"""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")
GAUGE_WINDOW = 100


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self.recent_flags = deque(maxlen=GAUGE_WINDOW)
            self.latencies_ms = []

    # ---------------------------------------------------------------- recording
    def record_prediction(self, endpoint, model_version, prediction, confidence, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flagged is not None:
                self.recent_flags.append(int(flagged))
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 3),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.log_path, "a") as handle:
            handle.write(json.dumps(entry) + "\n")

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    # ---------------------------------------------------------------- reading
    def flagged_share(self):
        with self._lock:
            return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self, qs=(50, 95, 99)):
        with self._lock:
            values = np.array(self.latencies_ms)
        if values.size == 0:
            return {f"p{q}": None for q in qs}
        return {f"p{q}": float(np.percentile(values, q)) for q in qs}

    def snapshot(self):
        return {
            "counters": {"total_predictions": self.total_predictions, "total_errors": self.total_errors},
            "gauges": {"cancel_flagged_share_last_100": self.flagged_share(),
                       "cancel_predictions_in_window": len(self.recent_flags)},
            "latency_ms": {**self.latency_percentiles(), "count": len(self.latencies_ms)},
        }


monitor = Monitor()
