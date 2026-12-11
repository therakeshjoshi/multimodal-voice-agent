import time
import statistics
from collections import defaultdict


class LatencyTracker:
    """
    Tracks latency across different pipeline stages.
    Stores raw measurements so we can compute p50/p95/p99 later.
    """

    def __init__(self):
        self._records = defaultdict(list)
        self._active = {}      # ongoing measurements keyed by (stage, tag)

    def start(self, stage: str, tag: str = "default"):
        self._active[(stage, tag)] = time.perf_counter()

    def stop(self, stage: str, tag: str = "default") -> float:
        key = (stage, tag)
        if key not in self._active:
            return -1.0
        elapsed_ms = (time.perf_counter() - self._active.pop(key)) * 1000
        self._records[stage].append(elapsed_ms)
        return elapsed_ms

    def record(self, stage: str, value_ms: float):
        """Directly record a measurement without start/stop."""
        self._records[stage].append(value_ms)

    def summary(self, stage: str = None) -> dict:
        stages = [stage] if stage else list(self._records.keys())
        result = {}
        for s in stages:
            vals = self._records.get(s, [])
            if not vals:
                result[s] = {"count": 0}
                continue
            sorted_vals = sorted(vals)
            n = len(sorted_vals)
            result[s] = {
                "count": n,
                "mean_ms": round(statistics.mean(vals), 2),
                "median_ms": round(statistics.median(vals), 2),
                "p95_ms": round(sorted_vals[int(n * 0.95)] if n > 1 else sorted_vals[0], 2),
                "p99_ms": round(sorted_vals[int(n * 0.99)] if n > 1 else sorted_vals[0], 2),
                "min_ms": round(sorted_vals[0], 2),
                "max_ms": round(sorted_vals[-1], 2),
            }
        return result

    def reset(self):
        self._records.clear()
        self._active.clear()

    def dump_all(self) -> str:
        lines = ["\n========= LATENCY PROFILE ========="]
        for stage, stats in self.summary().items():
            if stats["count"] == 0:
                continue
            lines.append(f"\n[{stage}]")
            lines.append(f"  samples : {stats['count']}")
            lines.append(f"  mean    : {stats['mean_ms']:.1f} ms")
            lines.append(f"  median  : {stats['median_ms']:.1f} ms")
            lines.append(f"  p95     : {stats['p95_ms']:.1f} ms")
            lines.append(f"  min/max : {stats['min_ms']:.1f} / {stats['max_ms']:.1f} ms")
        lines.append("\n===================================")
        return "\n".join(lines)


# single global instance everything imports
tracker = LatencyTracker()
