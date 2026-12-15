import threading
import time
from collections import defaultdict, deque


_lock = threading.Lock()
_latencies_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=1000))
_successes: dict[str, int] = defaultdict(int)
_failures: dict[str, int] = defaultdict(int)


def measure_tool(name: str):
    """Decorator that records tool resolution latency and outcome."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                _record(name, (time.perf_counter() - started) * 1000, success=True)
                return result
            except Exception:
                _record(name, (time.perf_counter() - started) * 1000, success=False)
                raise
        return wrapper
    return decorator


def _record(name: str, latency_ms: float, success: bool) -> None:
    with _lock:
        _latencies_ms[name].append(latency_ms)
        if success:
            _successes[name] += 1
        else:
            _failures[name] += 1


def snapshot() -> dict:
    with _lock:
        names = sorted(set(_latencies_ms) | set(_successes) | set(_failures))
        tools = {}
        for name in names:
            values = sorted(_latencies_ms[name])
            if values:
                average = sum(values) / len(values)
                p95_index = max(0, int(0.95 * len(values)) - 1)
                p95 = values[p95_index]
                tools[name] = {
                    "count": len(values),
                    "avg_ms": round(average, 2),
                    "p95_ms": round(p95, 2),
                    "min_ms": round(values[0], 2),
                    "max_ms": round(values[-1], 2),
                    "success": _successes[name],
                    "failure": _failures[name],
                }
        return {"tools": tools}
