"""Timing and memory for one call.

Wall time uses perf_counter and is reported in milliseconds. peak bytes come
from tracemalloc and count Python allocations for that call, not process RSS.
"""

import math
import time
import tracemalloc

def time_call(call):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        value = call()
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _current, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return value, elapsed_ms, peak_bytes

def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight

def median(values):
    return quantile(values, 0.5)

def iqr(values):
    if len(values) < 2:
        return 0.0
    if all(value == values[0] for value in values):
        return 0.0
    return quantile(values, 0.75) - quantile(values, 0.25)

def value_range(values):
    return max(values) - min(values)

def format_float(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{value:.10g}"

def parse_float(text):
    if text is None or text == "":
        return None
    if text == "inf":
        return float("inf")
    return float(text)
