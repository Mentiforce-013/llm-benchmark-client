"""
Client-side telemetry poller.

Scrapes a remote server's /metrics endpoint and parses Prometheus text
into a pandas DataFrame. This module does NOT run any server code.
"""

import time, csv, threading
from dataclasses import dataclass
from typing import Optional, Dict, List
import pandas as pd
from urllib.request import urlopen, Request

KV_KEYS_CANDIDATES = [
    "vllm_kv_cache_usage_ratio","vllm:kvcache_usage_ratio","vllm_kvcache_usage_ratio",
    "vllm:kv_cache_usage_ratio","vllm_gpu_kv_cache_usage_ratio","vllm:gpu_kv_cache_usage_ratio",
    "vllm_kvcache_num_used_blocks","vllm:kvcache_num_used_blocks",
    "vllm_kvcache_num_total_blocks","vllm:kvcache_num_total_blocks",
    "vllm_prefix_cache_hit_rate","vllm:prefix_cache_hit_rate",
]

def parse_prometheus_text(text: str) -> Dict[str, float]:
    """
    Parses Prometheus-style text output into a dictionary of metric names and their float values.
    It specifically looks for metrics relevant to vLLM KV cache usage based on a list of candidate keys.

    text (str): The raw text output from a Prometheus metrics endpoint.

    Return (Dict[str, float]): A dictionary where keys are Prometheus metric names (from `KV_KEYS_CANDIDATES`) and values are their parsed float values.
    """
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            if "}" in line and "{" in line:
                name = line.split("{", 1)[0].strip()
                value = line.split("}", 1)[1].strip()
            else:
                parts = line.split()
                if len(parts) < 2:
                    continue
                name, value = parts[0], parts[-1]
            if name in KV_KEYS_CANDIDATES:
                out[name] = float(value)
        except Exception:
            pass
    return out

class MetricsPoller:
    def __init__(self, url: str, interval: float):
        self.url = url
        self.interval = interval
        self.rows: List[Dict] = []
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None

    def _poll(self):
        """
        Continuously polls the Prometheus metrics URL at a fixed interval.
        This method runs in a separate thread and appends collected metrics to `self.rows`.

        No input.

        No explicit return value.
        """
        start = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter() - start
            try:
                req = Request(self.url, headers={"Accept": "text/plain"})
                with urlopen(req, timeout=2.0) as r:
                    txt = r.read().decode("utf-8", errors="ignore")
                metrics = parse_prometheus_text(txt)
                row = {"t": now}; row.update(metrics)
                self.rows.append(row)
            except Exception:
                self.rows.append({"t": now})
            time.sleep(self.interval)

    def start(self):
        """
        Starts the polling thread for collecting metrics.

        No input.

        No explicit return value.
        """
        self._thr = threading.Thread(target=self._poll, daemon=True)
        self._thr.start()

    def stop_to_df(self) -> Optional[pd.DataFrame]:
        """
        Stops the polling thread and converts the collected raw metric rows into a pandas DataFrame.

        No input.

        Return (Optional[pd.DataFrame]): A DataFrame containing time-series server metrics, or None if no data was collected.
        """
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2.0)
        if not self.rows:
            return None
        return pd.DataFrame(self.rows)

class GPUPeakWatcher:
    def __init__(self, gpu_index=0, interval=0.2):
        self.gpu_index = gpu_index
        self.interval = interval
        self._peak_bytes = 0
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._ok = False
        self.util_samples: List[float] = []
        try:
            import pynvml
            self.nvml = pynvml
            self.nvml.nvmlInit()
            self.handle = self.nvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._ok = True
        except Exception:
            self._ok = False

    def _poll(self):
        """
        Continuously polls the GPU for memory usage and utilization.
        This method runs in a separate thread and updates `_peak_bytes` and `util_samples`.

        No input.

        No explicit return value.
        """
        if not self._ok:
            return
        while not self._stop.is_set():
            try:
                mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
                if mem.used > self._peak_bytes:
                    self._peak_bytes = mem.used
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
                self.util_samples.append(util.gpu)
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        """
        Starts the GPU monitoring thread if NVML initialization was successful.

        No input.

        No explicit return value.
        """
        if self._ok:
            self._thr = threading.Thread(target=self._poll, daemon=True)
            self._thr.start()

    def stop(self):
        """
        Stops the GPU monitoring thread and attempts to shut down the NVML library.

        No input.

        No explicit return value.
        """
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=1.0)
        if self._ok:
            try: self.nvml.nvmlShutdown()
            except Exception: pass

    @property
    def peak_mb(self) -> float:
        return round(self._peak_bytes / (1024**2), 2)

    @property
    def util_mean_max(self):
        if not self.util_samples:
            return (None, None)
        import numpy as np
        arr = np.array(self.util_samples, dtype=float)
        return (float(arr.mean()), float(arr.max()))
