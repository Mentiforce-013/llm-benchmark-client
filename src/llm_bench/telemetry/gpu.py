"""
⚠️  DEPRECATED: This module directly accesses GPU hardware via pynvml.

As of Phase 1B refactoring, clients should obtain GPU telemetry by scraping
the server's /metrics endpoint (HTTP) instead of directly accessing hardware.

This module will be removed in a future version.

Rationale:
- Decouples client from server hardware
- Enables cloud deployments where client can't access GPU
- Aligns with industry patterns (vLLM, TGI, OpenAI API expose metrics via HTTP)
- Follows client-server architectural boundaries

Use MetricsPoller from llm_bench.telemetry.server instead:
    metrics_poller = MetricsPoller(metrics_url, interval)
    metrics_poller.start()
    # ...
    server_df = metrics_poller.stop_to_df()
    # GPU metrics are in server_df columns: 'gpu_utilization_percent', 'gpu_memory_allocated_mb'
"""


