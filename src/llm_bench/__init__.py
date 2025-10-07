"""
llm_bench: Benchmarking framework for LLM inference scheduling and workloads.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("llm-bench")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
