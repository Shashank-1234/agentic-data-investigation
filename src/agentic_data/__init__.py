"""agentic-data-investigation."""

import os as _os
import sys as _sys

if _sys.platform == "darwin":
    # faiss-cpu and torch wheels each bundle libomp on macOS; loading both aborts the process.
    # Single-threaded OpenMP + duplicate-lib tolerance; tests verify FAISS results against a
    # NumPy brute-force search (tests/test_dense_equivalence.py). See docs/decisions.md.
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _os.environ.setdefault("OMP_NUM_THREADS", "1")
