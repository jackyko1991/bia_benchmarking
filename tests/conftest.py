"""Shared test setup: force CPU before torch is imported anywhere (the local GPU may be busy)."""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["BENCH_BACKEND"] = "cpu"      # in the tpu env, keep torch_xla off for in-process tests
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
