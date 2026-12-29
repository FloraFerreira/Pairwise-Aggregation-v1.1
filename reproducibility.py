"""Utilities for recording reproducible experiment configurations."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import scipy


def save_run_configuration(
    configuration: Mapping[str, Any],
    output_dir: str | Path,
    *,
    run_id: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save the exact configuration and software environment for one run."""
    if not run_id or any(ch in run_id for ch in "/\\\\"):
        raise ValueError("run_id must be a non-empty filename-safe string.")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": dict(configuration),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "extra_metadata": dict(extra_metadata or {}),
    }
    path = directory / f"{run_id}_config.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
