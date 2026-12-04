"""RUL target construction for training trajectories."""

from __future__ import annotations

import pandas as pd


def add_training_rul(frame: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Return a copy with `rul` = last observed cycle of the engine - current cycle.

    `cap` clips the target from above. It defaults to None (no cap). Set it only
    with a documented reason, because capping changes what the model learns.
    """
    last_cycle = frame.groupby("engine_id")["cycle"].transform("max")
    out = frame.copy()
    rul = (last_cycle - frame["cycle"]).astype(float)
    out["rul"] = rul.clip(upper=cap) if cap is not None else rul
    return out
