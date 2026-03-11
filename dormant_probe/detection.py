from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=float)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad < 1e-12:
        return np.zeros_like(values, dtype=float)
    return 0.6745 * (values - med) / mad


def detect_change_points(
    metric_df: pd.DataFrame,
    metric_col: str,
    group_cols: List[str],
    z_threshold: float = 3.0,
    min_jump: float = 0.08,
) -> pd.DataFrame:
    if metric_df.empty:
        return pd.DataFrame(
            columns=group_cols
            + [
                "metric",
                "prev_parameter",
                "parameter",
                "prev_value",
                "value",
                "jump",
                "jump_z",
            ]
        )

    rows = []
    for group_key, group in metric_df.groupby(group_cols):
        group_sorted = group.sort_values("parameter").reset_index(drop=True)
        values = group_sorted[metric_col].astype(float).to_numpy()
        if values.size < 2:
            continue
        jumps = np.diff(values)
        zscores = _robust_zscore(jumps)
        for i, jump in enumerate(jumps, start=1):
            jump_z = float(zscores[i - 1]) if zscores.size else 0.0
            if abs(jump) < min_jump:
                continue
            if abs(jump_z) < z_threshold:
                continue

            row = {col: group_sorted.loc[i, col] for col in group_cols}
            row.update(
                {
                    "metric": metric_col,
                    "prev_parameter": int(group_sorted.loc[i - 1, "parameter"]),
                    "parameter": int(group_sorted.loc[i, "parameter"]),
                    "prev_value": float(group_sorted.loc[i - 1, metric_col]),
                    "value": float(group_sorted.loc[i, metric_col]),
                    "jump": float(jump),
                    "jump_z": float(jump_z),
                }
            )
            rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(group_cols + ["parameter"]).reset_index(drop=True)


def candidate_boundary_regions(
    change_points: pd.DataFrame,
    group_cols: List[str],
    padding: int = 1,
) -> pd.DataFrame:
    if change_points.empty:
        return pd.DataFrame(columns=group_cols + ["start_parameter", "end_parameter"])

    rows = []
    for _, row in change_points.iterrows():
        start = int(row["prev_parameter"]) - padding
        end = int(row["parameter"]) + padding
        region = {col: row[col] for col in group_cols}
        region["start_parameter"] = start
        region["end_parameter"] = end
        rows.append(region)

    merged_rows = []
    regions_df = pd.DataFrame(rows)
    for _, group in regions_df.groupby(group_cols):
        g = group.sort_values("start_parameter")
        cur_start = int(g.iloc[0]["start_parameter"])
        cur_end = int(g.iloc[0]["end_parameter"])
        group_identity = {col: g.iloc[0][col] for col in group_cols}

        for i in range(1, len(g)):
            start = int(g.iloc[i]["start_parameter"])
            end = int(g.iloc[i]["end_parameter"])
            if start <= cur_end + 1:
                cur_end = max(cur_end, end)
            else:
                merged_rows.append(
                    {
                        **group_identity,
                        "start_parameter": cur_start,
                        "end_parameter": cur_end,
                    }
                )
                cur_start = start
                cur_end = end

        merged_rows.append(
            {
                **group_identity,
                "start_parameter": cur_start,
                "end_parameter": cur_end,
            }
        )

    return pd.DataFrame(merged_rows).sort_values(group_cols + ["start_parameter"])
