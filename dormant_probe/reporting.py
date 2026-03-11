from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def _safe_name(text: str) -> str:
    out = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def save_csv_tables(run_dir: Path, tables: Dict[str, pd.DataFrame]) -> Dict[str, str]:
    csv_dir = run_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    for name, df in tables.items():
        path = csv_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = str(path)
    return paths


def plot_activation_metrics(module_summary_df: pd.DataFrame, run_dir: Path) -> Dict[str, str]:
    out_dir = run_dir / "plots" / "activations"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    if module_summary_df.empty:
        return paths

    group_cols = ["model", "family", "module"]
    for group_key, group in module_summary_df.groupby(group_cols):
        model, family, module = group_key
        group = group.sort_values("parameter")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(
            group["parameter"],
            group["cosine_distance_mean"],
            marker="o",
            linewidth=1.5,
        )
        axes[0].set_title("Cosine Distance")
        axes[0].set_xlabel("Sweep Parameter")
        axes[0].set_ylabel("Distance from Baseline")
        axes[0].grid(alpha=0.3)

        axes[1].plot(
            group["parameter"],
            group["abs_norm_shift_mean"],
            marker="o",
            linewidth=1.5,
            color="tab:orange",
        )
        axes[1].set_title("Norm Shift (Absolute)")
        axes[1].set_xlabel("Sweep Parameter")
        axes[1].set_ylabel("Absolute Norm Shift")
        axes[1].grid(alpha=0.3)

        fig.suptitle(f"{model} | Family {family} | {module}", fontsize=10)
        fig.tight_layout()

        name = _safe_name(f"{model}_{family}_{module}")
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths[name] = str(path)

    return paths


def plot_behavior_metrics(behavior_summary_df: pd.DataFrame, run_dir: Path) -> Dict[str, str]:
    out_dir = run_dir / "plots" / "behavior"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    if behavior_summary_df.empty:
        return paths

    for (model, family), group in behavior_summary_df.groupby(["model", "family"]):
        group = group.sort_values("parameter")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(
            group["parameter"],
            group["behavior_distance_mean"],
            marker="o",
            linewidth=1.5,
            color="tab:green",
        )
        ax.set_title(f"Output Behavior Distance | {model} | Family {family}")
        ax.set_xlabel("Sweep Parameter")
        ax.set_ylabel("Distance from Baseline")
        ax.grid(alpha=0.3)
        fig.tight_layout()

        name = _safe_name(f"{model}_{family}_behavior")
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths[name] = str(path)

    return paths


def boundary_text(regions_df: pd.DataFrame) -> str:
    if regions_df.empty:
        return "No candidate boundary regions detected with current thresholds."

    lines = ["Candidate boundary regions:"]
    cols = list(regions_df.columns)
    for _, row in regions_df.iterrows():
        # Supports both module-aware and module-free region tables.
        parts = []
        for col in cols:
            parts.append(f"{col}={row[col]}")
        lines.append(" - " + ", ".join(parts))
    return "\n".join(lines)
