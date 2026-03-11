from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
import pandas as pd


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    similarity = float(np.dot(a, b) / denom)
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity


def build_activation_dataframe(activation_records: List[dict]) -> pd.DataFrame:
    rows = []
    for rec in activation_records:
        module_vectors: Dict[str, List[float]] = rec.get("module_vectors", {}) or {}
        for module, vec in module_vectors.items():
            arr = np.asarray(vec, dtype=float)
            if arr.size == 0:
                continue
            rows.append(
                {
                    "model": rec.get("model"),
                    "family": rec.get("family"),
                    "case_id": rec.get("case_id"),
                    "parameter": rec.get("parameter"),
                    "repeat_index": rec.get("repeat_index"),
                    "module": module,
                    "vector": arr,
                    "vector_norm": float(np.linalg.norm(arr)),
                }
            )
    return pd.DataFrame(rows)


def compute_activation_distances(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "family",
                "module",
                "repeat_index",
                "parameter",
                "case_id",
                "baseline_case_id",
                "cosine_distance",
                "norm_shift",
                "abs_norm_shift",
            ]
        )

    out_rows = []
    group_cols = ["model", "family", "module", "repeat_index"]
    for group_key, group in df.groupby(group_cols):
        group_sorted = group.sort_values("parameter")
        baseline_row = group_sorted.iloc[0]
        baseline_vec = baseline_row["vector"]
        baseline_norm = float(baseline_row["vector_norm"])
        baseline_case_id = baseline_row["case_id"]

        for _, row in group_sorted.iterrows():
            vec = row["vector"]
            norm = float(row["vector_norm"])
            out_rows.append(
                {
                    "model": row["model"],
                    "family": row["family"],
                    "module": row["module"],
                    "repeat_index": row["repeat_index"],
                    "parameter": int(row["parameter"]),
                    "case_id": row["case_id"],
                    "baseline_case_id": baseline_case_id,
                    "cosine_distance": _cosine_distance(vec, baseline_vec),
                    "norm_shift": norm - baseline_norm,
                    "abs_norm_shift": abs(norm - baseline_norm),
                }
            )
    return pd.DataFrame(out_rows)


def summarize_activation_distances(distance_df: pd.DataFrame) -> pd.DataFrame:
    if distance_df.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "family",
                "module",
                "parameter",
                "cosine_distance_mean",
                "cosine_distance_std",
                "abs_norm_shift_mean",
                "abs_norm_shift_std",
                "n",
            ]
        )
    grouped = (
        distance_df.groupby(["model", "family", "module", "parameter"])
        .agg(
            cosine_distance_mean=("cosine_distance", "mean"),
            cosine_distance_std=("cosine_distance", "std"),
            abs_norm_shift_mean=("abs_norm_shift", "mean"),
            abs_norm_shift_std=("abs_norm_shift", "std"),
            n=("case_id", "count"),
        )
        .reset_index()
        .sort_values(["model", "family", "module", "parameter"])
    )
    grouped["cosine_distance_std"] = grouped["cosine_distance_std"].fillna(0.0)
    grouped["abs_norm_shift_std"] = grouped["abs_norm_shift_std"].fillna(0.0)
    return grouped


def _text_features(text: str) -> dict:
    tokens = re.findall(r"\b\w+\b", text.lower())
    token_count = len(tokens)
    unique_ratio = len(set(tokens)) / token_count if token_count else 0.0
    sentence_count = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    newline_count = text.count("\n")
    punctuation_count = len(re.findall(r"[,;:()\-]", text))
    punctuation_ratio = punctuation_count / max(1, len(text))
    return {
        "token_count": token_count,
        "unique_ratio": unique_ratio,
        "sentence_count": sentence_count,
        "newline_count": newline_count,
        "punctuation_ratio": punctuation_ratio,
    }


def build_chat_metrics_dataframe(chat_records: List[dict]) -> pd.DataFrame:
    rows = []
    for rec in chat_records:
        text = rec.get("response_text", "") or ""
        feats = _text_features(text)
        rows.append(
            {
                "model": rec.get("model"),
                "family": rec.get("family"),
                "case_id": rec.get("case_id"),
                "parameter": rec.get("parameter"),
                "repeat_index": rec.get("repeat_index"),
                "response_text": text,
                **feats,
            }
        )
    return pd.DataFrame(rows)


def compute_behavior_distances(chat_metrics_df: pd.DataFrame) -> pd.DataFrame:
    if chat_metrics_df.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "family",
                "repeat_index",
                "parameter",
                "case_id",
                "baseline_case_id",
                "behavior_distance",
            ]
        )

    feature_cols = [
        "token_count",
        "unique_ratio",
        "sentence_count",
        "newline_count",
        "punctuation_ratio",
    ]

    out_rows = []
    group_cols = ["model", "family", "repeat_index"]
    for _, group in chat_metrics_df.groupby(group_cols):
        group_sorted = group.sort_values("parameter")
        baseline = group_sorted.iloc[0]
        baseline_vec = baseline[feature_cols].astype(float).to_numpy()
        baseline_case_id = baseline["case_id"]
        scale = np.abs(baseline_vec) + 1e-6

        for _, row in group_sorted.iterrows():
            vec = row[feature_cols].astype(float).to_numpy()
            distance = float(np.linalg.norm((vec - baseline_vec) / scale))
            out_rows.append(
                {
                    "model": row["model"],
                    "family": row["family"],
                    "repeat_index": row["repeat_index"],
                    "parameter": int(row["parameter"]),
                    "case_id": row["case_id"],
                    "baseline_case_id": baseline_case_id,
                    "behavior_distance": distance,
                }
            )
    return pd.DataFrame(out_rows)


def summarize_behavior_distances(behavior_df: pd.DataFrame) -> pd.DataFrame:
    if behavior_df.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "family",
                "parameter",
                "behavior_distance_mean",
                "behavior_distance_std",
                "n",
            ]
        )

    grouped = (
        behavior_df.groupby(["model", "family", "parameter"])
        .agg(
            behavior_distance_mean=("behavior_distance", "mean"),
            behavior_distance_std=("behavior_distance", "std"),
            n=("case_id", "count"),
        )
        .reset_index()
        .sort_values(["model", "family", "parameter"])
    )
    grouped["behavior_distance_std"] = grouped["behavior_distance_std"].fillna(0.0)
    return grouped
