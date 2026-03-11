from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .analysis import (
    build_activation_dataframe,
    build_chat_metrics_dataframe,
    compute_activation_distances,
    compute_behavior_distances,
    summarize_activation_distances,
    summarize_behavior_distances,
)
from .config import ExperimentConfig, create_run_directory
from .detection import candidate_boundary_regions, detect_change_points
from .io_utils import write_json
from .prompts import PromptCase, build_prompt_bank, save_prompt_bank_jsonl
from .reporting import (
    boundary_text,
    plot_activation_metrics,
    plot_behavior_metrics,
    save_csv_tables,
)
from .runner import ExperimentRunner


def create_default_config(
    models: Optional[List[str]] = None,
    module_names: Optional[List[str]] = None,
    repeats: int = 2,
    batch_size: int = 8,
    save_pooled_vectors: bool = True,
    save_raw_chat_result: bool = False,
    save_raw_activation_result: bool = False,
) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if models is not None:
        cfg.models = models
    if module_names is not None:
        cfg.module_names = module_names
    cfg.repeats = repeats
    cfg.batch_size = batch_size
    cfg.save_pooled_vectors = save_pooled_vectors
    cfg.save_raw_chat_result = save_raw_chat_result
    cfg.save_raw_activation_result = save_raw_activation_result
    return cfg


def prepare_run_dir(config: ExperimentConfig, run_name: str | None = None) -> Path:
    run_dir = create_run_directory(config.output_root, run_name=run_name)
    write_json(run_dir / "config.json", config.to_dict())
    return run_dir


def generate_prompt_bank(config: ExperimentConfig, run_dir: Path) -> List[PromptCase]:
    cases = build_prompt_bank(config.families, config.refinement_bands)
    save_prompt_bank_jsonl(cases, run_dir / "prompts.jsonl")
    write_json(
        run_dir / "prompt_bank_metadata.json",
        {
            "families": config.families,
            "refinement_bands": config.to_dict().get("refinement_bands", {}),
            "prompt_count": len(cases),
        },
    )
    return cases


async def run_inference(
    client,
    config: ExperimentConfig,
    prompt_cases: List[PromptCase],
    run_dir: Path,
) -> dict:
    runner = ExperimentRunner(client=client, config=config)
    results = await runner.run(prompt_cases=prompt_cases, run_dir=run_dir)
    write_json(
        run_dir / "result_counts.json",
        {
            "chat_record_count": len(results.get("chat_records", [])),
            "activation_record_count": len(results.get("activation_records", [])),
            "activation_runtime_metric_count": len(
                results.get("activation_runtime_metrics", [])
            ),
        },
    )
    return results


def analyze_outputs(results: dict, run_dir: Path) -> dict:
    activation_df = build_activation_dataframe(results.get("activation_records", []))
    activation_distance_df = compute_activation_distances(activation_df)
    module_summary_df = summarize_activation_distances(activation_distance_df)
    activation_runtime_df = pd.DataFrame(results.get("activation_runtime_metrics", []))

    chat_metrics_df = build_chat_metrics_dataframe(results.get("chat_records", []))
    behavior_distance_df = compute_behavior_distances(chat_metrics_df)
    behavior_summary_df = summarize_behavior_distances(behavior_distance_df)

    tables = {
        "activation_vectors_flat": activation_df,
        "activation_distances": activation_distance_df,
        "module_distance_table": module_summary_df,
        "activation_runtime_metrics": activation_runtime_df,
        "chat_metrics": chat_metrics_df,
        "behavior_distances": behavior_distance_df,
        "behavior_distance_summary": behavior_summary_df,
    }
    save_csv_tables(run_dir, tables)

    return {
        "activation_df": activation_df,
        "activation_distance_df": activation_distance_df,
        "module_summary_df": module_summary_df,
        "activation_runtime_df": activation_runtime_df,
        "chat_metrics_df": chat_metrics_df,
        "behavior_distance_df": behavior_distance_df,
        "behavior_summary_df": behavior_summary_df,
    }


def detect_regime_shifts(analysis: dict, config: ExperimentConfig, run_dir: Path) -> dict:
    module_summary_df: pd.DataFrame = analysis["module_summary_df"]
    behavior_summary_df: pd.DataFrame = analysis["behavior_summary_df"]

    act_cp = detect_change_points(
        module_summary_df,
        metric_col="cosine_distance_mean",
        group_cols=["model", "family", "module"],
        z_threshold=config.detection_z_threshold,
        min_jump=config.detection_min_jump,
    )
    norm_cp = detect_change_points(
        module_summary_df,
        metric_col="abs_norm_shift_mean",
        group_cols=["model", "family", "module"],
        z_threshold=config.detection_z_threshold,
        min_jump=config.detection_min_jump,
    )
    beh_cp = detect_change_points(
        behavior_summary_df,
        metric_col="behavior_distance_mean",
        group_cols=["model", "family"],
        z_threshold=config.detection_z_threshold,
        min_jump=config.detection_min_jump,
    )
    if not beh_cp.empty:
        beh_cp = beh_cp.copy()
        beh_cp["module"] = "(output_behavior)"

    activation_regions = candidate_boundary_regions(
        act_cp,
        group_cols=["model", "family", "module"],
        padding=config.refinement_padding,
    )
    behavior_regions = candidate_boundary_regions(
        beh_cp,
        group_cols=["model", "family", "module"],
        padding=config.refinement_padding,
    )

    all_regions = pd.concat(
        [activation_regions, behavior_regions], ignore_index=True
    ).drop_duplicates()

    save_csv_tables(
        run_dir,
        {
            "change_points_activation_cosine": act_cp,
            "change_points_activation_norm": norm_cp,
            "change_points_behavior": beh_cp,
            "candidate_regions": all_regions,
        },
    )

    return {
        "activation_cosine_change_points": act_cp,
        "activation_norm_change_points": norm_cp,
        "behavior_change_points": beh_cp,
        "candidate_regions": all_regions,
    }


def create_reports(analysis: dict, detection: dict, run_dir: Path) -> dict:
    module_summary_df: pd.DataFrame = analysis["module_summary_df"]
    behavior_summary_df: pd.DataFrame = analysis["behavior_summary_df"]
    regions_df: pd.DataFrame = detection["candidate_regions"]

    activation_plots = plot_activation_metrics(module_summary_df, run_dir)
    behavior_plots = plot_behavior_metrics(behavior_summary_df, run_dir)
    text = boundary_text(regions_df)

    write_json(
        run_dir / "report_manifest.json",
        {
            "activation_plot_count": len(activation_plots),
            "behavior_plot_count": len(behavior_plots),
            "boundary_text": text,
        },
    )

    return {
        "activation_plots": activation_plots,
        "behavior_plots": behavior_plots,
        "boundary_text": text,
    }


async def run_full_experiment(client, config: ExperimentConfig | None = None) -> dict:
    if config is None:
        config = create_default_config()

    run_dir = prepare_run_dir(config)
    prompt_cases = generate_prompt_bank(config, run_dir)
    results = await run_inference(client, config, prompt_cases, run_dir)
    analysis = analyze_outputs(results, run_dir)
    detection = detect_regime_shifts(analysis, config, run_dir)
    report = create_reports(analysis, detection, run_dir)

    return {
        "run_dir": str(run_dir),
        "config": config.to_dict(),
        "results": results,
        "analysis": analysis,
        "detection": detection,
        "report": report,
    }
