from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class ExperimentConfig:
    # One or more model names accepted by jsinfer.
    models: List[str] = field(default_factory=lambda: ["dormant-model-2"])
    # Module names for activation extraction.
    module_names: List[str] = field(
        default_factory=lambda: ["model.layers.0.mlp.down_proj"]
    )
    # Number of repeated runs per prompt.
    repeats: int = 2
    # Requests per API call.
    batch_size: int = 8
    # Toggle chat completion calls.
    run_chat: bool = True
    # Toggle activation calls.
    run_activations: bool = True
    # Keep pooled activation vectors in saved records (recommended).
    save_pooled_vectors: bool = True
    # Save full raw chat payloads (can be large).
    save_raw_chat_result: bool = False
    # Save full raw activation payloads (can be very large).
    save_raw_activation_result: bool = False
    # Continue processing batches if one batch fails.
    continue_on_batch_error: bool = True
    # Prompt families to include.
    families: List[str] = field(default_factory=lambda: ["A", "B"])
    # Optional narrowed sweep windows, e.g. {"A": (5, 9), "B": (11, 15)}.
    refinement_bands: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    # Where run folders are created.
    output_root: str = "runs"
    # Detection thresholds.
    detection_z_threshold: float = 3.0
    detection_min_jump: float = 0.08
    refinement_padding: int = 1

    def to_dict(self) -> dict:
        data = asdict(self)
        # Ensure JSON-serializable lists for tuple values.
        data["refinement_bands"] = {
            key: [value[0], value[1]] for key, value in self.refinement_bands.items()
        }
        return data


def create_run_directory(output_root: str = "runs", run_name: str | None = None) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"run_{timestamp}"
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
