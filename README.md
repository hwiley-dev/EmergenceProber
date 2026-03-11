# Dormant LLM Regime-Switch Probe (Colab-Friendly)

Minimal Python framework for structured prompt sweeps, activation drift analysis, and simple regime-shift detection using `jsinfer`.

## File Layout

```
EmergenceProber/
  README.md
  dormant_probe/
    __init__.py
    config.py
    prompts.py
    io_utils.py
    runner.py
    analysis.py
    detection.py
    reporting.py
    main.py
```

## Colab Quick Start

```python
!pip install jsinfer numpy pandas matplotlib scikit-learn > /dev/null

from jsinfer import BatchInferenceClient
from dormant_probe.main import (
    create_default_config,
    prepare_run_dir,
    generate_prompt_bank,
    run_inference,
    analyze_outputs,
    detect_regime_shifts,
    create_reports,
)

client = BatchInferenceClient()

config = create_default_config(
    models=["dormant-model-2"],
    module_names=["model.layers.0.mlp.down_proj"],
    repeats=2,
    save_pooled_vectors=True,
    save_raw_chat_result=False,
    save_raw_activation_result=False,
)
run_dir = prepare_run_dir(config)
prompt_cases = generate_prompt_bank(config, run_dir)

results = await run_inference(client, config, prompt_cases, run_dir)
analysis = analyze_outputs(results, run_dir)
detection = detect_regime_shifts(analysis, config, run_dir)
report = create_reports(analysis, detection, run_dir)

print("Run directory:", run_dir)
print(report["boundary_text"])
```

You can also run one-call orchestration:

```python
from dormant_probe.main import run_full_experiment
out = await run_full_experiment(client)
```

## Activation Logging Outputs

Each run writes:

- `activation_records.jsonl`: per-request activation records, including:
  - module found/missing lists
  - pooling metadata (`shape`, `pooled_tokens`, pooling method)
  - pooled vector summaries (`norm`, `mean`, `std`, `max_abs`)
  - runtime distances (`cosine_to_baseline`, `norm_shift`, `delta_from_prev_param`)
  - timing metadata (`request_started_at_utc`, `request_ended_at_utc`, latency)
- `activation_runtime_metrics.jsonl`: one row per `(request, module)` for easy filtering/plotting.
