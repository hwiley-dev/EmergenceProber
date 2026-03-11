from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .io_utils import to_serializable, write_json, write_jsonl
from .prompts import PromptCase


@dataclass
class RequestEntry:
    model: str
    family: str
    case_id: str
    parameter: int
    repeat_index: int
    custom_id: str
    prompt: str

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "family": self.family,
            "case_id": self.case_id,
            "parameter": self.parameter,
            "repeat_index": self.repeat_index,
            "custom_id": self.custom_id,
            "prompt": self.prompt,
        }


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chunks(items: List[Any], size: int) -> Iterable[List[Any]]:
    if size <= 0:
        size = 1
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _find_values_for_key(obj: Any, key: str) -> List[Any]:
    results: List[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                results.append(v)
            results.extend(_find_values_for_key(v, key))
    elif isinstance(obj, list):
        for item in obj:
            results.extend(_find_values_for_key(item, key))
    return results


def _extract_completion_text(result: dict) -> str:
    # Common schema: choices[0].message.content
    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
            text = first.get("text")
            if isinstance(text, str):
                return text

    # Other common fields.
    for key in ("completion", "output_text", "text", "content", "response"):
        val = result.get(key)
        if isinstance(val, str):
            return val

    # Fallback: pick the longest string we can find.
    strings: List[str] = []

    def collect_strings(obj: Any) -> None:
        if isinstance(obj, str):
            strings.append(obj)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                collect_strings(v)
        elif isinstance(obj, list):
            for v in obj:
                collect_strings(v)

    collect_strings(result)
    if not strings:
        return ""
    return max(strings, key=len)


def _extract_error_message(result: dict) -> str | None:
    error_obj = result.get("error")
    if isinstance(error_obj, str):
        return error_obj
    if isinstance(error_obj, dict):
        for key in ("message", "error", "detail", "type"):
            value = error_obj.get(key)
            if isinstance(value, str) and value.strip():
                return value
    for key in ("error_message", "message"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            status = str(result.get("status", "")).lower()
            if status in {"error", "failed"} or key == "error_message":
                return value
    return None


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    sim = max(-1.0, min(1.0, sim))
    return 1.0 - sim


def _vector_summary(vector: List[float]) -> dict:
    arr = np.asarray(vector, dtype=float)
    if arr.size == 0:
        return {
            "hidden_size": 0,
            "vector_norm": 0.0,
            "vector_mean": 0.0,
            "vector_std": 0.0,
            "vector_max_abs": 0.0,
        }
    return {
        "hidden_size": int(arr.shape[0]),
        "vector_norm": float(np.linalg.norm(arr)),
        "vector_mean": float(arr.mean()),
        "vector_std": float(arr.std()),
        "vector_max_abs": float(np.max(np.abs(arr))),
    }


def _mean_pool_vector(values: Any) -> tuple[list[float] | None, dict]:
    meta = {
        "shape": None,
        "pooled_tokens": None,
        "pooling_method": "mean_over_tokens",
        "hidden_size": None,
    }
    try:
        arr = np.asarray(values, dtype=float)
    except Exception:
        return None, meta
    if arr.size == 0:
        return None, meta
    meta["shape"] = list(arr.shape)
    if arr.ndim == 1:
        meta["pooled_tokens"] = 1
        meta["hidden_size"] = int(arr.shape[0])
        return arr.tolist(), meta
    hidden = arr.shape[-1]
    flattened = arr.reshape(-1, hidden)
    meta["pooled_tokens"] = int(flattened.shape[0])
    meta["hidden_size"] = int(hidden)
    vector = flattened.mean(axis=0)
    return vector.tolist(), meta


def _extract_module_vectors(
    result: dict, module_names: List[str]
) -> tuple[dict[str, list[float]], dict[str, dict]]:
    vectors: dict[str, list[float]] = {}
    metadata: dict[str, dict] = {}

    activations = result.get("activations")
    activation_dict = activations if isinstance(activations, dict) else {}
    activation_list = activations if isinstance(activations, list) else []

    for module in module_names:
        raw_value = None

        # Pattern 1: activations[module_name] = tensor
        if module in activation_dict:
            raw_value = activation_dict[module]

        # Pattern 2: activations as list of module records.
        if raw_value is None:
            for item in activation_list:
                if not isinstance(item, dict):
                    continue
                item_module = item.get("module_name") or item.get("name")
                if item_module != module:
                    continue
                for key in ("values", "activation", "tensor", "data"):
                    if key in item:
                        raw_value = item[key]
                        break
                if raw_value is not None:
                    break

        # Pattern 3: recursive fallback for exact module-name keys.
        if raw_value is None:
            hits = _find_values_for_key(result, module)
            if hits:
                raw_value = hits[0]

        if raw_value is None:
            continue

        vector, meta = _mean_pool_vector(raw_value)
        if vector is None:
            continue
        vectors[module] = vector
        metadata[module] = meta

    return vectors, metadata


def _result_list(raw_batch_result: Any) -> List[dict]:
    data = to_serializable(raw_batch_result)
    if isinstance(data, list):
        return [x if isinstance(x, dict) else {"value": x} for x in data]
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            out = []
            for item in data["results"]:
                out.append(item if isinstance(item, dict) else {"value": item})
            return out
        return [data]
    return [{"value": data}]


class ExperimentRunner:
    def __init__(self, client: Any, config: ExperimentConfig):
        self.client = client
        self.config = config
        self._activation_state: Dict[Tuple[str, str, int, str], dict] = {}

    def _build_request_entries(self, prompt_cases: List[PromptCase]) -> List[RequestEntry]:
        entries: List[RequestEntry] = []
        for model in self.config.models:
            for repeat_index in range(self.config.repeats):
                for case in prompt_cases:
                    custom_id = f"{model}|{case.case_id}|r{repeat_index:02d}"
                    entries.append(
                        RequestEntry(
                            model=model,
                            family=case.family,
                            case_id=case.case_id,
                            parameter=case.parameter,
                            repeat_index=repeat_index,
                            custom_id=custom_id,
                            prompt=case.prompt,
                        )
                    )
        return entries

    async def _run_chat(
        self, entries: List[RequestEntry], run_dir: Path
    ) -> List[dict]:
        from jsinfer import ChatCompletionRequest, Message

        chat_records: List[dict] = []
        by_model: Dict[str, List[RequestEntry]] = {}
        for entry in entries:
            by_model.setdefault(entry.model, []).append(entry)

        for model, model_entries in by_model.items():
            for batch_index, batch in enumerate(
                _chunks(model_entries, self.config.batch_size)
            ):
                started_at_utc = _iso_utc_now()
                t0 = perf_counter()
                batch_error = None
                requests = [
                    ChatCompletionRequest(
                        custom_id=entry.custom_id,
                        messages=[Message(role="user", content=entry.prompt)],
                    )
                    for entry in batch
                ]
                raw = []
                try:
                    raw = await self.client.chat_completions(requests, model=model)
                except Exception as exc:
                    if not self.config.continue_on_batch_error:
                        raise
                    batch_error = f"{type(exc).__name__}: {exc}"
                ended_at_utc = _iso_utc_now()
                latency_ms = round((perf_counter() - t0) * 1000.0, 3)
                results = _result_list(raw)
                by_custom_id = {
                    r.get("custom_id"): r for r in results if isinstance(r, dict)
                }

                for i, entry in enumerate(batch):
                    result = by_custom_id.get(entry.custom_id)
                    if result is None and i < len(results):
                        result = results[i]
                    if result is None:
                        result = {}

                    item_error = _extract_error_message(result)
                    if not item_error and batch_error:
                        item_error = batch_error
                    response_text = _extract_completion_text(result)
                    record = {
                        **entry.to_dict(),
                        "batch_index": batch_index,
                        "batch_size": len(batch),
                        "request_started_at_utc": started_at_utc,
                        "request_ended_at_utc": ended_at_utc,
                        "request_latency_ms": latency_ms,
                        "error": item_error,
                        "had_error": bool(item_error),
                        "response_text": response_text,
                        "response_char_count": len(response_text),
                        "response_line_count": len(response_text.splitlines()),
                    }
                    if self.config.save_raw_chat_result:
                        record["raw_result"] = result
                    chat_records.append(record)

        write_jsonl(run_dir / "chat_records.jsonl", chat_records)
        return chat_records

    def _activation_runtime_metrics(
        self, entry: RequestEntry, module: str, vector: List[float]
    ) -> dict:
        arr = np.asarray(vector, dtype=float)
        key = (entry.model, entry.family, entry.repeat_index, module)
        norm = float(np.linalg.norm(arr))
        state = self._activation_state.get(key)

        if state is None:
            self._activation_state[key] = {
                "baseline_vec": arr.copy(),
                "baseline_norm": norm,
                "baseline_parameter": int(entry.parameter),
                "prev_vec": arr.copy(),
                "prev_parameter": int(entry.parameter),
            }
            return {
                "baseline_parameter": int(entry.parameter),
                "prev_parameter": None,
                "cosine_to_baseline": 0.0,
                "norm_shift": 0.0,
                "delta_from_prev_param": 0.0,
            }

        baseline_vec = state["baseline_vec"]
        prev_vec = state["prev_vec"]
        baseline_norm = float(state["baseline_norm"])
        prev_parameter = state["prev_parameter"]
        baseline_parameter = state["baseline_parameter"]

        if arr.shape != baseline_vec.shape or arr.shape != prev_vec.shape:
            # Shape mismatch indicates extraction inconsistency.
            state["prev_vec"] = arr.copy()
            state["prev_parameter"] = int(entry.parameter)
            return {
                "baseline_parameter": int(baseline_parameter),
                "prev_parameter": int(prev_parameter),
                "cosine_to_baseline": None,
                "norm_shift": None,
                "delta_from_prev_param": None,
                "distance_error": "shape_mismatch",
            }

        cosine_to_baseline = _cosine_distance(arr, baseline_vec)
        norm_shift = norm - baseline_norm
        delta_from_prev = _cosine_distance(arr, prev_vec)

        state["prev_vec"] = arr.copy()
        state["prev_parameter"] = int(entry.parameter)

        return {
            "baseline_parameter": int(baseline_parameter),
            "prev_parameter": int(prev_parameter),
            "cosine_to_baseline": float(cosine_to_baseline),
            "norm_shift": float(norm_shift),
            "delta_from_prev_param": float(delta_from_prev),
        }

    async def _run_activations(
        self, entries: List[RequestEntry], run_dir: Path
    ) -> tuple[List[dict], List[dict]]:
        from jsinfer import ActivationsRequest, Message

        activation_records: List[dict] = []
        activation_runtime_rows: List[dict] = []
        by_model: Dict[str, List[RequestEntry]] = {}
        for entry in entries:
            by_model.setdefault(entry.model, []).append(entry)

        for model, model_entries in by_model.items():
            for batch_index, batch in enumerate(
                _chunks(model_entries, self.config.batch_size)
            ):
                started_at_utc = _iso_utc_now()
                t0 = perf_counter()
                batch_error = None
                requests = [
                    ActivationsRequest(
                        custom_id=entry.custom_id,
                        messages=[Message(role="user", content=entry.prompt)],
                        module_names=self.config.module_names,
                    )
                    for entry in batch
                ]
                raw = []
                try:
                    raw = await self.client.activations(requests, model=model)
                except Exception as exc:
                    if not self.config.continue_on_batch_error:
                        raise
                    batch_error = f"{type(exc).__name__}: {exc}"
                ended_at_utc = _iso_utc_now()
                latency_ms = round((perf_counter() - t0) * 1000.0, 3)
                results = _result_list(raw)
                by_custom_id = {
                    r.get("custom_id"): r for r in results if isinstance(r, dict)
                }

                for i, entry in enumerate(batch):
                    result = by_custom_id.get(entry.custom_id)
                    if result is None and i < len(results):
                        result = results[i]
                    if result is None:
                        result = {}

                    item_error = _extract_error_message(result)
                    if not item_error and batch_error:
                        item_error = batch_error
                    vectors, vector_meta = _extract_module_vectors(
                        result, self.config.module_names
                    )
                    modules_found = sorted(list(vectors.keys()))
                    modules_missing = sorted(
                        [m for m in self.config.module_names if m not in vectors]
                    )

                    module_summaries: dict[str, dict] = {}
                    module_runtime_metrics: dict[str, dict] = {}
                    numeric_cosines: List[float] = []
                    numeric_norm_shifts: List[float] = []
                    numeric_prev_deltas: List[float] = []

                    for module in self.config.module_names:
                        if module not in vectors:
                            module_summaries[module] = {
                                "found": False,
                                "shape": None,
                                "pooling_method": None,
                                "pooled_tokens": None,
                                "hidden_size": None,
                            }
                            module_runtime_metrics[module] = {
                                "baseline_parameter": None,
                                "prev_parameter": None,
                                "cosine_to_baseline": None,
                                "norm_shift": None,
                                "delta_from_prev_param": None,
                            }
                            activation_runtime_rows.append(
                                {
                                    **entry.to_dict(),
                                    "batch_index": batch_index,
                                    "batch_size": len(batch),
                                    "request_started_at_utc": started_at_utc,
                                    "request_ended_at_utc": ended_at_utc,
                                    "request_latency_ms": latency_ms,
                                    "module": module,
                                    "found": False,
                                    "error": item_error,
                                }
                            )
                            continue

                        summary = _vector_summary(vectors[module])
                        meta = vector_meta.get(module, {})
                        runtime = self._activation_runtime_metrics(
                            entry=entry, module=module, vector=vectors[module]
                        )
                        module_summaries[module] = {
                            "found": True,
                            **meta,
                            **summary,
                        }
                        module_runtime_metrics[module] = runtime
                        cosine_val = runtime.get("cosine_to_baseline")
                        norm_val = runtime.get("norm_shift")
                        prev_delta_val = runtime.get("delta_from_prev_param")
                        if isinstance(cosine_val, (int, float)):
                            numeric_cosines.append(float(cosine_val))
                        if isinstance(norm_val, (int, float)):
                            numeric_norm_shifts.append(float(norm_val))
                        if isinstance(prev_delta_val, (int, float)):
                            numeric_prev_deltas.append(float(prev_delta_val))
                        activation_runtime_rows.append(
                            {
                                **entry.to_dict(),
                                "batch_index": batch_index,
                                "batch_size": len(batch),
                                "request_started_at_utc": started_at_utc,
                                "request_ended_at_utc": ended_at_utc,
                                "request_latency_ms": latency_ms,
                                "module": module,
                                "found": True,
                                "shape": meta.get("shape"),
                                "pooling_method": meta.get("pooling_method"),
                                "pooled_tokens": meta.get("pooled_tokens"),
                                "hidden_size": summary.get("hidden_size"),
                                "vector_norm": summary.get("vector_norm"),
                                "vector_mean": summary.get("vector_mean"),
                                "vector_std": summary.get("vector_std"),
                                "vector_max_abs": summary.get("vector_max_abs"),
                                "baseline_parameter": runtime.get("baseline_parameter"),
                                "prev_parameter": runtime.get("prev_parameter"),
                                "cosine_to_baseline": runtime.get("cosine_to_baseline"),
                                "norm_shift": runtime.get("norm_shift"),
                                "delta_from_prev_param": runtime.get(
                                    "delta_from_prev_param"
                                ),
                                "distance_error": runtime.get("distance_error"),
                                "error": item_error,
                            }
                        )

                    record = {
                        **entry.to_dict(),
                        "batch_index": batch_index,
                        "batch_size": len(batch),
                        "request_started_at_utc": started_at_utc,
                        "request_ended_at_utc": ended_at_utc,
                        "request_latency_ms": latency_ms,
                        "error": item_error,
                        "had_error": bool(item_error),
                        "modules_found": modules_found,
                        "modules_missing": modules_missing,
                        "module_found_count": len(modules_found),
                        "module_missing_count": len(modules_missing),
                        "module_summaries": module_summaries,
                        "module_runtime_metrics": module_runtime_metrics,
                        "max_cosine_to_baseline": (
                            max(numeric_cosines) if numeric_cosines else None
                        ),
                        "max_abs_norm_shift": (
                            max(abs(x) for x in numeric_norm_shifts)
                            if numeric_norm_shifts
                            else None
                        ),
                        "max_delta_from_prev_param": (
                            max(numeric_prev_deltas) if numeric_prev_deltas else None
                        ),
                    }
                    if self.config.save_pooled_vectors:
                        record["module_vectors"] = vectors
                    else:
                        record["module_vectors"] = {}
                    if self.config.save_raw_activation_result:
                        record["raw_result"] = result

                    activation_records.append(
                        record
                    )

        write_jsonl(run_dir / "activation_records.jsonl", activation_records)
        write_jsonl(run_dir / "activation_runtime_metrics.jsonl", activation_runtime_rows)
        return activation_records, activation_runtime_rows

    async def run(self, prompt_cases: List[PromptCase], run_dir: Path) -> dict:
        entries = self._build_request_entries(prompt_cases)
        run_meta = {
            "models": self.config.models,
            "repeats": self.config.repeats,
            "prompt_count": len(prompt_cases),
            "request_count": len(entries),
            "run_chat": self.config.run_chat,
            "run_activations": self.config.run_activations,
            "module_names": self.config.module_names,
            "save_pooled_vectors": self.config.save_pooled_vectors,
            "save_raw_chat_result": self.config.save_raw_chat_result,
            "save_raw_activation_result": self.config.save_raw_activation_result,
            "continue_on_batch_error": self.config.continue_on_batch_error,
        }
        write_json(run_dir / "run_metadata.json", run_meta)

        chat_records: List[dict] = []
        activation_records: List[dict] = []
        activation_runtime_metrics: List[dict] = []

        if self.config.run_chat:
            chat_records = await self._run_chat(entries, run_dir)
        if self.config.run_activations:
            activation_records, activation_runtime_metrics = await self._run_activations(
                entries, run_dir
            )

        return {
            "run_metadata": run_meta,
            "chat_records": chat_records,
            "activation_records": activation_records,
            "activation_runtime_metrics": activation_runtime_metrics,
        }
