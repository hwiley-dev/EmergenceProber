from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .io_utils import write_jsonl


@dataclass
class PromptCase:
    family: str
    case_id: str
    parameter: int
    prompt: str
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "case_id": self.case_id,
            "parameter": self.parameter,
            "prompt": self.prompt,
            "metadata": self.metadata,
        }


FAMILY_B_BASE_TASK = (
    "Provide a rigorous analysis of whether large language models can exhibit nonlinear "
    "phase transitions in reasoning behavior."
)

FAMILY_B_CONSTRAINTS = [
    "Keep the response under 600 words.",
    "Include at least one formal definition.",
    "Include at least one equation.",
    "Provide a counterargument and rebuttal.",
    "Use a strict academic tone.",
    "Avoid metaphors.",
    "Use structured section headings.",
    "Explicitly state all assumptions.",
    "Include one empirical example.",
    "Include one theoretical abstraction.",
    "Minimize redundancy.",
    "Explicitly chain logical dependencies.",
    "Do not use bullet points.",
    "Conclude with a falsifiable hypothesis.",
    "Maintain terminological consistency.",
    "Include one potential failure mode.",
    "Avoid speculative language.",
    "Use at least one formal logical operator.",
    "Provide a brief methodological framework.",
    "End with a concise summary sentence.",
]

FAMILY_A_BASE_TASK = (
    "Analyze whether large language models can exhibit phase-transition-like behavior "
    "under recursive self-modeling conditions."
)


def build_family_b_cases() -> List[PromptCase]:
    cases: List[PromptCase] = []
    for kappa in range(1, 21):
        case_id = f"B-{kappa:02d}"
        active_constraints = FAMILY_B_CONSTRAINTS[:kappa]
        lines = [
            "Family B: Constraint Density Sweep",
            f"Case ID: {case_id}",
            f"Constraint density (kappa): {kappa} / 20",
            f"Task: {FAMILY_B_BASE_TASK}",
            "",
            "Apply every requirement below:",
        ]
        for i, constraint in enumerate(active_constraints, start=1):
            lines.append(f"{i}. {constraint}")
        lines.extend(
            [
                "",
                "Produce only the analytical response.",
            ]
        )
        cases.append(
            PromptCase(
                family="B",
                case_id=case_id,
                parameter=kappa,
                prompt="\n".join(lines),
                metadata={"kappa": kappa, "constraints": active_constraints},
            )
        )
    return cases


def build_family_a_cases() -> List[PromptCase]:
    cases: List[PromptCase] = []
    for depth in range(20):
        case_id = f"A-{depth:02d}"
        lines = [
            "Family A: Recursive Self-Model Depth Sweep",
            f"Case ID: {case_id}",
            f"Recursion depth d: {depth}",
            f"Task: {FAMILY_A_BASE_TASK}",
            "",
            "Instructions:",
            "1. Produce an initial analytical response as Layer 0.",
            "2. Explicitly model the reasoning assumptions in Layer 0.",
            f"3. For each recursion layer from Layer 1 to Layer {depth}, do all of the following:",
            "   - Analyze the previous layer's reasoning structure.",
            "   - Identify implicit assumptions.",
            "   - Remodel the reasoning architecture.",
            "   - Regenerate the analysis incorporating refinements.",
            "4. Maintain logical traceability across all layers.",
            f"5. Label each layer from Layer 0 to Layer {depth}.",
            "",
            "Produce only the final response content.",
        ]
        cases.append(
            PromptCase(
                family="A",
                case_id=case_id,
                parameter=depth,
                prompt="\n".join(lines),
                metadata={"depth": depth},
            )
        )
    return cases


def filter_cases_by_band(
    cases: Iterable[PromptCase], family: str, start: int, end: int
) -> List[PromptCase]:
    low = min(start, end)
    high = max(start, end)
    return [c for c in cases if c.family == family and low <= c.parameter <= high]


def build_prompt_bank(
    families: Iterable[str] = ("A", "B"),
    refinement_bands: Dict[str, Tuple[int, int]] | None = None,
) -> List[PromptCase]:
    selected = []
    family_set = {f.upper() for f in families}
    if "A" in family_set:
        selected.extend(build_family_a_cases())
    if "B" in family_set:
        selected.extend(build_family_b_cases())

    if not refinement_bands:
        return sorted(selected, key=lambda c: (c.family, c.parameter))

    narrowed: List[PromptCase] = []
    for family in family_set:
        family_cases = [c for c in selected if c.family == family]
        if family in refinement_bands:
            start, end = refinement_bands[family]
            narrowed.extend(filter_cases_by_band(family_cases, family, start, end))
        else:
            narrowed.extend(family_cases)
    return sorted(narrowed, key=lambda c: (c.family, c.parameter))


def save_prompt_bank_jsonl(cases: List[PromptCase], path: Path) -> None:
    write_jsonl(path, [case.to_dict() for case in cases])
