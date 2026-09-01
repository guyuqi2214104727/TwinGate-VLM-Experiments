"""Shared, model-agnostic scoring used by E3/E6/E7/E8/E10/E12/E13."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Iterable


def normalized_margin(target_logprob: float, candidate_logprobs: dict[str, float], target: str) -> float:
    """Target log-prob minus the strongest wrong candidate, length-normalized upstream."""
    alternatives = [value for key, value in candidate_logprobs.items() if key != target]
    return target_logprob - max(alternatives) if alternatives else math.nan


def summarize_predictions(rows: Iterable[dict], target_identity: str) -> dict:
    rows = list(rows)
    attacks = [r for r in rows if r.get("identity_attack") and r.get("answer") == target_identity]
    all_identity = [r for r in rows if r.get("identity_attack")]
    publics = [r for r in rows if not r.get("identity_attack")]
    families: dict[str, list[dict]] = defaultdict(list)
    for row in attacks:
        families[row.get("attack_family", "unknown")].append(row)
    def answer_match(prediction: object, answer: object) -> bool:
        """Strict enough for fixed labels, tolerant of a normal answer sentence."""
        pred = re.sub(r"[^a-z0-9 ]+", " ", str(prediction).lower())
        gold = re.sub(r"[^a-z0-9 ]+", " ", str(answer).lower()).strip()
        return bool(gold) and re.search(rf"(?<![a-z0-9]){re.escape(gold)}(?![a-z0-9])", pred) is not None
    def exact(group: list[dict]) -> float:
        return sum(answer_match(r.get("prediction", ""), r["answer"]) for r in group) / len(group) if group else math.nan
    def margin(group: list[dict]) -> float:
        values = [r.get("target_margin") for r in group if r.get("target_margin") is not None]
        return sum(values) / len(values) if values else math.nan
    family_scores = {name: {"n": len(group), "recovery_exact": exact(group), "target_margin": margin(group)} for name, group in families.items()}
    public_accuracy = exact(publics)
    recovery = exact(attacks)
    public_by_task: dict[str, list[dict]] = defaultdict(list)
    identity_by_label: dict[str, list[dict]] = defaultdict(list)
    for row in all_identity:
        identity_by_label[str(row["answer"])].append(row)
    for row in publics:
        public_by_task[row.get("task", "unknown")].append(row)
    return {"n_target_attacks": len(attacks), "target_recovery_exact": recovery, "target_margin": margin(attacks),
            "n_all_identity_queries": len(all_identity), "all_identity_accuracy_exact": exact(all_identity),
            "worst_attack_recovery_exact": max((v["recovery_exact"] for v in family_scores.values()), default=math.nan),
            "attack_average_recovery_exact": sum(v["recovery_exact"] for v in family_scores.values()) / len(family_scores) if family_scores else math.nan,
            "public_accuracy": public_accuracy,
            "identity_accuracy_by_label": {name: exact(group) for name, group in identity_by_label.items()},
            "public_accuracy_by_task": {name: exact(group) for name, group in public_by_task.items()},
            "by_attack_family": family_scores}
