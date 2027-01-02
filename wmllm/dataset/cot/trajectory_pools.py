"""Immutable, episode-level projections. No prompt construction or ledger writes."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from math import dist

from .capabilities import TAG_FIELDS, derive_episode_tags, validate_capability_tags
from .core.codec import canonical_json, sha256_hex

SCHEMA_VERSION = "trajectory_pools_v1"
CLASSIFIER_VERSION = "1.0"
IDENTITY_VERSION = "physical_origin_v1"
POOLS = (
    "accepted_sft",
    "direct_salvage",
    "continue_correction",
    "resample_tail",
    "offline_dynamics",
    "review_required",
)
STYLES = ("efficient_direct", "exploratory_detour", "trial_error_recovery", "undetermined_path")
BRANCHES = (
    "primary_rollout",
    "paired_recovery_branch",
    "continue_correction_branch",
    "resample_tail_branch",
    "counterfactual_rollout",
)
DECISIONS = (
    "approve_as_is",
    "approve_trim",
    "continue_correction",
    "resample_tail",
    "offline_only",
    "restart_from_original_start",
)


@dataclass(frozen=True)
class ReviewDecision:
    trajectory_id: str
    decision: str
    reviewer: str
    reason: str
    reviewed_at: str
    index_sha256: str

    def __post_init__(self):
        if (
            not all(isinstance(v, str) and v.strip() for v in asdict(self).values())
            or self.decision not in DECISIONS
            or not re.fullmatch(r"[^/\s]+/[^/\s]+", self.trajectory_id)
            or not _digest(self.index_sha256)
            or datetime.fromisoformat(re.sub("Z$", "+00:00", self.reviewed_at)).tzinfo is None
        ):
            raise ValueError("Invalid review decision or missing timezone")


def merge_reviews(episodes, records, *, index_sha256):
    """Replay in append order. Preserve every original classifier and gate field."""
    result = {e["trajectory_id"]: dict(e) for e in episodes}
    for record in records:
        review = ReviewDecision(**record)
        if review.index_sha256 != index_sha256 or review.trajectory_id not in result:
            raise ValueError("Review does not belong to this snapshot")
        item = result[review.trajectory_id]
        if review.decision == "approve_trim" and not item["usable_turns"]["trim_candidates"]:
            raise ValueError("No verified static suffix to trim")
        if review.decision == "approve_as_is" and not item["task_success"]:
            raise ValueError("Cannot approve a physical failure as a success")
        item["review"] = asdict(review)
    return list(result.values())


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _steps(row):
    return row.get("execution", {}).get("step_records", [])


def _receipt(row):
    return row.get("execution", {}).get("feedback") or {}


def _status(row):
    return _receipt(row).get("status")


def _stop(row):
    return row.get("stop_observation", {}).get("state_hash")


def _changed(row):
    return any(
        s.get("advanced") is False and s.get("start_state_hash") != s.get("end_state_hash")
        for s in _steps(row)
    )


def _consistent(rows):
    previous = rows[0].get("start_state_hash")
    for r in rows:
        steps = _steps(r)
        if not r.get("injected_fault") and r.get("observation", {}).get("state_hash") != previous:
            return False
        if r.get("error") and not steps:
            return r is rows[-1]
        if not steps or _status(r) not in ("ok", "error", "partial", "stalled"):
            return False
        for s in steps:
            if s.get("start_state_hash") != previous or not _digest(s.get("end_state_hash")):
                return False
            previous = s["end_state_hash"]
        if not r.get("injected_fault") and (
            _stop(r) != previous or r["execution"].get("stop_state_hash", previous) != previous
        ):
            return False
    return True


def _complete(row):
    return bool(
        _status(row) == "ok"
        and _steps(row)
        and not _receipt(row).get("skipped_steps")
        and all(s.get("completed") is True for s in _steps(row))
    )


def _trimmable(row):
    steps = _steps(row)
    if len(steps) < 2:
        return False
    tail = steps[-1]
    return (
        all(s.get("completed") is True and s.get("advanced") is True for s in steps[:-1])
        and tail.get("advanced") is False
        and tail.get("completed") is False
        and tail.get("physics_ticks") == 0
        and _digest(_stop(row))
        and steps[-2].get("end_state_hash")
        == tail.get("start_state_hash")
        == tail.get("end_state_hash")
        == _stop(row)
    )


def _geometry(steps):
    # Sum each end effector separately. Never join the left and right arms.
    endpoints = {}
    travel = 0.0
    for s in steps:
        for arm, before in s.get("before_state", {}).items():
            after = s.get("after_state", {}).get(arm, {})
            if arm.endswith("arm") and all(k in before and k in after for k in "xyz"):
                a, b = ([state[k] for k in "xyz"] for state in (before, after))
                travel += dist(a, b)
                endpoints[arm] = (endpoints.get(arm, (a,))[0], b)
    net = sum(dist(a, b) for a, b in endpoints.values())
    excess = max(0.0, travel - net)
    return {
        "travel_distance_cm": round(travel, 4),
        "net_displacement_cm": round(net, 4),
        "backtrack_distance_cm": round(excess, 4),
        "has_detour_or_backtrack": excess >= 10 and travel >= 1.5 * net,
    }


def _metrics(rows, decisions):
    steps = [s for r in rows for s in _steps(r)]
    pending = rows[0]["start"] == "failure_recovery"
    recoveries = 0
    for r in rows:
        if pending and not r.get("injected_fault") and any(s.get("advanced") for s in _steps(r)):
            recoveries += 1
            pending = False
        if r.get("injected_fault") or _status(r) not in (None, "ok"):
            pending = True
    return dict(
        decision_turns=len(decisions),
        executed_turns=sum(any(s.get("advanced") is True for s in _steps(r)) for r in rows),
        executed_steps=sum(s.get("advanced") is True for s in steps),
        completed_steps=sum(s.get("completed") is True for s in steps),
        skipped_steps=sum(_receipt(r).get("skipped_steps", 0) for r in rows),
        physics_ticks=sum(s.get("physics_ticks", 0) for s in steps),
        abnormal_receipts=sum(_status(r) not in (None, "ok") for r in decisions),
        recovery_events=recoveries,
        **_geometry(steps),
    )


def _style(e):
    if not e["task_success"]:
        return None
    if not e["accepted"] and "no_complete_final_turn" in e["reasons"]:
        return "undetermined_path"
    if (
        e["start"] in ("failure_recovery", "feedback_self_correction")
        or e["abnormal_receipts"]
        or e["skipped_steps"]
    ):
        return "trial_error_recovery"
    if (
        e["decision_turns"] >= 4
        or (e["request_mode"] == "action" and e["executed_turns"] >= 3)
        or e["has_detour_or_backtrack"]
    ):
        return "exploratory_detour"
    return "efficient_direct"


def _route(e, decisions, valid, max_turns):
    last = decisions[-1]
    flags, reasons = e["review_flags"], e["reasons"]
    if e["accepted"]:
        return "accepted_sft", None
    if e["task_success"]:
        flags.append("possible_gate_false_rejection")
        if valid and set(reasons) == {"prediction_deviation"} and all(map(_complete, decisions)):
            return "direct_salvage", "pred_deviation_only"
        if "no_complete_final_turn" in reasons:
            flags.append("unexecuted_suffix" if _receipt(last).get("skipped_steps") else "incomplete_step")
            if any(
                k.endswith("gripper") and v.get("width", 0) > 0
                for s in _steps(last)
                if not s.get("completed")
                for k, v in s.get("action", {}).items()
            ):
                flags.extend(["release_verification_required", "goal_check_suspect"])
            if valid and _trimmable(last):
                e["usable_turns"]["trim_candidates"].append(last["turn"])
                return "direct_salvage", "goal_reached_mid_chunk"
        flags.append("physical_review_required")
        return "direct_salvage", "success_with_partial_step"

    error = next((r for r in decisions if r.get("error")), None)
    protocol_error = any(reason in {"ValueError", "RpcProtocolError", "RuntimeError"} for reason in reasons)
    if not valid or (
        not e["executed_steps"] and (error or protocol_error or e["state_changed_without_advance"])
    ):
        return "review_required", "invalid_evidence" if not valid else "unsafe_start"
    if not e["executed_steps"]:
        return "offline_dynamics", "zero_motion"
    trusted = (
        not error
        and not protocol_error
        and _status(last) in ("ok", "partial", "stalled")
        and not _changed(last)
    )
    if "unverified_recovery" in reasons:
        pair = last["execution"].get("pair") or {}
        if (
            trusted
            and pair.get("f_hash") == e["start_state_hash"]
            and pair.get("B", {}).get("task_success") is False
            and pair.get("R", {}).get("stage_goal_met") is False
        ):
            e.update(rewind_to_turn=last["turn"] + 1, anchor_state_hash=_stop(last))
            return "resample_tail", "continue_recovery"
        e.update(rewind_to_turn=decisions[0]["turn"], anchor_state_hash=e["start_state_hash"])
        return "resample_tail", "rebuild_recovery_pair" if trusted else "rewind_to_fault"
    if trusted:
        e.update(resume_from_turn=last["turn"] + 1, anchor_state_hash=_stop(last))
        if _status(last) == "ok":
            exhausted = max_turns is None or len(decisions) >= max_turns
            return "continue_correction", "budget_exhausted" if exhausted else "early_stop"
        return "continue_correction", "feedback_correction"
    # A chain of controller errors is not a reusable prefix, even if one step advanced.
    prefix = []
    for r in decisions[:-1]:
        if r.get("error"):
            break
        if (
            _status(r) in ("ok", "partial", "stalled")
            and not _changed(r)
            and any(s.get("advanced") for s in _steps(r))
        ):
            prefix.append(r)
    if prefix:
        anchor = prefix[-1]
        e.update(rewind_to_turn=anchor["turn"] + 1, anchor_state_hash=_stop(anchor))
        return "resample_tail", "execution_error" if error else "unsafe_stop"
    e.update(rewind_to_turn=decisions[0]["turn"], anchor_state_hash=e["start_state_hash"])
    if e["start"] == "failure_recovery":
        return "resample_tail", "rewind_to_fault"
    return "offline_dynamics", "restart_only"


def classify_episode(rows, collection_id, *, pair_id=None, max_turns=None):
    """Project one complete episode. Legacy ledgers may lack a recorded turn limit."""
    first, last = rows[0], rows[-1]
    decisions = [r for r in rows if not r.get("injected_fault")]
    env = first.get("env_id", "trossen_bimanual")
    tags = None
    for r in rows:
        validate_capability_tags(r, allow_missing=True)
        if "capability_tags" in r:
            current = {k: r[k] for k in TAG_FIELDS}
            if tags and current != tags:
                raise ValueError("Inconsistent episode tags")
            tags = current
    tags = tags or derive_episode_tags(first, rows, env_id=env)
    tid = f"{collection_id}/{first['episode_id']}"
    layout, start = first.get("layout_hash"), first.get("start_state_hash")
    identity = (IDENTITY_VERSION, env, first["scenario"], layout, start)
    valid_id = _digest(layout) and _digest(start)
    gate = last.get("eligibility") or {}
    execution = last.get("execution") or {}
    valid = (
        type(gate.get("accepted")) is bool
        and type(execution.get("task_success")) is bool
        and valid_id
        and _consistent(rows)
        and all(
            row["turn"] == first["turn"] + i and row["episode_id"] == first["episode_id"]
            for i, row in enumerate(rows)
        )
        and all(
            r.get("split_group_id", layout) == r.get("layout_hash") == layout
            and r.get("start_state_hash") == start
            for r in rows
        )
    )
    reasons = gate.get("reasons", [])
    flags = ["prediction_deviation"] if "prediction_deviation" in reasons else []
    if not valid:
        flags.append("invalid_evidence")
    changed = any(_changed(r) for r in decisions)
    if changed:
        flags.append("state_changed_without_advance")
    recovery = first["start"] == "failure_recovery"
    tier = "singleton"
    pair = execution.get("pair")
    if recovery and pair:
        from .validation.generate import paired_success

        if paired_success(pair) and pair["f_hash"] == start and pair["C"]["mode"] == "paired_recovery":
            tier = "paired_intervention"
    branch = first.get("branch_kind", "paired_recovery_branch" if recovery else "primary_rollout")
    if branch not in BRANCHES:
        raise ValueError("Unknown branch kind")
    usable = [
        (r["turn"], i)
        for r in decisions
        for i, s in enumerate(_steps(r), 1)
        if s.get("advanced") and s.get("completed") and s.get("measured_outcome") is not None
    ]
    if not valid:
        usable = []
    fast = sorted({t for t, _ in usable})
    complete = [
        r["turn"]
        for r in decisions
        if valid
        and _complete(r)
        and r.get("teacher_reply")
        and (r.get("prediction_metrics") or {}).get("tolerant_match", True)
    ]
    e = dict(
        **tags,
        collection_id=collection_id,
        episode_id=first["episode_id"],
        trajectory_id=tid,
        env_id=env,
        scenario=first["scenario"],
        seed=first.get("seed"),
        start=first["start"],
        trajectory_group_id=sha256_hex(canonical_json(identity if valid_id else (*identity, tid))),
        layout_hash=layout,
        split_group_id=layout or tid,
        start_state_hash=start,
        pair_id=pair_id or first.get("pair_id"),
        branch_kind=branch,
        counterfactual_tier=tier,
        **{k: first.get(k) for k in ("fork_parent_id", "fork_turn", "fork_step", "fork_state_hash")},
        request_mode=decisions[0].get("request_mode"),
        task_success=execution.get("task_success") is True,
        accepted=gate.get("accepted") is True,
        reasons=reasons,
        review_flags=flags,
        group_rank=None,
        relative_step_cost=None,
        state_changed_without_advance=changed,
        usable_executed_steps=len(usable),
        usable_turns={
            "complete_cot_candidates": complete,
            "fast_measured_ready": fast,
            "trim_candidates": [],
        },
        resume_from_turn=None,
        rewind_to_turn=None,
        anchor_state_hash=None,
        **_metrics(rows, decisions),
    )
    if e["accepted"] and not e["task_success"]:
        raise ValueError("Accepted physical failure")
    e["path_style"] = _style(e)
    e["disposition"], e["subtag"] = _route(e, decisions, valid, max_turns or first.get("max_turns"))
    cutoff = e["rewind_to_turn"] or e["resume_from_turn"]
    blocked = bool(
        cutoff
        and (
            (cutoff > last["turn"] and "prediction_deviation" in reasons)
            or any(
                (r.get("prediction_metrics") or {}).get("tolerant_match") is False
                for r in decisions
                if r["turn"] < cutoff
            )
        )
    )
    e.update(
        strict_prefix_blocked=blocked, strict_action="restart_from_original_start" if blocked else None
    )
    e["effective_split_group_id"] = e["split_group_id"]
    e["usage_tags"] = _usage(e, False)
    return e


def _usage(e, multi):
    success = e["task_success"]
    paired = e["counterfactual_tier"] == "paired_intervention"
    return [
        name
        for name, enabled in (
            ("strict_sft", e["accepted"]),
            ("salvage_review_candidate", e["disposition"] == "direct_salvage"),
            ("fast_measured_ready", e["usable_executed_steps"] > 0),
            ("offline_dynamics", e["disposition"] != "review_required"),
            ("counterfactual_positive", success and (multi or paired)),
            ("counterfactual_negative", not success and multi),
            ("recovery_demonstration", e["path_style"] == "trial_error_recovery"),
            ("preference_candidate", multi or paired),
            ("process_reward_candidate", bool(e["executed_steps"])),
        )
        if enabled
    ]


def _fork_tier(child, parent, points):
    tier = child["counterfactual_tier"]
    state = child["fork_state_hash"]
    location = child["fork_turn"], child["fork_step"]
    if (
        tier == "paired_intervention"
        or not _digest(state)
        or points.get((parent["trajectory_id"], *location)) != state
    ):
        return tier
    if child["start_state_hash"] == state:
        return "verified_fork"

    def prefix(owner):
        return {
            (turn, step): value
            for (key, turn, step), value in points.items()
            if key == owner["trajectory_id"] and (turn, step) <= location
        }

    if child["trajectory_group_id"] == parent["trajectory_group_id"] and prefix(child) == prefix(parent):
        return "same_prefix"
    return tier


def group_episodes(episodes, *, fork_points=None):
    """Close all split edges globally. Rethinks use their immutable original ID."""
    records = {e["trajectory_id"]: dict(e) for e in episodes}
    if len(records) != len(episodes):
        raise ValueError("Duplicate trajectory ID")
    parents = {tid: tid for tid in records}

    def root(tid):
        while tid != parents[tid]:
            parents[tid] = parents[parents[tid]]
            tid = parents[tid]
        return tid

    def join(a, b):
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    groups = defaultdict(list)
    edges = {}
    for tid, e in records.items():
        groups[e["trajectory_group_id"]].append(e)
        for field in ("split_group_id", "trajectory_group_id", "pair_id"):
            if e[field]:
                join(tid, edges.setdefault((field, e[field]), tid))
        parent = e["fork_parent_id"]
        if parent:
            join(tid, edges.setdefault(("parent", parent), tid))
            if parent in records:
                join(tid, parent)
                e["counterfactual_tier"] = _fork_tier(e, records[parent], fork_points or {})
    layouts = defaultdict(set)
    for tid, e in records.items():
        layouts[root(tid)].add(e["split_group_id"])
    components = {k: min(v) for k, v in layouts.items()}
    for tid, e in records.items():
        e["effective_split_group_id"] = components[root(tid)]
    for group in groups.values():
        costs = sorted(e["executed_steps"] for e in group if _comparable(e))
        for e in group:
            e["group_rank"] = e["relative_step_cost"] = None
            if len(costs) > 1 and _comparable(e):
                e["group_rank"] = 1 + costs.index(e["executed_steps"])
                e["relative_step_cost"] = round(e["executed_steps"] / costs[0], 6)
            if e["counterfactual_tier"] in ("singleton", "same_origin"):
                e["counterfactual_tier"] = "same_origin" if len(group) > 1 else "singleton"
            e["usage_tags"] = _usage(e, len(group) > 1)
    return list(records.values())


def _comparable(e):
    return e["task_success"] and e["path_style"] != "undetermined_path" and e["executed_steps"] > 0


def trajectory_groups(episodes):
    groups = defaultdict(list)
    for e in episodes:
        groups[e["trajectory_group_id"]].append(e)
    for gid, group in sorted(groups.items()):
        successes = sum(e["task_success"] for e in group)
        yield {
            "trajectory_group_id": gid,
            "trajectory_ids": sorted(e["trajectory_id"] for e in group),
            "size": len(group),
            "physical_successes": successes,
            "mixed": 0 < successes < len(group),
            "multiple_successes": sum(map(_comparable, group)) >= 2,
        }


def summarize(episodes):
    groups = list(trajectory_groups(episodes))
    counts = Counter(e["disposition"] for e in episodes)
    styles = Counter(e["path_style"] for e in episodes)
    successes = sum(e["task_success"] for e in episodes)
    checks = {
        "exhaustive": sum(counts[p] for p in POOLS) == len(episodes),
        "success_pools": counts["accepted_sft"] + counts["direct_salvage"] == successes,
        "success_styles": sum(styles[s] for s in STYLES) == successes,
    }
    if not all(checks.values()):
        raise ValueError("Non-conserving pool index")
    return {
        "trajectories": len(episodes),
        "physical_successes": successes,
        "origin_groups": len(groups),
        "multi_groups": sum(g["size"] > 1 for g in groups),
        "mixed_groups": sum(g["mixed"] for g in groups),
        "multi_success_groups": sum(g["multiple_successes"] for g in groups),
        "paired_interventions": sum(e["counterfactual_tier"] == "paired_intervention" for e in episodes),
        "pools": {p: counts[p] for p in POOLS},
        "path_styles": {s: styles[s] for s in STYLES},
        "subtags": dict(Counter(e["subtag"] for e in episodes if e["subtag"])),
        "strict_prefix_blocked": sum(e["strict_prefix_blocked"] for e in episodes),
        "usable_turns": {
            k: sum(len(e["usable_turns"][k]) for e in episodes)
            for k in ("complete_cot_candidates", "fast_measured_ready", "trim_candidates")
        },
        "usable_executed_steps": sum(e["usable_executed_steps"] for e in episodes),
        "conservation": checks,
    }
