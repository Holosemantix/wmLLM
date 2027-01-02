"""Lossless Sim-CoT routing, provenance, global splits and offline publication."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.cot.run_v1_10k_production import completed
from wmllm.dataset.cot.audit import generate
from wmllm.dataset.cot.audit import trajectory_pools as audit
from wmllm.dataset.cot.core.codec import file_sha256, iter_jsonl
from wmllm.dataset.cot.sft_assembly import CoTSFTDataset
from wmllm.dataset.cot.trajectory_pools import (
    POOLS,
    ReviewDecision,
    classify_episode,
    group_episodes,
    merge_reviews,
    summarize,
)


def h(i):
    return f"{i:064x}"


def turn(n=1, *, status="ok", success=False, steps=1, reject=False, reasons=(), error=None):
    records = []
    start = n - 1
    for i in range(steps + int(reject)):
        advanced = i < steps
        end = start + int(advanced)
        records.append(
            {
                "before_state": {"arm": {"x": start, "y": 0, "z": 0}},
                "after_state": {"arm": {"x": end, "y": 0, "z": 0}},
                "start_state_hash": h(start),
                "end_state_hash": h(end),
                "physics_ticks": int(advanced) * 20,
                "advanced": advanced,
                "completed": advanced,
                "measured_outcome": {},
                "action": {"gripper": {"width": 3.8}},
            }
        )
        start = end
    accepted = success and not reasons
    return {
        "episode_id": "test",
        "turn": n,
        "start": "autonomous",
        "scenario": "dual_bin_sort",
        "seed": 42,
        "layout_hash": h(21),
        "start_state_hash": h(0),
        "request_mode": "actions",
        "observation": {"state_hash": h(n - 1)},
        "stop_observation": {"state_hash": h(start)},
        "teacher_reply": {"raw_text": "move"},
        "messages": [{"content": "move"}],
        "error": error,
        "execution": {
            "task_success": success,
            "step_records": records,
            "feedback": {"status": status, "skipped_steps": int(reject)},
        },
        "eligibility": {"accepted": accepted, "reasons": list(reasons)},
        "supervision": {"loss": accepted},
    }


def test_injected_fault_and_legacy_tags_never_change_messages():
    fault = turn(0, status="stalled", steps=0, reject=True)
    fault.update(start="feedback_self_correction", injected_fault=True)
    fault["execution"]["step_records"][0].update(start_state_hash=h(0), end_state_hash=h(0))
    rows = [fault, turn(success=True)]
    before = deepcopy(rows)
    e = classify_episode(rows, "pilot")
    assert e["disposition"] == "accepted_sft" and e["path_style"] == "trial_error_recovery"
    assert (e["decision_turns"], e["abnormal_receipts"], e["recovery_events"]) == (1, 0, 1)
    assert e["usable_turns"]["complete_cot_candidates"] == [1]
    assert e["capability_tags"] and rows == before and "messages" not in e
    rows[1]["capability_tags"] = ["invalid"]
    with pytest.raises(ValueError, match="capability"):
        classify_episode(rows, "pilot")


def test_salvage_boundaries():
    predicted = turn(success=True, reasons=["prediction_deviation"])
    predicted["prediction_metrics"] = {"tolerant_match": False}
    e = classify_episode([predicted], "a")
    assert (e["disposition"], e["subtag"]) == ("direct_salvage", "pred_deviation_only")
    assert e["usable_turns"]["complete_cot_candidates"] == []
    assert e["usable_turns"]["fast_measured_ready"] == [1]
    row = turn(success=True, status="error", steps=2, reject=True, reasons=["no_complete_final_turn"])
    e = classify_episode([row], "a")
    assert e["path_style"] == "undetermined_path" and e["subtag"] == "goal_reached_mid_chunk"
    assert {"release_verification_required", "goal_check_suspect", "unexecuted_suffix"} <= set(
        e["review_flags"]
    )
    assert e["usable_turns"]["trim_candidates"] == [1] and e["usable_executed_steps"] == 2
    for key, value in (("advanced", True), ("physics_ticks", 1), ("end_state_hash", h(5))):
        modified = deepcopy(row)
        modified["execution"]["step_records"][-1][key] = value
        result = classify_episode([modified], "a")
        assert result["subtag"] == "success_with_partial_step"
        assert result["usable_turns"]["trim_candidates"] == []


@pytest.mark.parametrize("status", ["ok", "stalled", "partial"])
def test_continuation_and_strict_restart(status):
    rows = [turn(), turn(2, status=status, reasons=["prediction_deviation", "task_failed"])]
    rows[0]["prediction_metrics"] = {"tolerant_match": False}
    e = classify_episode(rows, "a")
    assert e["disposition"] == "continue_correction"
    assert e["subtag"] == ("budget_exhausted" if status == "ok" else "feedback_correction")
    assert e["resume_from_turn"] == 3 and e["anchor_state_hash"] == h(2)
    assert e["strict_prefix_blocked"] and e["strict_action"] == "restart_from_original_start"
    assert e["path_style"] is None


def test_zero_motion_and_unsafe_stops():
    rejected = turn(status="error", steps=0, reject=True)
    assert classify_episode([rejected], "a")["subtag"] == "zero_motion"
    rejected["observation"] = {}
    assert classify_episode([rejected], "a")["disposition"] == "review_required"
    bad = turn(2, status="partial", steps=0, reject=True)
    bad["execution"]["step_records"][-1]["end_state_hash"] = bad["stop_observation"]["state_hash"] = h(9)
    e = classify_episode([turn(), bad], "a")
    assert e["disposition"] == "resample_tail" and e["state_changed_without_advance"]
    assert e["rewind_to_turn"] == 2 and e["anchor_state_hash"] == h(1)
    first = turn(status="error", steps=2, reject=True)
    e = classify_episode([first], "a")
    assert e["rewind_to_turn"] == 1 and e["disposition"] == "offline_dynamics"
    assert e["executed_steps"] == 2 and e["physics_ticks"] == 40
    assert (
        classify_episode([turn(), turn(2, status="error", reject=True)], "a")["disposition"]
        == "resample_tail"
    )


@pytest.mark.parametrize("error", ["RpcProtocolError", "ValueError", "RuntimeError"])
def test_protocol_failure_with_and_without_prefix(error):
    assert classify_episode([turn(steps=0, error=error)], "a")["disposition"] == "review_required"
    e = classify_episode([turn(), turn(2, steps=0, error=error)], "a")
    assert e["disposition"] == "resample_tail" and e["rewind_to_turn"] == 2


def test_recovery_and_geometry():
    row = turn(reasons=["unverified_recovery"])
    row["start"] = "failure_recovery"
    assert classify_episode([row], "a")["subtag"] == "rebuild_recovery_pair"
    row["execution"]["pair"] = {
        "f_hash": h(0),
        "B": {"task_success": False},
        "R": {"stage_goal_met": False},
    }
    assert classify_episode([row], "a")["subtag"] == "continue_recovery"
    row["execution"]["feedback"]["status"] = "error"
    assert classify_episode([row], "a")["subtag"] == "rewind_to_fault"
    detour = turn(steps=2, success=True)
    a, b = detour["execution"]["step_records"]
    a["after_state"]["arm"]["x"] = b["before_state"]["arm"]["x"] = 10
    e = classify_episode([detour], "a")
    assert (e["travel_distance_cm"], e["net_displacement_cm"], e["backtrack_distance_cm"]) == (18, 2, 16)
    assert e["path_style"] == "exploratory_detour"
    assert classify_episode([turn(success=True)], "a")["path_style"] == "efficient_direct"


def test_group_ranking_and_split_transitive_closure(tmp_path):
    a = classify_episode([turn(success=True)], "a", pair_id="mirror")
    b = classify_episode([turn(success=True, steps=2)], "b")
    mirror = classify_episode([{**turn(), "layout_hash": h(22)}], "c", pair_id="mirror")
    child = classify_episode(
        [
            {
                **turn(),
                "layout_hash": h(23),
                "fork_parent_id": "c/test",
                "fork_turn": 1,
                "fork_step": 1,
                "fork_state_hash": h(0),
                "branch_kind": "continue_correction_branch",
            }
        ],
        "d",
    )
    assert group_episodes([a])[0]["group_rank"] is None
    assert group_episodes([a])[0]["relative_step_cost"] is None
    group = group_episodes([a, b, mirror, child], fork_points={("c/test", 1, 1): h(0)})
    assert group[-1]["counterfactual_tier"] == "verified_fork"
    assert group[0]["counterfactual_tier"] == "same_origin"
    assert [e["group_rank"] for e in group] == [1, 2, None, None]
    assert group[1]["relative_step_cost"] == 2
    assert summarize(group)["multi_success_groups"] == 1
    assert {e["effective_split_group_id"] for e in group} == {h(21)}
    mapping = {e["split_group_id"]: e["effective_split_group_id"] for e in group}
    path = tmp_path / "split_groups.jsonl"
    path.write_text(
        "".join(
            json.dumps({"split_group_id": k, "effective_split_group_id": v}) + "\n"
            for k, v in mapping.items()
        )
    )
    for src in (mapping, path, str(path)):
        sizes = [
            len(CoTSFTDataset(group, split_group_map=src, split=split, validation_ratio=0.5))
            for split in ("train", "validation")
        ]
        assert sorted(sizes) == [0, 4]
    with pytest.raises(ValueError, match="Missing effective"):
        CoTSFTDataset(group, split_group_map={}, split="train")


def test_snapshot_idempotence_and_reviews(tmp_path, monkeypatch):
    original = tmp_path / "batch1"
    rev = tmp_path / "aligned"
    original.mkdir()
    rev.mkdir()
    monkeypatch.setattr(audit, "SEALED", {"batch1": ("batch1", 1)})
    monkeypatch.setattr(audit, "REVISIONS", {"aligned": "batch1"})
    (original / "manifest.json").write_text(json.dumps({"settings": {"jobs": [{"id": "test"}]}}))
    (original / "turns.jsonl").write_text(json.dumps(turn(success=True)) + "\n")
    (rev / "reasoning_revisions.jsonl").write_text('{"episode_id":"test","turn":1}\n')
    manifest = {
        "source": str(original),
        "source_manifest_sha256": file_sha256(original / "manifest.json"),
        "source_turns_sha256": file_sha256(original / "turns.jsonl"),
        "complete": True,
        "supervised_turns": 1,
        "revisions_sha256": file_sha256(rev / "reasoning_revisions.jsonl"),
    }
    (rev / "revision_manifest.json").write_text(json.dumps(manifest))

    def snapshot():
        return {p: (file_sha256(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    expected = audit.backfill_sealed(tmp_path, pair_map={})
    assert before == snapshot() and expected["trajectories"] == 1
    assert audit.backfill_sealed(tmp_path, apply=True, pair_map={}) == expected
    after = snapshot()
    assert before.items() <= after.items()
    audit.backfill_sealed(tmp_path, apply=True, pair_map={})
    assert after == snapshot()
    root = tmp_path / "sim_cot_derived"
    index = root / "indexes" / audit.SNAPSHOT
    (item,) = iter_jsonl(index / "episodes.jsonl")
    assert item["revisions"] == ["aligned"]
    review = {
        "trajectory_id": "batch1/test",
        "reviewer": "QA",
        "reason": "checked frames",
        "decision": "offline_only",
        "reviewed_at": "2027-01-01T12:00:00Z",
        "index_sha256": file_sha256(index / "episodes.jsonl"),
    }
    assert audit.review_snapshot(tmp_path, review, apply=True)[0]["review"] == review
    review["decision"] = "approve_as_is"
    merged = audit.review_snapshot(tmp_path, review, apply=True)
    assert merged[0]["review"] == review and merged[0]["accepted"]
    assert len(list(iter_jsonl(root / "reviews" / (audit.SNAPSHOT + ".jsonl")))) == 2
    with pytest.raises(ValueError):
        merge_reviews([item], [review], index_sha256=h(0))
    with pytest.raises(ValueError):
        ReviewDecision(**{**review, "reviewer": " "})
    (rev / "reasoning_revisions.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        audit.backfill_sealed(tmp_path, apply=True, pair_map={})


def test_production_completion_independent_of_sidecar(tmp_path, monkeypatch):
    summary = {
        "batch": {"stage": "collect"},
        "billing": {"all": {"total_tokens": 5}},
        "distribution_summary": {"trajectories": 1, "accepted": 0},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    expected = completed(tmp_path, {"count": 1})
    assert expected["episodes"] == 1
    monkeypatch.setattr(generate, "_projection", lambda *_: ([], None))
    monkeypatch.setattr(generate, "_report", lambda *_: summary)

    def fail(*args, **kwargs):
        raise OSError("unavailable sidecar")

    monkeypatch.setattr(audit, "export_episode_pools", fail)
    assert generate.export(tmp_path, tmp_path) == summary
    assert completed(tmp_path, {"count": 1}) == expected
    (tmp_path / "pools").mkdir()
    assert completed(tmp_path, {"count": 1}) == expected


@pytest.mark.parametrize("shard", ["shard_03_inspatio", "shard_07_inspatio"])
def test_zero_accepted_collections(tmp_path, shard):
    original = tmp_path / shard
    original.mkdir()
    rows = [
        {**turn(), "episode_id": str(i), "layout_hash": h(i + 1), "start_state_hash": h(0)}
        for i in range(128)
    ]
    (original / "manifest.json").write_text("{}")
    (original / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    audit.export_episode_pools(rows, original, source=original, pair_map={})
    folder = original / "pools"
    assert len(list(iter_jsonl(folder / "episodes.jsonl"))) == 128
    assert not (folder / "by_pool/accepted_sft.jsonl").read_bytes()
    assert sum(len(list(iter_jsonl(folder / f"by_pool/{pool}.jsonl"))) for pool in POOLS) == 128
    real = Path("work") / audit.SEALED[shard][0] / "pools"
    if real.exists():
        actual = list(iter_jsonl(real / "episodes.jsonl"))
        assert len(actual) == 128 and all(not e["accepted"] for e in actual)


def test_same_prefix_requires_child_evidence():
    parent = classify_episode([turn()], "parent")
    child = classify_episode(
        [
            {
                **turn(),
                "fork_parent_id": "parent/test",
                "fork_turn": 1,
                "fork_step": 1,
                "fork_state_hash": h(1),
            }
        ],
        "child",
    )
    points = {("parent/test", 1, 1): h(1)}
    assert group_episodes([parent, child], fork_points=points)[1]["counterfactual_tier"] == "same_origin"
    points["child/test", 1, 1] = h(1)
    assert group_episodes([parent, child], fork_points=points)[1]["counterfactual_tier"] == "same_prefix"
    assert classify_episode([turn()], "early", max_turns=6)["subtag"] == "early_stop"


def test_global_ledger_consistency():
    index = Path("work/sim_cot_derived/indexes") / audit.SNAPSHOT
    if not index.exists():
        pytest.skip("Sealed private ledgers unavailable")
    manifest = json.loads((index / "manifest.json").read_bytes())
    assert len(manifest["sources"]) == 13 and len(manifest["revisions"]) == 4
    assert file_sha256(index / "episodes.jsonl") == manifest["index_sha256"]
    items = list(iter_jsonl(index / "episodes.jsonl"))
    assert len({r["trajectory_id"] for r in items}) == len(items) == 3463
    summary = summarize(items)
    assert summary["pools"] == dict(zip(POOLS, (751, 84, 1976, 572, 48, 32), strict=True))
    assert summary["paired_interventions"] == 110
    assert summary["multi_groups"] == 128 and not summary["mixed_groups"]
    assert all(r["group_rank"] is None for r in items)
    assert sum(r["pair_id"] is not None for r in items) == 340
    assert all(
        r["effective_split_group_id"] == v["effective_split_group_id"]
        for r, v in zip(items, group_episodes(items), strict=True)
    )
    sizes = []
    for split in ("train", "validation"):
        dataset = CoTSFTDataset(items, split=split, split_group_map=index / "split_groups.jsonl")
        sizes.append({r["effective_split_group_id"] for r in dataset.records})
    assert all(sizes) and sizes[0].isdisjoint(sizes[1])
