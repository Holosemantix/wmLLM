"""Offline metadata and visual SFT migrations for frozen Sim-CoT collections."""

import json
from itertools import groupby

from .audit.generate import capability_tag_counts
from .capabilities import (
    TAG_FIELDS,
    derive_episode_tags,
    derive_static_tags,
    validate_capability_tags,
)
from .core.codec import file_sha256, iter_jsonl, sha256_hex


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _jsonl(rows):
    return b"".join((json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode() for r in rows)


def _attach(record, tags):
    validate_capability_tags(record, allow_missing=True)
    if "capability_tags" in record:
        if any(record[k] != tags[k] for k in TAG_FIELDS):
            raise ValueError("Existing capability tags disagree with the source")
        return False
    record.update(tags)
    return True


def _views(source, rows, updates):
    selected = [r for r in rows if r["supervision"]["loss"]]
    for name in ("sft_cot.jsonl", "fast_measured_rollout.jsonl"):
        path = source / "candidates" / name
        samples = list(iter_jsonl(path))
        changed = False
        for sample, row in zip(samples, selected, strict=True):
            if any(sample[k] != row[k] for k in ("episode_id", "turn", "split_group_id")):
                raise ValueError(f"Candidate order or layout mismatch: {path}")
            # Preserve even historical transport and revised reasoning byte-for-byte.
            eligibility = sample.pop("eligibility")
            changed |= _attach(sample, {k: row[k] for k in TAG_FIELDS})
            sample["eligibility"] = eligibility
        if changed:
            updates[path] = _jsonl(samples)
    path = source / "summary.json"
    summary = json.loads(path.read_bytes())
    dist = summary["distribution_summary"]
    counts = capability_tag_counts(rows)
    for scope, expected in (
        ("all_episodes", dist["trajectories"]),
        ("accepted_episodes", dist["accepted"]),
        ("supervised_turns", sum(dist["supervised_turns"].values())),
    ):
        if sum(counts[scope]["primary_task"].values()) != expected:
            raise ValueError(f"Ledger and summary disagree: {source}/{scope}")
    if summary.get("capability_tag_counts") != counts:
        summary["capability_tag_counts"] = counts
        updates[path] = _json(summary)


def migrate_collection(source, updates, *, recipe=None):
    path = source / "manifest.json"
    manifest = json.loads(path.read_bytes())
    settings = manifest["settings"]
    jobs = settings["jobs"]
    env = settings.get("env_id", "trossen_bimanual")
    changed = False
    if recipe is not None:
        (step,) = json.loads(recipe.read_bytes())["steps"]
        if any(settings.get(k) != v for k, v in step.items() if k not in ("op", "id", "jobs")):
            raise ValueError("Shard settings mismatch")
        for job, target in zip(jobs, step["jobs"], strict=True):
            validate_capability_tags(target)
            changed |= _attach(job, {k: target[k] for k in TAG_FIELDS})
            if job != target:
                raise ValueError("Shard job mismatch")
    else:
        for job in jobs:
            changed |= _attach(job, derive_static_tags(job, env_id=env))
    if changed:
        updates[path] = _json(manifest)

    path = source / "turns.jsonl"
    rows = list(iter_jsonl(path))
    changed = False
    groups = groupby(rows, key=lambda r: r["episode_id"])
    for job, (episode, group) in zip(jobs, groups, strict=True):
        turns = list(group)
        if episode != job["id"] or any(
            row[k] != job[k] for row in turns for k in ("scenario", "seed", "start")
        ):
            raise ValueError(f"Job and ledger disagree: {episode}")
        tags = derive_episode_tags(job, turns, env_id=env)
        for row in turns:
            changed |= _attach(row, tags)
    if changed:
        updates[path] = _jsonl(rows)
    _views(source, rows, updates)
    return rows


def migrate_revision(source, original, rows, updates):
    path = source / "revision_manifest.json"
    manifest = json.loads(path.read_bytes())
    if (
        manifest["source"] != str(original.resolve())
        or not manifest["complete"]
        or manifest["revisions_sha256"] != file_sha256(source / "reasoning_revisions.jsonl")
    ):
        raise ValueError("Unexpected revision source or ledger")
    for name, key in (
        ("manifest.json", "source_manifest_sha256"),
        ("turns.jsonl", "source_turns_sha256"),
    ):
        target = original / name
        if manifest[key] != file_sha256(target):
            raise ValueError("Revision source fingerprint mismatch")
        if target in updates:
            manifest[key] = sha256_hex(updates[target])
            updates[path] = _json(manifest)
    _views(source, rows, updates)


# This is a closed migration set. Never discover production runs by glob or status.
COMPLETED = (
    "sim_distill_pilot_v3_20261230/pilot",
    "sim_distill_pilot_supp_20261230/pilot_supp",
    "sim_generate_batch1_20261230/batch1",
    "sim_generate_batch1_20261230/batch1_aligned",
    "sim_generate_batch2_300_20261231/batch2_complete",
    "sim_cot_v1_10k_20261231/runs/shard_01_trossen",
    "sim_cot_v1_10k_20261231/runs/shard_02_libero",
    "sim_cot_v1_10k_20261231/runs/shard_03_inspatio",
    "sim_cot_v1_10k_20261231/runs/shard_04_robotwin",
)


def _interactions(source, updates):
    from .audit.generate import (
        interaction_summary,
        multiturn_views,
        verified_rows,
        verify_candidate_images,
    )
    from .sft_assembly import interaction
    from .validation.generate import LEGACY, manifest_version

    # Original distill pilots predate counterfactual branch A. Preserve their
    # recorded verdicts without invoking a simulator to recreate the branch.
    manifest = source / "manifest.json"
    summary = json.loads((source / "summary.json").read_bytes())
    count = sum(summary["distribution_summary"]["supervised_turns"].values())
    # No examples are reconstructed for an empty frozen run. Verify both
    # empty views against its loss masks even if the live protocol has evolved.
    if count == 0:
        rows = list(iter_jsonl(source / "turns.jsonl"))
        if any(row["supervision"]["loss"] for row in rows):
            raise ValueError("Nonempty supervision in empty collection")
    elif manifest.exists() and manifest_version(json.loads(manifest.read_bytes())) == LEGACY:
        rows = list(iter_jsonl(source / "turns.jsonl"))
        for row in rows:
            row["reasoning_version"] = LEGACY
        verify_candidate_images(source, rows)
    else:
        rows = verified_rows(source)
    candidates = source / "candidates"
    selected = [r for r in rows if r["supervision"]["loss"]]
    for name in ("sft_cot.jsonl", "fast_measured_rollout.jsonl"):
        path = candidates / name
        samples = list(iter_jsonl(path))
        if _jsonl(samples) != path.read_bytes():
            raise ValueError(f"Cannot preserve original serialization: {path}")
        for sample, row in zip(samples, selected, strict=True):
            if sample["split_group_id"] != row["layout_hash"] or sample["eligibility"] != row["eligibility"]:
                raise ValueError(f"Candidate provenance mismatch: {path}")
            if (
                name == "sft_cot.jsonl"
                and sample["messages"][-1]["content"] != row["teacher_reply"]["raw_text"]
            ):
                raise ValueError(f"Different target text: {path}")
            sample.update(interaction([row["turn"]]))
        updates[path] = _jsonl(samples)

    def emit(name, data):
        path = candidates / name
        if not path.exists():
            updates[path] = data
        elif path.read_bytes() != data:
            raise ValueError(f"Image digest mismatch: {path}")

    multi = list(multiturn_views(rows, emit))
    updates[candidates / "sft_cot_multiturn.jsonl"] = _jsonl(multi)
    path = source / "summary.json"
    if count != len(selected):
        raise ValueError(f"Supervision count mismatch: {path}")
    summary["interaction_summary"] = interaction_summary(rows, multi)
    updates[path] = _json(summary)
    return summary["interaction_summary"]


def backfill_interactions(work, *, apply=False):
    """Preflight all nine immutable inputs before publishing any derived views."""
    from .core.codec import write_if_changed

    updates = {}
    for name in COMPLETED:
        counts = _interactions(work / name, updates)
        print(name, json.dumps(counts), flush=True)
    if apply:
        for path, data in updates.items():
            write_if_changed(path, data)


def backfill_trajectory_pools(work, *, apply=False):
    """Independent, additive migration. Never invoke the candidate migrations."""
    from .audit.trajectory_pools import backfill_sealed

    return backfill_sealed(work, apply=apply)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Backfill the nine completed visual SFT collections offline")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--apply", action="store_true", help="Publish after preflight (default dry run)")
    args = parser.parse_args()
    backfill_interactions(args.work, apply=args.apply)
