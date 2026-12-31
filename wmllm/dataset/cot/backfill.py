"""Metadata-only migration of the frozen Sim-CoT collections and their SFT views."""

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
