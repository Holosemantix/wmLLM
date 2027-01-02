"""Offline, deterministic sidecars for immutable Sim-CoT collections."""

import json
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path

from wmllm.paths import ROOT

from ..core.codec import canonical_json, file_sha256, iter_jsonl, sha256_hex
from ..trajectory_pools import (
    CLASSIFIER_VERSION,
    IDENTITY_VERSION,
    POOLS,
    SCHEMA_VERSION,
    classify_episode,
    group_episodes,
    merge_reviews,
    summarize,
    trajectory_groups,
)

V1 = "sim_cot_v1_10k_20261231"
SNAPSHOT = "sealed_20270101"
# Never enumerate runs or consult a live production status file.
SEALED = {
    "pilot_v3": ("sim_distill_pilot_v3_20261230/pilot", 9),
    "pilot_supp": ("sim_distill_pilot_supp_20261230/pilot_supp", 2),
    "batch1": ("sim_generate_batch1_20261230/batch1", 60),
    "batch2_complete": ("sim_generate_batch2_300_20261231/batch2_complete", 300),
    **{
        name: (f"{V1}/runs/{name}", count)
        for name, count in (
            ("shard_01_trossen", 400),
            ("shard_02_libero", 400),
            ("shard_03_inspatio", 128),
            ("shard_04_robotwin", 418),
            ("shard_05_trossen", 400),
            ("shard_06_libero", 400),
            ("shard_07_inspatio", 128),
            ("shard_08_robotwin", 418),
            ("shard_09_trossen", 400),
        )
    },
}
REVISIONS = {
    "sim_generate_batch1_20261230/batch1_aligned": "batch1",
    "sim_generate_batch1_20261230/batch1_visual_recovery": "batch1",
    f"{V1}/rethink_recovery/shard_02_libero": "shard_02_libero",
    f"{V1}/rethink_recovery/shard_04_robotwin": "shard_04_robotwin",
}
VERSION = {
    "schema_version": SCHEMA_VERSION,
    "classifier_version": CLASSIFIER_VERSION,
    "identity_version": IDENTITY_VERSION,
}


def mirror_pairs(work):
    pairs = {}
    path = ROOT / "configs/data/cot/recipes/generate_batch2_300_pairs.json"
    if path.exists():
        for i, pair in enumerate(json.loads(path.read_bytes())):
            for seed in pair["seeds"]:
                pairs[(pair["scenario"], seed)] = f"batch2:{i}"
    bank = work / V1 / "problem_bank_10k.jsonl"
    if bank.exists():
        for job in iter_jsonl(bank):
            if job.get("mirror"):
                pairs[(job["shard"], job["id"])] = f"v1:{job['mirror']['pair_id']}"
    return pairs


def _binding(source):
    return {
        "source_manifest_sha256": file_sha256(source / "manifest.json"),
        "source_turns_sha256": file_sha256(source / "turns.jsonl"),
    }


def _revision(source, original, binding):
    path = source / "revision_manifest.json"
    manifest = json.loads(path.read_bytes())
    ledger = source / "reasoning_revisions.jsonl"
    if (
        Path(manifest["source"]).resolve() != original.resolve()
        or not manifest["complete"]
        or any(manifest[k] != binding[k] for k in ("source_manifest_sha256", "source_turns_sha256"))
        or manifest["revisions_sha256"] != file_sha256(ledger)
    ):
        raise ValueError(f"Revision fingerprint mismatch: {source}")
    turns = defaultdict(list)
    for r in iter_jsonl(ledger):
        turns[r["episode_id"]].append(r["turn"])
    if sum(map(len, turns.values())) != manifest["supervised_turns"]:
        raise ValueError("Incomplete revision")
    return {
        "revision_manifest_sha256": file_sha256(path),
        "revisions_sha256": manifest["revisions_sha256"],
        "revised_turns": dict(turns),
    }


def index_rows(rows, collection_id, pairs, points, settings):
    items = []
    limits = {j["id"]: j.get("max_turns", settings.get("max_turns")) for j in settings.get("jobs", [])}
    for episode, group in groupby(rows, key=lambda r: r["episode_id"]):
        turns = list(group)
        first = turns[0]
        pair = pairs.get(
            (collection_id, episode), pairs.get(f"{collection_id}/{episode}", pairs.get(episode))
        )
        if collection_id == "batch2_complete" and first["start"] == "autonomous":
            pair = pair or pairs.get((first["scenario"], first["seed"]))
        item = classify_episode(turns, collection_id, pair_id=pair, max_turns=limits.get(episode))
        for row in turns:
            for i, step in enumerate(row.get("execution", {}).get("step_records", []), 1):
                points[item["trajectory_id"], row["turn"], i] = step.get("end_state_hash")
        items.append(item)
    return items


def _bytes(value):
    return (canonical_json(value) + "\n").encode()


def _jsonl(values):
    return b"".join(map(_bytes, values))


def _bundle(items, binding, summary, views):
    data = _jsonl(items)
    manifest = dict(**VERSION, **binding, episode_count=len(items), index_sha256=sha256_hex(data))
    return {
        "episodes.jsonl": data,
        "summary.json": _bytes(summary),
        **views,
        "manifest.json": _bytes(manifest),
    }


def _local(items, binding, points):
    items = group_episodes(items, fork_points=points)
    keys = ("trajectory_id", "episode_id", "trajectory_group_id", "disposition", "subtag", "review_flags")
    views = {
        f"by_pool/{pool}.jsonl": _jsonl({k: e[k] for k in keys} for e in items if e["disposition"] == pool)
        for pool in POOLS
    }
    return _bundle(items, binding, summarize(items), views)


def _publish(dest, files, apply):
    if dest.resolve() != dest.absolute():
        raise ValueError(f"Refusing redirected output: {dest}")
    # Shared filesystems may forbid directory renames. Create exclusively,
    # publish the manifest last and resume only byte-identical partial writes.
    missing = []
    for name, data in files.items():
        target = dest / name
        if target.resolve() != target.absolute() or (target.exists() and target.read_bytes() != data):
            raise ValueError(f"Conflicting sidecar: {target}")
        if not target.exists():
            missing.append((target, data))
    if apply:
        for target, data in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)


def export_episode_pools(rows, dest, *, source, pair_map=None):
    source = Path(source).resolve()
    path = source / "revision_manifest.json"
    original = Path(json.loads(path.read_bytes())["source"]) if path.exists() else source
    binding = _binding(original)
    if path.exists():
        binding.update(_revision(source, original, binding))
    collection = next((k for k, (suffix, _) in SEALED.items() if original.match(suffix)), original.name)
    points = {}
    settings = json.loads((original / "manifest.json").read_bytes()).get("settings", {})
    items = index_rows(
        rows, collection, mirror_pairs(ROOT / "work") if pair_map is None else pair_map, points, settings
    )
    _publish(Path(dest).absolute() / "pools", _local(items, binding, points), True)


def _comparisons(items, groups):
    for g in groups:
        for a, b in combinations(g["trajectory_ids"], 2):
            yield {
                "kind": "same_origin",
                "trajectory_group_id": g["trajectory_group_id"],
                "trajectory_ids": [a, b],
            }
    for e in items:
        if e["counterfactual_tier"] == "paired_intervention":
            yield {
                "kind": "paired_intervention",
                "trajectory_id": e["trajectory_id"],
                "fault_hash": e["start_state_hash"],
                "branches": ["F→B", "F→R→C"],
            }


def _global(items, sources, revisions):
    summary = summarize(items)
    shards = [e for e in items if e["collection_id"].startswith("shard_")]
    summary["breakdown"] = {
        "v01": summarize([e for e in items if e["collection_id"] in ("pilot_v3", "pilot_supp", "batch1")]),
        "v02": summarize([e for e in items if e["collection_id"] == "batch2_complete"]),
        **{
            env: summarize([e for e in shards if e["env_id"] == env])
            for env in sorted({e["env_id"] for e in shards})
        },
        "v10": summarize(shards),
    }
    groups = list(trajectory_groups(items))
    splits = {e["split_group_id"]: e["effective_split_group_id"] for e in items}
    views = {
        "trajectory_groups.jsonl": _jsonl(groups),
        "comparisons.jsonl": _jsonl(_comparisons(items, groups)),
        "split_groups.jsonl": _jsonl(
            {"split_group_id": k, "effective_split_group_id": v} for k, v in sorted(splits.items())
        ),
    }
    return _bundle(items, {"sources": sources, "revisions": revisions}, summary, views)


def backfill_sealed(work, *, apply=False, pair_map=None):
    work = Path(work).resolve()
    pairs = mirror_pairs(work) if pair_map is None else pair_map
    points, sources, revisions, outputs = {}, {}, {}, {}
    all_items = []
    for collection, (relative, count) in SEALED.items():
        path = work / relative
        binding = _binding(path)
        settings = json.loads((path / "manifest.json").read_bytes())["settings"]
        items = index_rows(iter_jsonl(path / "turns.jsonl"), collection, pairs, points, settings)
        jobs = settings["jobs"]
        if len(items) != count or [e["episode_id"] for e in items] != [j["id"] for j in jobs]:
            raise ValueError(f"Unexpected sealed collection: {path}")
        sources[collection] = dict(path=relative, episode_count=count, **binding)
        outputs[path / "pools"] = _local(items, binding, points)
        revision_links = defaultdict(list)
        for name, owner in REVISIONS.items():
            if owner != collection:
                continue
            revision = _revision(work / name, path, binding)
            if revision["revised_turns"].keys() - {e["episode_id"] for e in items}:
                raise ValueError("Unknown revision episode")
            revisions[name] = dict(collection_id=collection, **revision)
            outputs[work / name / "pools"] = _local(items, {**binding, **revision}, points)
            for e in items:
                if e["episode_id"] in revision["revised_turns"]:
                    revision_links[e["episode_id"]].append(name)
        for e in items:
            if e["episode_id"] in revision_links:
                e["revisions"] = revision_links[e["episode_id"]]
        all_items.extend(items)
    root = work / "sim_cot_derived"
    items = group_episodes(all_items, fork_points=points)
    files = _global(items, sources, revisions)
    outputs[root / "indexes" / SNAPSHOT] = files
    for dest, bundle in outputs.items():
        _publish(dest, bundle, False)
    if apply:
        for dest, bundle in outputs.items():
            _publish(dest, bundle, True)
        for name in ("reviews", "salvage", "continue", "resample_tail", "counterfactual_groups"):
            (root / name).mkdir(exist_ok=True)
    return json.loads(files["summary.json"])


def review_snapshot(work, record=None, *, apply=False):
    """Validate all previous decisions under the same lock as the optional append."""
    import fcntl

    root = Path(work).resolve() / "sim_cot_derived"
    index = root / "indexes" / SNAPSHOT
    episodes = index / "episodes.jsonl"
    digest = file_sha256(episodes)
    if digest != json.loads((index / "manifest.json").read_bytes())["index_sha256"]:
        raise ValueError("Snapshot digest mismatch")
    path = root / "reviews" / (SNAPSHOT + ".jsonl")
    if path.resolve() != path:
        raise ValueError("Redirected review ledger")
    with (index / "manifest.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = list(iter_jsonl(path)) if path.exists() else []
        if record is not None:
            records.append(record)
        merged = merge_reviews(iter_jsonl(episodes), records, index_sha256=digest)
        if apply and record is not None:
            with path.open("ab") as stream:
                stream.write(_bytes(record))
    return merged
