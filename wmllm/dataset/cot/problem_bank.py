"""Build the deterministic Sim-CoT V1.0 training bank without invoking a model."""

import argparse
import json
import multiprocessing
import os
import subprocess
from collections import Counter
from itertools import chain, count, islice
from pathlib import Path

from wmllm.paths import ROOT, current_paths, use_paths

from . import sim_adapters as sim
from .capabilities import (
    FAMILIES,
    MECHANISMS,
    ROBOTWIN,
    TASKS,
    derive_static_tags,
    libero_task,
    mechanism,
)
from .core.codec import canonical_json, file_sha256, sha256_hex
from .validation.forward import CHECKPOINTS, HOLDOUT, INTERVENTIONS, STARTS

MANIFEST = ROOT / "configs/data/cot/problem_bank/sim_cot_v1_10k_manifest.json"
BANK = "problem_bank_10k.jsonl"
DEFAULT_OUT = ROOT / "work/sim_cot_v1_10k_20261231"
MODEL = "codex:gpt-6.3-astra"
ALOHA = {"embodiment": "Aloha", "width_cm": 9.0, "gripper_width_scale": 2.0}
MODES = ("actions", "rollout", "adaptive", "action")
SIZES = {sim.DEFAULT_ENV: 400, "libero": 400, "inspatio_mujoco": 128, "robotwin": 418}


def history():
    batches = sim.historical_jobs() + (
        json.loads((sim.RECIPES / "generate_batch2_300.yaml").read_bytes())["steps"][0][
            "jobs"
        ],
    )
    if tuple(map(len, batches)) != (9, 2, 60, 300) or len(HOLDOUT) != 114:
        raise ValueError("Incomplete FineART history or holdout")
    return list(chain.from_iterable(batches))


def _geometry(family, seed):
    from wmllm.env.bimanual_code.scenarios import build_scenario_instance

    instance = build_scenario_instance(family, seed)
    return tuple(
        sorted((o.name, *(round(x * 1000) for x in o.pos_m)) for o in instance.objects)
    )


def _mirrors(family, candidates):
    _, target, sums = FAMILIES[family]
    for i in range(64):
        axis = i % 2
        # Prefer large separations, with a deterministic seed tie-break.
        ordered = sorted(candidates, key=lambda s: candidates[s][axis])
        b = None
        for a in ordered:
            x, y = candidates[a][axis], candidates[a][1 - axis]
            if sums[axis] - 2 * x < 25:
                break
            b = next(
                (
                    s
                    for s in ordered
                    if candidates[s][axis] == sums[axis] - x
                    and abs(candidates[s][1 - axis] - y) <= 2
                ),
                None,
            )
            if b is not None:
                break
        if b is None:
            raise ValueError(f"Insufficient mirror separation for {family}")
        for seed in (a, b):
            yield (
                seed,
                {
                    "pair_id": f"{family}-{i}",
                    "axis": "xy"[axis],
                    "object": target,
                    "xy_mm": candidates.pop(seed),
                },
            )


def _family_jobs(family, seeds, blocked, occupied):
    candidates = {}
    while len(candidates) < 640:
        seed = next(seeds)
        if seed in blocked:
            continue
        key = _geometry(family, seed)
        if key in occupied:
            continue
        occupied.add(key)
        candidates[seed] = next(
            (x, y) for name, x, y, z in key if name == FAMILIES[family][1]
        )
    pairs = iter(list(_mirrors(family, candidates)))
    singles = iter(candidates)
    for shard in range(8):
        for i in range(80):
            start = STARTS[i // 20]
            extra = {}
            if i < 16:
                seed, mirror = next(pairs)
                extra["_mirror"] = mirror
                mode = (i // 2 + shard) % 4
            else:
                seed = next(singles)
                mode = (i + shard) % 4
            if start == "checkpoint_takeover":
                choices = CHECKPOINTS[family]
                extra["checkpoint"] = choices[(20 * shard + i) % len(choices)]
            elif start == "failure_recovery":
                choices = INTERVENTIONS[family]
                extra["intervention"] = choices[(20 * shard + i) % len(choices)]
            yield dict(
                scenario=family,
                seed=seed,
                start=start,
                request_mode=MODES[mode],
                **extra,
            )


def _physical_layout(item):
    from wmllm.env.bimanual_code.generate_worker import GenerateWorker

    family, seed = item
    worker = GenerateWorker()
    try:
        return worker.rpc_layouts(scenario=family, seeds=[seed])[str(seed)]
    finally:
        worker.close()


def _socket_reproduces(seed):
    from wmllm.env.bimanual_code.continuation import prepare_recovery
    from wmllm.env.bimanual_code.generate_worker import GenerateWorker
    from wmllm.env.bimanual_code.scenarios import get_scenario_adapter

    worker = GenerateWorker()
    family = "handover_reorient"
    try:
        worker.rpc_layouts(scenario=family, seeds=[seed])
        prepare_recovery(
            worker.engine,
            worker.inst,
            get_scenario_adapter(family),
            "retained_socket_grasp",
        )
    except ValueError as exc:
        if str(exc) != "Failed to reproduce retained_socket_grasp":
            raise
        return False
    finally:
        worker.close()
    return True


def fineart_jobs():
    """Runs only under the isolated MuJoCo interpreter. No rendering or GPU."""
    old = history()
    blocked = set(HOLDOUT) | {j["seed"] for j in old}
    protected = [(f, s) for f in FAMILIES for s in HOLDOUT]
    protected.extend((j["scenario"], j["seed"]) for j in old)
    occupied = {_geometry(*item) for item in protected}
    seeds = count(63001)
    families = [iter(_family_jobs(f, seeds, blocked, occupied)) for f in FAMILIES]
    jobs = [j for _ in range(8) for group in families for j in islice(group, 80)]
    hashes = {f: {} for f in FAMILIES}
    with multiprocessing.get_context("fork").Pool(min(32, os.cpu_count() or 1)) as pool:
        # Socket recovery depends on the pose after transfer. Swap unsuitable
        # seeds with verified alternatives from the same family's feedback jobs.
        socket = [j for j in jobs if j["scenario"] == "handover_reorient"]
        recovery = [j for j in socket if j["start"] == "failure_recovery"]
        feedback = [j for j in socket if j["start"] == "feedback_self_correction"]
        valid = pool.map(
            _socket_reproduces, [j["seed"] for j in recovery + feedback], 1
        )
        spare = (
            j for j, ok in zip(feedback, valid[len(recovery) :], strict=True) if ok
        )
        for job, ok in zip(recovery, valid[: len(recovery)], strict=True):
            if not ok:
                other = next(spare)
                job["seed"], other["seed"] = other["seed"], job["seed"]
        items = protected + [(j["scenario"], j["seed"]) for j in jobs]
        for (family, seed), digest in zip(
            items, pool.imap(_physical_layout, items, 16), strict=True
        ):
            hashes[family][str(seed)] = digest
    layouts = sim.check_layouts(jobs, hashes, history=old, unique_seeds=True)
    return [dict(j, _layout_hash=h) for j, h in zip(jobs, layouts, strict=True)]


def _fineart():
    command = "import json; from wmllm.dataset.cot.problem_bank import fineart_jobs; print(json.dumps(fineart_jobs()))"
    return json.loads(
        subprocess.check_output(
            [sim.get_sim_adapter().python_executable, "-c", command],
            cwd=ROOT,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        )
    )


def task_map():
    tasks, excluded = sim._libero_tasks(current_paths().runtime)
    pairs, seeds = sim.robotwin_holdout()
    if (len(pairs), len(seeds), len(ROBOTWIN)) != (500, 44, 50) or set(ROBOTWIN) != {
        n for n, _ in pairs
    }:
        raise ValueError("RoboTwin registry mismatch")
    if excluded.intersection(tasks):
        raise ValueError("Held-out LIBERO task")
    return {
        sim.DEFAULT_ENV: {f: config[0] for f, config in FAMILIES.items()},
        "libero": {name: libero_task(name) for name in tasks},
        "inspatio_mujoco": {"piper_retail": "并行分拣"},
        "robotwin": dict(sorted(ROBOTWIN.items())),
    }


def _open_jobs(env, names):
    # LIBERO-90 has 50 distinct native states per task. Use indices directly,
    # without wrapping. Interleave tasks so each shard contains the full suite.
    libero = env == "libero"
    blocked = sim.robotwin_holdout()[1]
    training = (s for s in count(1001) if s not in blocked)
    limit = 3200 if libero else 3344
    for i in range(limit):
        round_id, task_id = divmod(i, len(names))
        mode = MODES[(round_id + task_id) % 4]
        binding = {"suite": "libero_90", "task_id": task_id} if libero else {}
        yield dict(
            scenario=names[task_id],
            seed=round_id if libero else next(training),
            start="autonomous",
            request_mode=mode,
            **binding,
        )


def _retail():
    from wmllm.env.inspatio.layouts import digest

    path = (
        current_paths().runtime / f"assets/inspatio/batches/{sim.INSPATIO_BATCH}.json"
    )
    batch = json.loads(path.read_bytes())
    cases = [c for c in batch["cases"] if c["partition"] == "train"]
    if digest(batch) != sim.INSPATIO_BATCH or len(cases) != 128:
        raise ValueError("Invalid InSpatio training batch")
    hashes = {
        str(c["seed"]): digest(
            {k: v for k, v in c.items() if k not in ("partition", "seed", "case_id")}
        )
        for c in cases
    }
    for modes in (("actions", "adaptive"), ("rollout",)):
        jobs = [
            {
                "scenario": "piper_retail",
                "seed": c["seed"],
                "start": "autonomous",
                "request_mode": modes[i % len(modes)],
                "split": "train",
                "batch": sim.INSPATIO_BATCH,
                "_layout_hash": hashes[str(c["seed"])],
            }
            for i, c in enumerate(cases)
        ]
        sim.get_sim_adapter("inspatio_mujoco").check_layouts(
            jobs, {"piper_retail": hashes}, unique_seeds=True
        )
        yield from jobs


def _recipe(env, name, jobs):
    from .generate import prepare

    workers = {sim.DEFAULT_ENV: 8, "libero": 4, "inspatio_mujoco": 4, "robotwin": 1}[
        env
    ]
    fields = {
        "stage": "collect",
        "env_id": env,
        "model": MODEL,
        "effort": "medium",
        "workers": workers,
        "slots": workers,
        "initial_slots": workers,
        "max_calls": 8 * len(jobs),
        "max_total_tokens": 40000 * len(jobs),
        "max_turns": 6,
        "allow_transport_reconnects": True,
        "jobs": jobs,
    }
    if env == sim.DEFAULT_ENV:
        fields["exclude_history"] = True
    if env == "robotwin":
        fields.update(ALOHA)
    prepare(fields, preflight=False)
    return {"steps": [dict(id=name, op="generate", **fields)]}


def _write(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def build(out, manifest_path=MANIFEST):
    with use_paths(current_paths()):
        mapping = task_map()
        streams = {
            sim.DEFAULT_ENV: iter(_fineart()),
            "libero": _open_jobs("libero", list(mapping["libero"])),
            "inspatio_mujoco": _retail(),
            "robotwin": _open_jobs("robotwin", list(mapping["robotwin"])),
        }
        return _write_bank(out, manifest_path, mapping, streams)


def _write_bank(out, manifest_path, mapping, streams):
    cards, shards = [], []
    matrix = {env: dict.fromkeys(TASKS + MECHANISMS, 0) for env in streams}
    for round_id in range(8):
        for env, stream in streams.items():
            if env == "inspatio_mujoco" and round_id >= 2:
                continue
            name = f"shard_{len(shards) + 1:02}_{env.split('_')[0]}"
            jobs = []
            for raw in islice(stream, SIZES[env]):
                job = {k: v for k, v in raw.items() if not k.startswith("_")}
                job["id"] = f"v1_{len(cards) + 1:05}"
                if job["request_mode"] in ("rollout", "action"):
                    job["next_mode"] = "adaptive"
                task = mapping[env][job["scenario"]]
                goal = mechanism(raw, task)
                matrix[env][task] += 1
                matrix[env][goal] += 1
                card = dict(
                    problem_id=job["id"],
                    shard=name,
                    env_id=env,
                    task_col=task,
                    mechanism_col=goal,
                    **job,
                )
                if env == "robotwin":
                    card.update(ALOHA)
                if "_layout_hash" in raw:
                    card["layout_hash"] = raw["_layout_hash"]
                if "_mirror" in raw:
                    card["mirror"] = raw["_mirror"]
                card["split_group_id"] = raw.get("_mirror", {}).get(
                    "pair_id", card.get("layout_hash", job["id"])
                )
                tags = derive_static_tags(card, env_id=env)
                card.update(tags)
                job.update(tags)
                cards.append(card)
                jobs.append(job)
            if len(jobs) != SIZES[env]:
                raise ValueError(f"Incomplete shard: {name}")
            recipe = _recipe(env, name, jobs)
            path = f"recipes/{name}.yaml"
            data = (json.dumps(recipe, ensure_ascii=False, indent=2) + "\n").encode()
            _write(out / path, data)
            shards.append(
                {
                    "id": name,
                    "env_id": env,
                    "recipe": path,
                    "count": len(jobs),
                    "sha256": sha256_hex(data),
                    "modes": Counter(j["request_mode"] for j in jobs),
                    "starts": Counter(j["start"] for j in jobs),
                }
            )
    if (
        len(cards) != 10000
        or len(shards) != 26
        or any(next(s, None) for s in streams.values())
    ):
        raise ValueError("Unexpected problem bank size")
    _write(out / BANK, "".join(canonical_json(c) + "\n" for c in cards).encode())
    manifest = {
        "version": "Sim-CoT V1.0",
        "count": len(cards),
        "bank": BANK,
        "sha256": file_sha256(out / BANK),
        "task_columns": TASKS,
        "mechanism_columns": MECHANISMS,
        "matrix": matrix,
        "task_map": mapping,
        "shards": shards,
    }
    _write(
        manifest_path,
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(),
    )
    return manifest


def backfill_tags(out=DEFAULT_OUT, *, apply=False):
    """Verify all six runs before replacing any files. No simulator or invoker."""
    from .backfill import migrate_collection, migrate_revision

    out = out.resolve()
    work = out.parent
    updates = {}
    migrate_collection(work / "sim_distill_pilot_v3_20261230/pilot", updates)
    migrate_collection(work / "sim_distill_pilot_supp_20261230/pilot_supp", updates)
    original = work / "sim_generate_batch1_20261230/batch1"
    rows = migrate_collection(original, updates)
    migrate_revision(original.with_name("batch1_aligned"), original, rows, updates)
    migrate_collection(work / "sim_generate_batch2_300_20261231/batch2_complete", updates)
    first = json.loads(MANIFEST.read_bytes())["shards"][0]
    recipe = out / first["recipe"]
    if file_sha256(recipe) != first["sha256"]:
        raise ValueError("Shard recipe digest mismatch")
    migrate_collection(out / "runs" / first["id"], updates, recipe=recipe)
    if apply:
        for path, data in updates.items():
            _write(path, data)
    return [str(path.relative_to(work)) for path in updates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    migrate = commands.add_parser(
        "backfill-tags", help="Add metadata to the six completed runs offline"
    )
    for command in (create, migrate):
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    mode = migrate.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="List changes without writing (default)"
    )
    mode.add_argument("--apply", action="store_true", help="Atomically replace changed files")
    args = parser.parse_args()
    if args.command == "backfill-tags":
        changes = backfill_tags(args.out, apply=args.apply)
        print(json.dumps({"applied" if args.apply else "pending": len(changes), "files": changes}))
        return
    manifest = build(args.out)
    print(
        f"{manifest['count']} problems, {len(manifest['shards'])} shards, SHA-256 {manifest['sha256']}"
    )


if __name__ == "__main__":
    main()
