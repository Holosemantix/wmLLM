"""Share verified initial evidence, stream physical waypoints and render them offline."""

import json
import os
import shutil
import threading
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from copy import deepcopy
from itertools import count, groupby, islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

from wmllm.env.state_codec import require_bool

from .core.codec import file_sha256, iter_jsonl
from .sim_adapters import adapter_for
from .validation.forward import compact

STATES = "state_trajectories.jsonl"


class SameStartCoordinator:
    """One shared first frame per group, one valid root per resident worker."""

    def __init__(self, profile, jobs, *, capture_states=False):
        self.profile = profile
        self.capture = capture_states
        counts = Counter(self._key(job) for job in jobs)
        self.remaining = {k: n for k, n in counts.items() if n > 1}
        self.pending = {}
        self.lock = threading.Lock()
        self.local = threading.local()

    def _key(self, job):
        return self.profile.env_id, compact(self.profile.scene(job))

    def _root(self, env, scene, key, observe):
        self.local.root = None
        initial = env._call("start", dict(scene, observe=observe, capture_states=self.capture))
        snap = env._call("snapshot", {})
        digest = initial["start_state_hash"]
        if digest != snap["state_hash"] or digest != initial["observation"]["state_hash"]:
            raise ValueError("Initial snapshot hash mismatch")
        self.local.root = env, key, snap["snapshot_id"]
        return initial

    def start(self, env, job):
        key = self._key(job)
        scene = self.profile.scene(job)
        with self.lock:
            shared = key in self.remaining
            leader = shared and key not in self.pending
            if leader:
                self.pending[key] = Future()
            future = self.pending.get(key)
        if not shared:
            self.local.root = None
            return env._call("start", dict(scene, capture_states=True) if self.capture else scene)
        try:
            if leader:
                try:
                    future.set_result(self._root(env, scene, key, True))
                except BaseException as exc:
                    future.set_exception(exc)
                    raise
            first = future.result()
            if leader:
                return deepcopy(first)
            root = getattr(self.local, "root", None)
            if root and root[0] is env and root[1] == key:
                reply = env._call("restore", {"snapshot_id": root[2], "drop": False, "observe": False})
                if reply["restored"] is not True or reply["state_hash"] != first["start_state_hash"]:
                    raise ValueError("Restored start hash mismatch")
                return deepcopy(first)
            other = self._root(env, scene, key, False)
            fields = (
                "layout_hash",
                "start_state_hash",
                "instruction",
                "prefix_steps",
                "pair",
                "injected",
            )
            if (
                any(other[k] != first[k] for k in fields)
                or other["observation"]["state"] != first["observation"]["state"]
            ):
                raise ValueError("Inconsistent same-start evidence")
            other["observation"] = deepcopy(first["observation"])
            return other
        finally:
            with self.lock:
                self.remaining[key] -= 1
                if not self.remaining[key]:
                    del self.remaining[key], self.pending[key]


def _steps(execution):
    records = execution.get("step_records", ())
    for index, record in enumerate(records, 1):
        if record["advanced"]:
            yield index, "primary", record["end_state_hash"], record["action"]
    continuation = execution.get("pair", {}).get("C", {})
    if continuation.get("mode") == "paired_recovery":
        yield len(records) + 1, "C", continuation["end_state_hash"], None


class CollectionStates:
    """Keep blobs out of teacher history, result futures and the turn ledger."""

    def __init__(self, options, dest, stack):
        self.jobs = options["jobs"]
        capture = options.get("save_state_trajectories", False)
        self.starts = SameStartCoordinator(adapter_for(options), self.jobs, capture_states=capture)
        self.enabled = capture or bool(self.starts.remaining)
        self.parts = Path(stack.enter_context(TemporaryDirectory(dir=dest))) if capture else None

    def run(self, index, env, episode):
        if not self.enabled:
            return episode()
        job = self.jobs[index]
        initial = self.starts.start(env, job)
        if self.parts is None:
            return episode(initial=initial)
        with (self.parts / str(index)).open("x", encoding="utf8") as stream:

            def write(turn, step, branch, digest, action, blob):
                row = {
                    "episode_id": job["id"],
                    "turn": turn,
                    "step_index": step,
                    "branch": branch,
                    "state_hash": digest,
                    "action": action,
                    "state_blob": blob,
                }
                stream.write(compact(row) + "\n")

            def record(turn, execution):
                points = execution.pop("waypoint_states")
                for point, (step, branch, digest, action) in zip(points, _steps(execution), strict=True):
                    if (point["step_index"], point["branch"], point["state_hash"]) != (
                        step,
                        branch,
                        digest,
                    ):
                        raise ValueError("Inconsistent waypoint")
                    write(turn, step, branch, digest, action, point["state_blob"])

            write(
                0,
                0,
                "primary",
                initial["start_state_hash"],
                None,
                initial.pop("state_blob"),
            )
            return episode(initial=initial, record=record)

    def merge(self, dest):
        with (dest / STATES).open("xb") as out:
            for index in range(len(self.jobs)):
                with (self.parts / str(index)).open("rb") as part:
                    shutil.copyfileobj(part, out)


def _expected(source, profile, jobs, accepted):
    groups = groupby(iter_jsonl(source / "turns.jsonl"), lambda row: row["episode_id"])
    for job, (episode, rows) in zip(jobs, groups, strict=True):
        profile.validate_job(job)
        if job["id"] != episode:
            raise ValueError("Unexpected episode order")
        for index, row in enumerate(rows):
            if not index:
                digest = row["start_state_hash"]
                if row["eligibility"]["accepted"] is True:
                    accepted.add(episode)
                yield episode, 0, 0, "primary", digest, None
            if (row["scenario"], row["seed"], row["start"]) != (
                job["scenario"],
                job["seed"],
                job["start"],
            ):
                raise ValueError("Unexpected scene binding")
            if row["eligibility"]["accepted"] is not (episode in accepted):
                raise ValueError("Inconsistent episode eligibility")
            if row["injected_fault"]:
                continue
            if row["observation"]["state_hash"] != digest:
                raise ValueError("Broken turn state hash chain")
            run = row["execution"]
            for record in run.get("step_records", ()):
                if record["start_state_hash"] != digest or type(record["advanced"]) is not bool:
                    raise ValueError("Broken step state hash chain")
                digest = record["end_state_hash"]
            if not row.get("error") and (
                run["stop_state_hash"] != digest or row["stop_observation"]["state_hash"] != digest
            ):
                raise ValueError("Stop observation hash mismatch")
            for step, branch, point_hash, action in _steps(run):
                if branch == "C" and row["c_observation"]["state_hash"] != point_hash:
                    raise ValueError("Continuation hash mismatch")
                yield episode, row["turn"], step, branch, point_hash, action


def _plan(options):
    from .generate import _sim_gpus

    source = Path(options["source"])
    workers = options.get("workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("Invalid workers")
    devices = options.get("sim_gpus", os.getenv("WM_SIM_GPUS"))
    devices = _sim_gpus(devices) if devices is not None else []
    only = require_bool("accepted_only", options.get("accepted_only", False))
    manifest = json.loads((source / "manifest.json").read_bytes())
    settings = manifest["settings"]
    if settings["stage"] != "collect" or settings.get("save_state_trajectories") is not True:
        raise ValueError("Expected a collection with saved state trajectories")
    profile = adapter_for(settings)
    hashes = {name: file_sha256(source / name) for name in ("turns.jsonl", STATES)}
    if hashes != manifest["state_hashes"]:
        raise ValueError("Collection file hash mismatch")
    accepted = set()
    expected = _expected(source, profile, settings["jobs"], accepted)
    fields = ("episode_id", "turn", "step_index", "branch", "state_hash", "action")
    total = 0
    for row, point in zip_longest(iter_jsonl(source / STATES), expected):
        if not row or tuple(row[k] for k in fields) != point or not isinstance(row["state_blob"], dict):
            raise ValueError("Waypoint differs from turns.jsonl")
        total += int(not only or row["episode_id"] in accepted)
    jobs = {j["id"]: j for j in settings["jobs"] if not only or j["id"] in accepted}
    plan = {
        "stage": "render_states",
        "env_id": profile.env_id,
        "live_calls": 0,
        "workers": workers,
        "sim_gpus": devices,
        "accepted_only": only,
        "episodes": len(jobs),
        "waypoints": total,
        "source_hashes": hashes,
    }
    return plan, profile, jobs


def preview_render_states(options):
    return _plan(options)[0]


def render_state_trajectories(options, dest):
    from .audit.generate import _images
    from .generate import _device, simulator

    source, dest = Path(options["source"]), Path(dest)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Outputs must be outside the source directory")
    plan, profile, jobs = _plan(options)
    dest.mkdir(parents=True)
    (dest / "images").mkdir()
    local, indices = threading.local(), count()
    images = set()

    def render(row):
        if not hasattr(local, "env"):
            env = simulator(profile.env_id, **_device(plan, next(indices)))
            local.env = stack.enter_context(closing(env))
        job = jobs[row["episode_id"]]
        params = dict(
            scenario=job["scenario"],
            seed=job["seed"],
            **profile.binding(job),
            expected_state_hash=row["state_hash"],
            state_blob=row.pop("state_blob"),
        )
        obs = local.env._call("render_state", params)
        if obs["state_hash"] != row["state_hash"] or obs["frames"].keys() != profile.cameras.keys():
            raise ValueError("Invalid rendered observation")
        return row, obs

    points = (p for p in iter_jsonl(source / STATES) if p["episode_id"] in jobs)
    workers = plan["workers"]
    with (
        ExitStack() as stack,
        ThreadPoolExecutor(workers) as pool,
        (dest / "waypoint_observations.jsonl").open("x", encoding="utf8") as stream,
    ):
        # Bound queued blobs and rendered frames, preserving collection order.
        while batch := list(islice(points, 2 * workers)):
            for row, obs in pool.map(render, batch):
                frames = {}
                for camera, (path, data) in zip(profile.cameras, _images(obs, profile), strict=True):
                    if path not in images:
                        (dest / path).write_bytes(data)
                        images.add(path)
                    frames[camera] = path
                stream.write(compact(dict(row, state=obs["state"], frames=frames)) + "\n")
    plan["images"] = len(images)
    (dest / "render_manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")
    return plan
