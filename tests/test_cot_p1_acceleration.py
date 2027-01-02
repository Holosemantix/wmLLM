"""State-only RPCs, counterfactual starts and independent offline visual evidence."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from wmllm.agent.backends.invoke import (
    CodexAppServerInvoker,
    InvokeRequest,
    InvokeResult,
    TokenUsage,
)
from wmllm.dataset.cot import generate
from wmllm.dataset.cot.core import scheduling
from wmllm.dataset.cot.core.codec import file_sha256, iter_jsonl, sha256_hex
from wmllm.dataset.cot.problem_bank import ALOHA
from wmllm.dataset.cot.sim_adapters import DEFAULT_ENV, INSPATIO_BATCH, get_sim_adapter
from wmllm.dataset.cot.state_trajectory import (
    STATES,
    SameStartCoordinator,
    preview_render_states,
    render_state_trajectories,
)
from wmllm.env.inspatio.layouts import batch_path
from wmllm.env.state_codec import (
    SnapshotStore,
    decode_portable,
    encode_portable,
    require_bool,
)

JOB = {"scenario": "hold_and_pull", "seed": 61004, "start": "autonomous", "request_mode": "action"}
MODEL = "codex:gpt-6.3-astra"


@pytest.mark.parametrize(
    "backend,slots,gap", [("codex_app_server", 24, 0.15), ("codex_app_server", 8, 0), ("local", 24, 0)]
)
def test_tunnel_defaults(backend, slots, gap):
    assert CodexAppServerInvoker()._command == ["codex", "app-server", "--disable", "apps"]
    opts = generate.prepare(
        {"jobs": [JOB], "model": MODEL, "allow_transport_reconnects": True},
        preflight=False,
        concurrency_profile="batch",
    )
    assert [opts[k] for k in ("workers", "slots", "initial_slots", "server_max_calls")] == [64, 24, 8, 512]
    assert "save_state_trajectories" not in opts
    with ExitStack() as stack:
        client = SimpleNamespace(backend=backend, mode="single_call")
        pool, _ = generate._invoker_pool(dict(opts, slots=slots), lambda *a, **kw: client, stack)
        assert pool.gap == gap
    with pytest.raises(ValueError, match="save_state"):
        generate.prepare({"jobs": [JOB], "model": MODEL, "save_state_trajectories": 1}, preflight=False)


def test_routing_failures_retry_before_budget_stop(monkeypatch, tmp_path):
    errors = [
        RuntimeError("Codex app-server error in single_call: workspace routing discovery failed"),
        RuntimeError("Falling back from WebSockets to HTTPS transport"),
    ]
    assert all(scheduling.failure_signal(error) == "transient" for error in errors)
    result = InvokeResult(text="ok", usage=TokenUsage(input_tokens=9, output_tokens=1))
    client = SimpleNamespace(backend="local", mode="single_call", invoke=Mock(side_effect=[*errors, result]))
    pool = scheduling.InvokerPool(
        client, lambda: client, slots=24, initial_slots=12, gap=0, throttle_on_reconnect=False
    )
    tracker = generate.CallBudget(
        {"max_calls": 28, "max_total_tokens": 100000, "allow_transport_reconnects": True}
    )
    checkpoint = generate.PlanCheckpoint(pool, tmp_path, None, (), None)
    req = InvokeRequest(messages=[{"role": "user", "content": "hi"}])
    delays = []
    monkeypatch.setattr(generate.time, "sleep", delays.append)
    row = {"calls": []}
    assert generate._invoke(req, row=row, checkpoint=checkpoint, tracker=tracker, replay=False) is result
    assert delays == [1, 2] and client.invoke.call_count == 3
    assert tracker.unmetered_calls == 2 and not tracker.stopped
    assert tracker.live_total_tokens == 10 and tracker.in_flight_tokens == 0


@pytest.mark.parametrize("options,expected,cuts", [({}, 1, 3), ({"throttle_on_reconnect": False}, 6, 1)])
def test_concurrent_tunnel_timeouts(monkeypatch, options, expected, cuts):
    now = 0.0
    monkeypatch.setattr(scheduling, "time", SimpleNamespace(monotonic=lambda: now))
    client = SimpleNamespace(backend="local", mode="single_call")
    pool = scheduling.InvokerPool(client, lambda: client, slots=24, initial_slots=12, gap=0, **options)
    request = InvokeRequest(messages=[])
    barrier = Barrier(4, timeout=5)

    def timeout(client):
        barrier.wait()
        raise TimeoutError()

    with ThreadPoolExecutor(4) as executor:
        futures = [executor.submit(pool.call, timeout, request=request) for _ in range(4)]
        for future in futures:
            with pytest.raises(scheduling.ModelUnavailable):
                future.result(timeout=10)
    assert pool.current()["class_limits"]["light"] == expected
    assert pool.stats()["class_decreases"] == {"light": cuts}
    if not pool.throttle_on_reconnect:
        for now, cap in [(4.99, 6), (5, 4), (10, 4)]:
            with pytest.raises(scheduling.ModelUnavailable):
                pool.call(Mock(side_effect=TimeoutError()), request=request)
            assert pool.current()["class_limits"]["light"] == cap
        assert pool.stats()["class_decreases"] == {"light": 2}


def test_unclassified_timeouts_share_cooldown_but_rate_limits_bypass_it(monkeypatch):
    now = 0.0
    monkeypatch.setattr(scheduling, "time", SimpleNamespace(monotonic=lambda: now))
    client = SimpleNamespace(backend="local", mode="single_call")
    pool = scheduling.InvokerPool(
        client, lambda: client, slots=24, initial_slots=12, gap=0, throttle_on_reconnect=False
    )
    for _ in range(4):
        with pytest.raises(scheduling.ModelUnavailable):
            pool.call(Mock(side_effect=TimeoutError()))
    assert pool.limit == 6 and pool.stats()["slot_decreases"] == 1
    with pytest.raises(scheduling.ModelUnavailable):
        pool.call(Mock(side_effect=TimeoutError()), request=InvokeRequest(messages=[]))
    assert pool.stats()["class_decreases"] == {}
    for now, limit in [(0, 3), (1, 1)]:
        with pytest.raises(scheduling.ModelUnavailable):
            pool.call(Mock(side_effect=RuntimeError("HTTP 429")))
        assert pool.limit == limit


def test_portable_round_trip_and_rejections():
    array = np.arange(24, dtype=">i4").reshape(3, 8)[:, ::2]
    sample = {
        "$type": "user",
        (1, "key"): ({3, 4}, b"\0\xff", None, True),
        "values": [array, np.float32(0.5), np.zeros((), dtype=np.uint8), np.ones((0, 3)), np.bool_(True)],
    }
    result = decode_portable(json.loads(json.dumps(encode_portable(sample), allow_nan=False)))
    assert result["$type"] == "user" and result[1, "key"] == sample[1, "key"]
    for actual, expected in zip(result["values"], sample["values"], strict=True):
        assert (
            type(actual) is type(expected)
            and actual.dtype == expected.dtype
            and actual.shape == expected.shape
        )
        assert actual.tobytes() == expected.tobytes()
    for bad in (float("inf"), np.nan, np.array([np.inf]), np.float32("nan"), np.array([object()]), object()):
        with pytest.raises((ValueError, TypeError)):
            encode_portable(bad)
    payload = encode_portable(array)
    for changes in ({"shape": [-1]}, {"shape": [2]}, {"data": "!"}, {"dtype": "|O"}, {"$type": "other"}):
        with pytest.raises(ValueError):
            decode_portable({**payload, **changes})
    with pytest.raises(ValueError):
        decode_portable(
            dict(encode_portable(np.zeros(1)), data=base64.b64encode(np.array([np.nan])).decode())
        )
    for bad in (1, 0, "true", None, np.bool_(True)):
        with pytest.raises(ValueError):
            require_bool("observe", bad)


def test_snapshot_lifetime():
    store = SnapshotStore()
    key = store.put("hash", {"n": 2})["snapshot_id"]
    assert store.get(key) == store.get(key, drop=True) == ("hash", {"n": 2})
    with pytest.raises(KeyError):
        store.get(key)
    with pytest.raises(RuntimeError):
        store.verify_hash("a", "b")
    key = store.put("hash", {})["snapshot_id"]
    store.clear()
    with pytest.raises(KeyError):
        store.get(key)


def _native_scene(env_id):
    if env_id == "libero":
        return {"scenario": "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet", "seed": 7, "task_id": 0}, {
            "arm": {"x": 1}
        }
    if env_id == "inspatio_mujoco":
        cases = json.loads(batch_path(INSPATIO_BATCH).read_bytes())["cases"]
        seed = next(c["seed"] for c in cases if c["partition"] == "train")
        return {"scenario": "piper_retail", "seed": seed}, {"left_gripper": {"width": -1}}
    if env_id == "robotwin":
        return {"scenario": "handover_block", "seed": 63001}, {"left_arm": {"x": 1}}
    return JOB, {"left_arm": {"x": 1}}


@pytest.mark.parametrize("env_id", [DEFAULT_ENV, "libero", "inspatio_mujoco", "robotwin"])
def test_native_state_roundtrip(env_id):
    robot = env_id == "robotwin"
    profile = get_sim_adapter(env_id, **(ALOHA if robot else {}))
    if (
        not profile.python_executable
        or not Path(profile.python_executable).exists()
        or (robot and not Path("/dev/nvidia1").exists())
    ):
        pytest.skip(f"{env_id} simulator runtime or GPU unavailable")
    job, action = _native_scene(env_id)
    scene = profile.scene(job)
    binding = {k: v for k, v in scene.items() if k != "start"}
    with closing(
        generate.simulator(env_id, cuda_device="1" if Path("/dev/nvidia1").exists() else None)
    ) as env:
        call = env._call
        initial = call("start", dict(scene, observe=False, capture_states=True))
        assert initial["observation"].keys() == {"state_hash", "state"}
        snap = call("snapshot", {})
        first = call("observe", {})
        assert first["state_hash"] == snap["state_hash"] == initial["start_state_hash"]
        assert first["state"] == initial["observation"]["state"]
        assert first["frames"].keys() == profile.cameras.keys()
        params = {"actions": [action], "final": True}
        result = call("execute", dict(params, capture_states=True, observe=False))
        assert result["observation"].keys() == {"state_hash", "state"}
        (point,) = result["waypoint_states"]
        assert point["state_hash"] == result["step_records"][0]["end_state_hash"] == result["stop_state_hash"]
        assert point["branch"] == "primary" and point["step_index"] == 1
        end = call("observe", {})
        restore = {"snapshot_id": snap["snapshot_id"]}
        assert call("restore", restore) == {"restored": True, "state_hash": first["state_hash"]}
        restored = call("restore", dict(restore, drop=True, observe=True))["observation"]
        assert restored["state"] == first["state"]
        with pytest.raises(RuntimeError, match="KeyError"):
            call("restore", restore)
        replay = call("execute", params)
        assert "waypoint_states" not in replay
        assert replay["observation"]["state"] == end["state"]
        if not robot:
            assert restored == first
            assert replay["observation"] == end
        for blob, expected in ((initial["state_blob"], first), (point["state_blob"], end)):
            render = dict(binding, state_blob=blob, expected_state_hash=expected["state_hash"])
            offline = call("render_state", render)
            assert offline["state"] == expected["state"] and offline["state_hash"] == expected["state_hash"]
            assert offline["frames"].keys() == profile.cameras.keys()
            if not robot:
                assert offline == expected
        with pytest.raises(RuntimeError, match="active"):
            call("execute", params)
        if env_id == DEFAULT_ENV:
            with pytest.raises(RuntimeError, match="hash mismatch"):
                call("render_state", dict(render, expected_state_hash="0" * 64))


def test_trossen_recovery_keeps_teacher_and_suffix_separate():
    scene = {"scenario": "obstacle_deconfliction", "seed": 62143}
    with closing(generate.simulator()) as env:
        env._call(
            "start",
            dict(scene, start="failure_recovery", intervention="underclosed_green_grasp", observe=False),
        )
        root = env._call("snapshot", {})
        params = {"actions": [{"left_gripper": {"width": -2.6}}]}
        run = env._call("execute", dict(params, observe=False, capture_states=True))
        r, c = run["waypoint_states"]
        assert (r["branch"], c["branch"]) == ("primary", "C")
        assert r["state_hash"] == run["pair"]["R"]["end_state_hash"] == run["stop_state_hash"]
        assert c["state_hash"] == run["pair"]["C"]["end_state_hash"] != r["state_hash"]
        env._call("restore", {"snapshot_id": root["snapshot_id"]})
        replay = env._call("execute", params)
        assert run["pair"] == replay["pair"]
        for key, point in (("observation", r), ("c_observation", c)):
            assert "frames" not in run[key] and run[key]["state_hash"] == point["state_hash"]
            offline = env._call(
                "render_state",
                dict(scene, state_blob=point["state_blob"], expected_state_hash=point["state_hash"]),
            )
            assert replay[key] == offline
        with pytest.raises(RuntimeError, match="KeyError"):
            env._call("restore", {"snapshot_id": root["snapshot_id"]})


def test_preflight_counterfactual_group(monkeypatch):
    def layouts(scenario, seeds):
        return {str(seed): sha256_hex(f"{scenario}/{seed}") for seed in (*generate.HOLDOUT, *seeds)}

    monkeypatch.setattr(generate, "_layouts", layouts)
    jobs = [dict(JOB, id=f"branch{i}", seed=62506) for i in range(8)]
    opts = {"jobs": jobs, "workers": 2, "exclude_history": True}
    assert generate._preflight(opts) == [sha256_hex("hold_and_pull/62506")] * 8
    for change in ({"scenario": "dual_bin_sort"}, {"seed": generate.HOLDOUT[0]}, {"seed": 62162}):
        with pytest.raises(ValueError, match="seed"):
            generate._preflight(dict(opts, jobs=[*jobs, {**jobs[0], **change}]))


class Sim:
    def __init__(self):
        self.calls = []

    def _call(self, method, params):
        self.calls.append((method, params))
        if method == "snapshot":
            return {"snapshot_id": "root", "state_hash": "h"}
        if method == "restore":
            assert params == {"snapshot_id": "root", "observe": False, "drop": False}
            return {"restored": True, "state_hash": "h"}
        assert method == "start"
        obs = {"state": {"q": [1]}, "state_hash": "h"}
        if params.get("observe", True):
            obs["frames"] = {"cam": "first"}
        return {
            "observation": obs,
            "layout_hash": "l",
            "start_state_hash": "h",
            "instruction": "go",
            "prefix_steps": 0,
            "injected": None,
            "pair": None,
        }


def test_counterfactual_roots_and_cache_release():
    a, b = Sim(), Sim()
    profile = get_sim_adapter()
    coord = SameStartCoordinator(profile, [JOB] * 8)
    first = coord.start(a, JOB)
    first["observation"]["state"]["q"].clear()
    for env in [a, b, b, b, b, b, b]:
        other = coord.start(env, JOB)
        assert other["observation"]["frames"] == {"cam": "first"}
        assert other["observation"]["state"]["q"] == [1]
    assert [m for m, _ in a.calls] == ["start", "snapshot", "restore"]
    assert [m for m, _ in b.calls] == ["start", "snapshot"] + ["restore"] * 5
    assert a.calls[0][1]["observe"] and not b.calls[0][1]["observe"]
    assert not coord.pending and not coord.remaining
    coord = SameStartCoordinator(profile, [JOB, dict(JOB, seed=1), JOB])
    coord.start(a, JOB)
    coord.start(a, dict(JOB, seed=1))
    coord.start(a, JOB)
    assert a.calls[-2][0] == "start" and not a.calls[-2][1]["observe"]


@pytest.mark.parametrize("field", ["instruction", "prefix_steps", "pair", "injected", "layout_hash", "state"])
def test_reject_mismatching_siblings(field):
    coord = SameStartCoordinator(get_sim_adapter(), [JOB, JOB])
    coord.start(Sim(), JOB)
    env = Sim()
    rpc = env._call

    def mismatch(method, params):
        reply = rpc(method, params)
        if method == "start":
            target = reply["observation"] if field == "state" else reply
            target[field] = "different"
        return reply

    env._call = mismatch
    with pytest.raises(ValueError, match="same-start"):
        coord.start(env, JOB)
    assert not coord.pending


def test_counterfactual_failure_wakes_waiters():
    coord = SameStartCoordinator(get_sim_adapter(), [JOB] * 8)
    failure = RuntimeError("broken reset")
    rpc = Mock(side_effect=failure)
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(coord.start, SimpleNamespace(_call=rpc), JOB) for _ in range(8)]
        assert all(f.exception(timeout=5) is failure for f in futures)
    assert rpc.call_count == 1 and not coord.pending


def test_observe_guards_and_light():
    from wmllm.env.robotwin.generate_worker import GenerateWorker

    sim = GenerateWorker()
    sim.adapter = get_sim_adapter("robotwin", **ALOHA)
    sim.worker = SimpleNamespace(_task_env=SimpleNamespace(crazy_random_light=True))
    sim.active = True
    with pytest.raises(RuntimeError, match="crazy_random_light"):
        sim.rpc_execute(actions=[{}], observe=False)
    for kwargs in ({"observe": 0}, {"capture_states": 1}, {"final": "no"}):
        with pytest.raises(ValueError):
            sim.rpc_execute(actions=[{}], **kwargs)
    sim._hash = Mock(return_value="hash")
    sim._frames = Mock(return_value={})
    with pytest.raises(RuntimeError, match="camera"):
        sim.rpc_observe()
    sim._hash.side_effect = ["before", "after"]
    with pytest.raises(RuntimeError, match="changed"):
        sim.rpc_observe()


def test_collect_and_render_states(tmp_path, monkeypatch, capsys):
    """Exercise both CLIs and the Python APIs without a model connection."""
    from wmllm.dataset.cot.audit import generate as audit

    source, dest = tmp_path / "source", tmp_path / "out"
    jobs = [dict(JOB, id=str(i), seed=62506 + i) for i in range(3)]
    step = {"op": "generate", "model": MODEL, "max_turns": 1, "jobs": jobs}
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"steps": [step]}))
    action = {"left_arm": {"x": 1}}
    teacher = {"actions": [action], "predicted_outcomes": None, "kind": "action"}
    profile = get_sim_adapter()
    image = b"\xff\xd8frame\xff\xd9"
    frames = dict.fromkeys(profile.cameras, base64.b64encode(image).decode())
    state = {
        f"{side}_{part}": dict.fromkeys(keys, 0)
        for side in ("left", "right")
        for part, keys in (("arm", ("x", "y", "z", "roll", "pitch", "yaw")), ("gripper", ("width",)))
    }
    rendered = []

    class Local:
        def close(self):
            pass

        def _call(self, method, params):
            if method == "layouts":
                return {str(s): sha256_hex(str(s)) for s in params["seeds"]}
            if method == "render_state":
                rendered.append(params["seed"])
                digest = params["expected_state_hash"]
                assert params["state_blob"]["private"] == digest
                return {"state": state, "frames": frames, "state_hash": digest}
            assert params["capture_states"] is True
            if method == "start":
                self.seed = params["seed"]
                self.start = sha256_hex(str(self.seed))
                return {
                    "instruction": "move the left arm",
                    "start_state_hash": self.start,
                    "layout_hash": self.start,
                    "prefix_steps": 0,
                    "pair": None,
                    "injected": None,
                    "state_blob": {"private": self.start},
                    "observation": {"state": state, "frames": frames, "state_hash": self.start},
                }
            assert method == "execute"
            digest = sha256_hex(self.start)
            return {
                "observation": {"state": state, "frames": frames, "state_hash": digest},
                "task_success": self.seed != 62507,
                "stop_state_hash": digest,
                "feedback": {"status": "ok", "planned_steps": 1, "executed_steps": 1, "skipped_steps": 0},
                "step_records": [
                    {
                        "advanced": True,
                        "end_state_hash": digest,
                        "start_state_hash": self.start,
                        "action": action,
                    }
                ],
                "waypoint_states": [
                    {
                        "branch": "primary",
                        "step_index": 1,
                        "state_blob": {"private": digest},
                        "state_hash": digest,
                    }
                ],
            }

    def decide(req, *args, **kwargs):
        assert "private" not in repr(req)
        return teacher

    factory = Mock(side_effect=lambda *a, **kw: Local())
    monkeypatch.setattr(generate, "simulator", factory)
    monkeypatch.setattr(generate, "decide", decide)
    monkeypatch.setattr(audit, "export", lambda *a, **kw: None)
    monkeypatch.setattr(
        generate, "create_invoker", lambda *a, **kw: SimpleNamespace(backend="local", mode="single_call")
    )
    generate._layouts.cache_clear()
    try:
        generate.main(
            [
                "collect",
                "--recipe",
                str(recipe),
                "--out",
                str(source),
                "--workers",
                "2",
                "--allow-models",
                "--save-state-trajectories",
            ]
        )
    finally:
        generate._layouts.cache_clear()
    rows = list(iter_jsonl(source / STATES))
    assert [(r["episode_id"], r["turn"], r["step_index"], r["action"]) for r in rows] == [
        (str(i), j, j, action if j else None) for i in range(3) for j in range(2)
    ]
    turns = source / "turns.jsonl"
    assert not any(s in turns.read_text() for s in ("state_blob", "waypoint_states", "private"))
    factory.reset_mock()
    monkeypatch.setattr(generate, "create_invoker", lambda *a, **kw: pytest.fail("unexpected model"))
    opts = {"source": source, "workers": 2, "sim_gpus": "1,7"}
    assert preview_render_states(opts)["waypoints"] == 6
    args = [
        "render_states",
        "--source",
        str(source),
        "--accepted-only",
        "--workers",
        "2",
        "--sim-gpus",
        "1,7",
    ]
    generate.main([*args, "--preview"])
    assert json.loads(capsys.readouterr().out)["waypoints"] == 4
    factory.assert_not_called()
    generate.main([*args, "--out", str(dest)])
    manifest = json.loads((dest / "render_manifest.json").read_bytes())
    assert manifest["live_calls"] == 0 and manifest["images"] == 1
    assert sorted(rendered) == [62506, 62506, 62508, 62508]
    assert (dest / "images" / f"{sha256_hex(image)}.jpg").read_bytes() == image
    points = list(iter_jsonl(dest / "waypoint_observations.jsonl"))
    assert [p["episode_id"] for p in points] == ["0", "0", "2", "2"]
    assert all("state_blob" not in p and p["frames"].keys() == profile.cameras.keys() for p in points)
    factory.reset_mock()
    with pytest.raises(ValueError, match="outside"):
        render_state_trajectories(opts, source / "nested")
    turns.write_text(turns.read_text().replace(rows[1]["state_hash"], "0" * 64))
    with pytest.raises(ValueError, match="hash"):
        render_state_trajectories(opts, tmp_path / "bad")
    path = source / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["state_hashes"]["turns.jsonl"] = file_sha256(turns)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Waypoint"):
        render_state_trajectories(opts, tmp_path / "bad")
    factory.assert_not_called()


def test_trossen_headless_inputs_and_invalidation():
    import subprocess

    from wmllm.real2sim import mujoco_environment

    # Inspect native controller inputs without exposing privileged mutators on the RPC server.
    script = """
from wmllm.env.bimanual_code.generate_worker import GenerateWorker
sim = GenerateWorker()
scene = dict(scenario="hold_and_pull", seed=61004, observe=False)
def forbidden():
    raise AssertionError("unexpected frame")
sim._frames = forbidden
try:
    sim.rpc_start(**scene)
    engine = sim.engine
    engine.data.xfrc_applied[1, 1] = 0.125
    engine.data.qfrc_applied[0] = 0.125
    engine.model.actuator_gainprm[0, 0] += 1
    engine.model.actuator_biasprm[0, 1] -= 1
    root = sim.rpc_snapshot()
    engine.data.xfrc_applied[:] = 0
    engine.data.qfrc_applied[:] = 0
    engine.model.actuator_gainprm[:] = 0
    engine.model.actuator_biasprm[:] = 0
    assert engine.state_hash() != root["state_hash"]
    sim.rpc_restore(snapshot_id=root["snapshot_id"])
    assert engine.state_hash() == root["state_hash"]
    sim.rpc_start(**scene)
    run = sim.rpc_execute(actions=[{"left_arm":{"x":1}}, {"left_arm":{"x":-1}},
                                   {"left_gripper":{"width":8.8}}], observe=False, capture_states=True)
    assert [p["step_index"] for p in run["waypoint_states"]] == [1,2]
    assert [p["state_hash"] for p in run["waypoint_states"]] == [
        r["end_state_hash"] for r in run["step_records"] if r["advanced"]]
    for reset in ("start", "layouts", "close"):
        key = sim.rpc_snapshot()["snapshot_id"]
        if reset == "start":
            sim.rpc_start(**scene)
        elif reset == "layouts":
            sim.rpc_layouts(scenario=scene["scenario"], seeds=[61004])
        else:
            sim.close()
        try:
            sim.rpc_restore(snapshot_id=key)
        except KeyError:
            pass
        else:
            raise AssertionError("stale snapshot")
        if reset == "layouts":
            sim.rpc_start(**scene)
finally:
    sim.close()
"""
    python = get_sim_adapter().python_executable
    subprocess.run([python, "-c", script], env=mujoco_environment(python), check=True, timeout=60)
