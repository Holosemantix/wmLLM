"""RoboTwin interactive safety and feedback, without a simulator installation."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from wmllm.api.types import ActionBatch, ActionChunk, ParsedCommand, TaskSpec
from wmllm.env.robotwin.worker import RoboTwinWorkerBackend


def _plan(pose):
    if pose[0] > 1:
        return {"status": "Fail"}
    return {
        "status": "Success",
        "position": np.ones((2, 1)),
        "velocity": np.zeros((2, 1)),
    }


def _grip(start, end):
    return {
        "num_step": 3,
        "per_step": (end - start) / 3,
        "result": np.linspace(start, end, 3),
    }


@pytest.fixture
def worker(tmp_path, monkeypatch):
    # The simulator's public observation contains drive targets. Physical joints differ.
    entity = SimpleNamespace(
        get_active_joints=lambda: ["finger", "joint"], get_qpos=lambda: [0.034, 0.25]
    )
    robot = SimpleNamespace()
    raw = {"endpose": {}, "joint_action": {}}
    for side in ("left", "right"):
        raw["endpose"][side + "_endpose"] = [0, 0, 0, 1, 0, 0, 0]
        raw["endpose"][side + "_gripper"] = 1
        raw["joint_action"][side + "_arm"] = [1]
        setattr(robot, side + "_entity", entity)
        setattr(robot, side + "_arm_joints", ["joint"])
        setattr(robot, side + "_gripper", [("finger", 1, 0)])
        setattr(robot, side + "_gripper_scale", [-0.01, 0.045])
        setattr(robot, side + "_plan_path", _plan)
        setattr(robot, side + "_plan_grippers", _grip)
        setattr(robot, "get_" + side + "_gripper_val", lambda: 1)
        setattr(robot, "get_" + side + "_arm_jointState", lambda: [1, 1])

    calls = []
    env = SimpleNamespace(
        robot=robot,
        setup_demo=lambda **kwargs: setattr(env, "step_lim", 5),
        take_action_cnt=0,
        get_obs=lambda: raw,
        get_arm_pose=lambda side: raw["endpose"][side + "_endpose"],
        check_success=lambda: True,
        scene=SimpleNamespace(step=lambda: calls.append("tick"), get_timestep=lambda: 0.004),
        take_dense_action=lambda controls, save_freq: calls.append(controls),
    )
    monkeypatch.setitem(sys.modules, "envs.synthetic", SimpleNamespace(synthetic=lambda: env))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    backend = RoboTwinWorkerBackend(tmp_path)
    monkeypatch.setattr(backend, "_load_task_args", lambda name, config: ({}, 10))
    return backend, env, calls


def _task(**kwargs):
    return TaskSpec("synthetic", "custom goal", "robotwin", init_kwargs=kwargs)


def _batch(*steps):
    return ActionBatch("", None, steps)


_LIFT = ParsedCommand("move", "z", 5, "mm")
_FAR = ParsedCommand("move", "x", 1500, "mm")
_CLOSE = ParsedCommand("grip", None, -5, "mm")


def test_default_benchmark_still_stops_on_success(worker):
    backend, _, calls = worker
    obs = backend.reset(_task())
    assert obs.arms["left"].carriage_mm == 44
    outcome = backend.step(_batch({"left": [_LIFT]}))
    assert outcome.terminated and outcome.success and not outcome.executed_steps
    assert "plans" not in outcome.info and not calls


def test_custom_goal_uses_measured_joints_and_stops_at_rejected_waypoint(worker):
    backend, _, calls = worker
    obs = backend.reset(_task(interactive=True))
    assert obs.arms["left"].carriage_mm == pytest.approx(34)
    assert obs.arms["left"].qpos == (0.25,)
    batch = _batch(
        {"left": [_LIFT, _CLOSE]},
        {"left": [_FAR], "right": [_LIFT, _CLOSE]},
        {"right": [_LIFT]},
    )
    outcome = backend.step(ActionChunk.from_batch(batch))
    assert not outcome.terminated and outcome.success is None
    assert outcome.executed_steps == 1 and len(calls) == 1
    assert calls[0]["left_gripper"]["result"][-1] == pytest.approx((0.029 + 0.01) / 0.055)
    assert calls[0]["right_gripper"] is None
    assert "左臂" in outcome.execution_error
    assert outcome.info["plans"] == [
        {"left": "Success", "right": "Hold"},
        {"left": "Fail", "right": "Success"},
    ]
    assert outcome.observation.step_index == 2
    assert outcome.observation.timestamp_s == pytest.approx(0.012)
    retry = backend.step(_batch({"right": [_LIFT]}))
    assert retry.executed_steps == 1 and not retry.execution_error
    assert retry.observation.timestamp_s == pytest.approx(0.020)


@pytest.mark.parametrize(("limit", "expected"), [(2, 2), (8, 5)])
def test_waits_advance_physics_and_obey_both_limits(worker, limit, expected):
    backend, _, calls = worker
    backend.reset(_task(interactive=True, step_lim=limit))
    wait = {"left": [ParsedCommand("wait", None, 0, "")]}
    result = backend.step(_batch(*([wait] * 10)))
    assert result.truncated and result.executed_steps == expected
    assert result.observation.timestamp_s == pytest.approx(expected * 0.004)
    assert backend.step(_batch(wait)).executed_steps == 0
    assert calls == ["tick"] * expected


def test_invalid_trajectory_or_vector_never_moves_the_other_arm(worker):
    backend, env, calls = worker
    backend.reset(_task(interactive=True, step_lim=1))
    env.robot.right_plan_path = lambda pose: {
        **_plan(pose),
        "velocity": np.full((2, 1), np.nan),
    }
    assert backend.step(ActionChunk.from_vectors([[1, 2]])).execution_error
    result = backend.step(_batch({"left": [_CLOSE], "right": [_LIFT]}))
    assert result.execution_error and result.truncated
    assert result.info["plans"][0]["right"] == "Invalid trajectory"
    assert result.observation.timestamp_s == 0
    assert not calls


def test_world_axis_rotation_reaches_planner_in_wxyz_order(worker):
    backend, env, calls = worker
    backend.reset(_task(interactive=True))
    seen = []

    def capture(pose):
        seen.append(pose)
        return _plan(pose)

    env.robot.right_plan_path = capture
    turn = [ParsedCommand("rotate", axis, 90, "deg") for axis in ("roll", "pitch")]
    result = backend.step(_batch({"right": turn}))
    assert result.executed_steps == 1
    assert seen[0] == pytest.approx([0, 0, 0, 0.5, 0.5, 0.5, -0.5])
    assert calls[0]["left_arm"] is calls[0]["left_gripper"] is None


def test_final_sample_holds_the_drive_without_another_plan(worker):
    backend, _, calls = worker
    backend.reset(_task(interactive=True))
    action = ActionChunk.from_batch(_batch({"left": [_LIFT]}), metadata={"settle": True})
    outcome = backend.step(action)
    assert outcome.executed_steps == 1 and calls[1:] == ["tick"] * 100
    assert outcome.observation.timestamp_s == pytest.approx(0.408)
    rejected = backend.step(ActionChunk.from_batch(_batch({"left": [_FAR]}), metadata={"settle": True}))
    assert rejected.execution_error and len(calls) == 101


@pytest.mark.parametrize("interactive", [False, True])
def test_v7_worker_remeasures_on_second_step_and_preloads(worker, interactive):
    from wmllm.api.protocol import EefDeltaProtocol

    backend, env, calls = worker
    env.check_success = lambda: False
    backend.reset(_task(interactive=interactive))
    raw = env.get_obs()
    env.get_obs = Mock(return_value=raw)
    targets = []

    def measure_first_step():
        # The first target is 3 cm, but only 2 cm was physically achieved.
        raw["endpose"]["left_endpose"][0] = 0.02

    if interactive:
        def path(pose):
            targets.append(pose[0])
            measure_first_step()
            return _plan(pose)

        env.robot.left_plan_path = path
    else:
        def take_action(ee, action_type):
            assert action_type == "ee"
            env.take_action_cnt += 1
            targets.append(ee[0])
            calls.append(ee[7])
            measure_first_step()

        env.take_action = take_action
    batch = EefDeltaProtocol(embodiment="ALOHA").parse_response(
        '{"subtask":"Grasp","actions":[{"left_arm":{"x":3}},'
        '{"left_arm":{"x":1},"left_gripper":{"width":-8.8}}]}'
    )
    result = backend.step(ActionChunk.from_batch(batch))
    assert result.executed_steps == 2 and result.execution_error is None
    env.get_obs.assert_called_once_with()
    assert targets == pytest.approx([0.03, 0.03])
    drive = calls[-1]["left_gripper"]["result"][-1] if interactive else calls[-1]
    assert drive == 0


@pytest.mark.parametrize("interactive", [False, True])
def test_proprioception_matches_rendered_observation(worker, interactive):
    backend, env, _ = worker
    raw = env.get_obs()
    raw["observation"] = {"head_camera": {"rgb": np.zeros((3, 4, 3), dtype=np.uint8)}}
    raw["endpose"]["right_endpose"] = [0.1, -0.3, 0.8, 0.5, 0.5, -0.5, 0.5]
    raw["endpose"]["right_gripper"] = 0.25
    env.robot.get_right_gripper_val = lambda: 0.25
    env.robot.get_right_arm_jointState = lambda: [1, 0.25]
    full = backend.reset(_task(interactive=interactive))
    env.get_obs = Mock(side_effect=AssertionError("unexpected render"))
    measured = backend._extract_observation(include_frames=False)
    assert measured is backend._last_obs
    assert full.frames and measured.frames == ()
    assert measured.arms == full.arms
    assert measured.arms["right"].carriage_mm == pytest.approx(34 if interactive else 11)
    assert measured.arms["right"].qpos == ((0.25,) if interactive else (1.0,))


@pytest.mark.parametrize(
    "case,error",
    [("normal", None), ("reject", "PLANNING_FAILED"), ("stall", "NO_PROGRESS"), ("ur5", None), ("light", None)],
)
def test_generation_only_renders_final_observation(worker, case, error):
    from wmllm.dataset.cot.sim_adapters import get_sim_adapter
    from wmllm.env.robotwin.generate_worker import GenerateWorker
    from wmllm.eval.benchmarks.track_b.replay import state_digest

    backend, env, _ = worker
    raw = env.get_obs()
    sim = GenerateWorker()
    sim.worker = backend
    reverse = case == "ur5"
    sim.adapter = get_sim_adapter(
        "robotwin", embodiment="UR5" if reverse else "Aloha",
        width_cm=12 if reverse else 9, gripper_width_scale=2,
    )
    sim.protocol = sim.adapter.protocol("actions", 24, False)
    raw["observation"] = {name: {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)} for name in sim.adapter.cameras}
    env.get_obs = Mock(return_value=raw)
    env.crazy_random_light = int(case == "light")
    env.check_success = lambda: False
    env.eval_success = False
    lo, hi = env.robot.left_gripper_scale = (0.01, -0.06) if reverse else (-0.01, 0.045)
    pose = env.get_arm_pose("left")
    joints = [0.0, 0.25]
    env.robot.left_entity = SimpleNamespace(
        get_active_joints=lambda: ["finger", "joint"], get_qpos=lambda: joints
    )
    sim._hash = lambda: state_digest({"pose": pose, "joints": joints})

    def plan(target):
        if case == "reject" and env.take_action_cnt == 2:
            return {"status": "Fail"}
        path = _plan(target)
        path["position"][:, 0] = target[0]
        return path

    def advance(controls, save_freq):
        if case == "stall" and env.take_action_cnt == 2:
            return
        pose[0] = float(controls["left_arm"]["position"][-1, 0])
        if grip := controls["left_gripper"]:
            joints[0] = lo + (hi - lo) * float(grip["result"][-1])

    env.robot.left_plan_path = plan
    env.take_dense_action = advance
    actions = [
        {"left_arm": {"x": 1}, "left_gripper": {"width": -1}},
        {"left_arm": {"x": 2}},
        {"left_arm": {"x": -1}, "left_gripper": {"width": 1}},
    ]

    def execute(force_render):
        pose[0] = 0.0
        joints[0] = -0.034 if reverse else 0.034
        env.take_action_cnt = 0
        sim.obs = backend.reset(_task(interactive=True, takeover=True))
        sim.active = True
        env.get_obs.reset_mock()
        step = backend.step
        rendered = force_render or case == "light"

        def checked_step(batch, *, include_frames):
            result = step(batch, include_frames=force_render or include_frames)
            assert result.observation is backend._last_obs
            assert bool(result.observation.frames) == rendered
            assert env.get_obs.call_count == (env.take_action_cnt if rendered else 0)
            return result

        with patch.object(backend, "step", checked_step):
            result = sim.rpc_execute(actions=actions)
        assert env.get_obs.call_count == (len(result["step_records"]) if rendered else 0) + 1
        assert result["observation"]["frames"].keys() == sim.adapter.cameras.keys()
        return result

    actual = execute(False)
    assert actual == execute(True)
    records = actual["step_records"]
    assert len(records) == (2 if error else 3)
    assert records[-1]["error_code"] == error
    assert records[0]["measured_outcome"] == actions[0]
    assert records[0]["after_state"]["left_gripper"]["width"] == pytest.approx(5.8)
    assert records[1]["before_state"] == records[0]["after_state"]
