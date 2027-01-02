"""Isolated Trossen collection RPCs. Ordinary evaluation has no reference access."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace

from wmllm.api.protocol import (
    EefDeltaProtocol,
    compose_arm_step,
    quat_xyzw_to_euler_xyz,
)
from wmllm.dataset.cot.core.codec import canonical_json, sha256_hex
from wmllm.dataset.cot.validation.generate import (
    STARTS,
    measured_outcome,
    validate_feedback,
)
from wmllm.env.bimanual_code.continuation import (
    advance_checkpoint,
    execute_suffix,
    prepare_recovery,
    repair_goal,
)
from wmllm.env.bimanual_code.env import layout_key
from wmllm.env.libero._generation import StatefulWorker, _stalled
from wmllm.env.state_codec import require_bool


def _state(arms):
    data = {}
    for side, arm in arms.items():
        data[side + "_arm"] = dict(
            zip(
                ("x", "y", "z", "roll", "pitch", "yaw"),
                [*(v / 10 for v in arm.position_mm), *quat_xyzw_to_euler_xyz(arm.quaternion_xyzw)],
            )
        )
        data[side + "_gripper"] = {"width": arm.carriage_mm / 5}
    return data


class GenerateWorker(StatefulWorker):
    def __init__(self):
        super().__init__()
        self.engine = None
        self.protocol = EefDeltaProtocol(action_mode="actions", include_subtask=False, max_steps_per_turn=24)

    def close(self):
        self._invalidate()
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _reset(self, scenario, seed):
        from .engine import HeadlessTrossenEngine
        from .scenarios import build_scenario_instance

        self.close()
        self.inst = build_scenario_instance(scenario, seed)
        self.engine = HeadlessTrossenEngine(
            list(self.inst.objects),
            table_rgba=self.inst.table_rgba,
            controller_mode="pose_6dof",
            physics_profile="assisted_v1",
        )
        self.pair = None
        self.suffix = self.suffix_origins = None
        state = self.engine.build_world_state().to_dict()
        return sha256_hex(canonical_json(layout_key(scenario, state)))

    def rpc_layouts(self, *, scenario, seeds):
        self._invalidate()
        return {str(seed): self._reset(scenario, seed) for seed in seeds}

    def _hash(self):
        return self.engine.state_hash()

    def _measurement(self):
        return _state(self.engine.arm_states())

    def _frames(self):
        return {f.camera: f.image_base64 for f in self.engine.render_cameras()}

    @property
    def _cameras(self):
        from .engine import CAMERA_ORDER

        return CAMERA_ORDER

    def _capture(self):
        return self.engine.canonical_snapshot()

    def _apply(self, state):
        self.engine.restore(state)

    def _snapshot(self):
        return self._capture(), deepcopy((self.pair, self.suffix, self.suffix_origins))

    def _restore(self, payload, drop):
        state, recovery = payload
        self._apply(state)
        self.pair, self.suffix, self.suffix_origins = deepcopy(recovery)

    def _prepare_render(self, scenario, seed, state):
        self._reset(scenario, seed)

    def rpc_start(
        self, *, scenario, seed, start="autonomous", checkpoint=None, intervention=None,
        observe=True, capture_states=False,
    ):
        from .scenarios import get_scenario_adapter

        self._invalidate()
        self._check_flags(observe, capture_states)
        if start not in STARTS:
            raise ValueError("Unknown start")
        layout = self._reset(scenario, seed)
        engine = self.engine
        prefix_steps = 0
        injected = None
        if start == "checkpoint_takeover":
            default = "first_skill" if len(self.inst.nominal_skills) > 1 else "before_grasp"
            prefix_steps = advance_checkpoint(engine, self.inst, checkpoint or default)
        if start == "failure_recovery":
            self.adapter = get_scenario_adapter(scenario)
            self.suffix, self.pair = prepare_recovery(engine, self.inst, self.adapter, intervention)
            self.suffix_origins = {
                side: tuple(arm.position_mm)
                for side, arm in engine.arm_states().items()
                if any(step[side] != ["wait"] for step in self.suffix["steps"])
            }
        initial = engine.state_hash()
        if start == "feedback_self_correction":
            # A legal delta from the open initial state exceeds physical travel.
            injected = self._execute([{"left_gripper": {"width": 8.8}}], final=False)
            if injected["feedback"]["status"] != "error" or initial != engine.state_hash():
                raise RuntimeError("Expected atomic physical rejection")
        self.active = True
        return {
            **self._initial_state(capture_states),
            "instruction": self.inst.instruction,
            "layout_hash": layout,
            "start_state_hash": initial,
            "observation": self._observe(observe),
            "prefix_steps": prefix_steps,
            "pair": deepcopy(self.pair),
            "injected": injected,
        }

    def _execute(self, actions, final, observe=True, capture_states=False):
        from .scenarios import evaluate_scenario_goal

        engine = self.engine
        if self.pair and "C" in self.pair:
            raise ValueError("Recovery comparison already finalized")
        batch = self.protocol.parse_response(json.dumps({"actions": actions}, separators=(",", ":")))
        records, failed, waypoints = [], [], []
        status = "ok"
        for action, step in zip(actions, batch.steps):
            measured = engine.arm_states()
            before = _state(measured)
            target = _state(
                {
                    side: compose_arm_step(
                        arm, step[side], commanded_carriage_mm=engine._commanded_arms[side].carriage_mm
                    )
                    for side, arm in measured.items()
                }
            )
            t0 = engine.data.time
            start_hash = engine.state_hash()
            advanced, error = engine.execute_ee_delta_batch(replace(batch, steps=(step,)))
            ticks = round((engine.data.time - t0) / engine.model.opt.timestep)
            after = _state(engine.arm_states())
            if error:
                status = "error"
                failed = [error.split()[0]] if error.startswith(("left ", "right ")) else ["left", "right"]
            elif failed := _stalled(before, target, after, action):
                status = "stalled"
                error = "NO_PROGRESS"
            records.append(
                {
                    "action": action,
                    "before_state": before,
                    "target_state": target,
                    "after_state": after,
                    "measured_outcome": measured_outcome(before, after),
                    "physics_ticks": ticks,
                    "attempted": True,
                    "advanced": bool(advanced),
                    "completed": bool(advanced and not error),
                    "error_code": error,
                    "start_state_hash": start_hash,
                    "end_state_hash": engine.state_hash(),
                    "commanded_state": _state(engine._commanded_arms),
                }
            )
            if capture_states and advanced:
                waypoints.append(self._waypoint(len(records), records[-1]["end_state_hash"]))
            if error:
                break
        # A release can satisfy the goal before a planned retreat or hold.
        success, progress, _ = evaluate_scenario_goal(engine, self.inst)
        executed = sum(r["advanced"] for r in records)
        feedback = {
            "status": status,
            "planned_steps": len(actions),
            "executed_steps": executed,
            "skipped_steps": len(actions) - executed,
            "measured_outcome": records[-1]["measured_outcome"],
        }
        if failed:
            feedback["failed_arms"] = failed
        result = {
            "step_records": records,
            "feedback": validate_feedback(feedback),
            "measured_outcomes": [r["measured_outcome"] for r in records if r["advanced"]],
            "stop_state_hash": engine.state_hash(),
            "stage_progress": float(progress),
        }
        if self.pair:
            stop = result["stop_state_hash"]
            stage_met = success or repair_goal(engine, self.inst, self.adapter)
            self.pair["R"].update(stage_goal_met=bool(stage_met), end_state_hash=stop)
            # Relative waypoints only remain applicable while the relevant wrists
            # are near their original anchors. Otherwise let the teacher continue.
            anchored = all(
                math.dist(position, engine.arm_states()[side].position_mm) <= 15
                for side, position in self.suffix_origins.items()
            )
            # In-place release seats a rod. Actually execute the frozen withdrawal
            # unless the teacher already withdrew the wrist.
            withdrawal = self.inst.scenario_name == "handover_reorient" and anchored
            if success and not withdrawal:
                self.pair["C"] = {
                    "mode": "teacher_end_to_end",
                    "remaining_plan_id": None,
                    "start_state_hash": stop,
                    "end_state_hash": stop,
                    "error_code": None,
                    "task_success": True,
                }
            elif anchored and stage_met and status == "ok":
                result["observation"] = self._observe(observe)
                continuation = execute_suffix(engine, self.inst, self.adapter, self.suffix)
                self.pair["C"] = dict(continuation, mode="paired_recovery")
                result["c_observation"] = self._observe(observe)
                if capture_states:
                    waypoints.append(self._waypoint(len(records) + 1, continuation["end_state_hash"], "C"))
                success = continuation["task_success"]
            result["pair"] = deepcopy(self.pair)
        if capture_states:
            result["waypoint_states"] = waypoints
        result["task_success"] = bool(success)
        return result

    def rpc_execute(self, *, actions, final=False, observe=True, capture_states=False):
        self._check_flags(observe, capture_states)
        require_bool("final", final)
        if not self.active:
            raise ValueError("Expected an active episode")
        result = self._execute(actions, final, observe, capture_states)
        if "observation" not in result:
            result["observation"] = self._observe(observe)
        return result


if __name__ == "__main__":
    from wmllm.env.rpc.server import StdioJsonRpcServer

    raise SystemExit(StdioJsonRpcServer(GenerateWorker).serve_forever())
