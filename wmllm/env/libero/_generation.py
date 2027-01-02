"""Shared autonomous RPC boundary for the isolated P1 workers (no simulator imports)."""

import math
from dataclasses import replace

from wmllm.api.protocol import compose_arm_step
from wmllm.dataset.cot.validation.generate import (
    compact,
    measured_outcome,
    validate_feedback,
)
from wmllm.env.state_codec import (
    SnapshotStore,
    decode_portable,
    encode_portable,
    require_bool,
)


class Rejected(ValueError):
    """A preflight rejection, before the controller advances either arm."""

    def __init__(self, code, sides):
        super().__init__(code)
        self.sides = list(sides)


def _stalled(before, target, after, action):
    """Detect a significant command with no progress. A loaded clamp can remain shut."""
    failed = []
    for part, fields in action.items():
        for key, delta in fields.items():
            if key == "width" and delta < 0:
                continue
            angular = key in ("roll", "pitch", "yaw")
            threshold = 0.1 if angular else 0.5
            if abs(delta) < threshold:
                continue
            error = target[part][key] - after[part][key]
            if angular:
                error = math.remainder(error, math.tau)
            if abs(error) >= 0.95 * abs(delta) and abs(after[part][key] - before[part][key]) < threshold / 5:
                failed.append(part.split("_")[0])
    return sorted(set(failed))


class StatefulWorker:
    """Generation-only state lifecycle shared by autonomous and recovery workers."""

    def __init__(self):
        self.snapshots = SnapshotStore()
        self.active = self.success = False
        self._render_key = None

    def _invalidate(self):
        self.snapshots.clear()
        self._render_key = None
        self.active = False

    def _check_flags(self, observe, capture_states):
        require_bool("observe", observe)
        require_bool("capture_states", capture_states)

    def _observe(self, observe=True):
        digest = self._hash()
        result = {}
        if observe:
            frames = self._frames()
            if digest != self._hash():
                raise RuntimeError("Rendering changed physical state")
            if frames.keys() != set(self._cameras) or not all(frames.values()):
                raise RuntimeError("Missing camera evidence")
            result["frames"] = frames
        return {"state": self._measurement(), **result, "state_hash": digest}

    def rpc_observe(self):
        return self._observe()

    def _initial_state(self, capture):
        return {"state_blob": encode_portable(self._capture())} if capture else {}

    def _waypoint(self, index, digest, branch="primary"):
        return {
            "step_index": index,
            "branch": branch,
            "state_hash": digest,
            "state_blob": encode_portable(self._capture()),
        }

    def _snapshot(self):
        return self._capture()

    def _restore(self, payload, drop):
        self._apply(payload)

    def rpc_snapshot(self):
        if not self.active:
            raise ValueError("Expected an active episode")
        return self.snapshots.put(self._hash(), (self._snapshot(), self.success))

    def rpc_restore(self, *, snapshot_id, drop=False, observe=False):
        self._check_flags(observe, False)
        expected, (payload, success) = self.snapshots.get(snapshot_id, drop=drop)
        self.active = False
        self._restore(payload, drop)
        actual = self.snapshots.verify_hash(self._hash(), expected)
        result = {"restored": True, "state_hash": actual}
        if observe:
            result["observation"] = self._observe()
        self.active, self.success = True, success
        return result

    def rpc_render_state(self, *, state_blob, scenario, seed, expected_state_hash, **binding):
        previous = self._render_key
        self._invalidate()
        if not isinstance(state_blob, dict):
            raise TypeError("Expected portable state")
        state = decode_portable(state_blob)
        if not isinstance(state, dict):
            raise TypeError("Expected a simulator state mapping")
        # Consecutive waypoints share static assets. Only reuse a scene after a
        # verified offline render, never across start, layouts, close or failure.
        key = compact([scenario, seed, binding, state.get("actual_seed")])
        if key != previous:
            self._prepare_render(scenario, seed, state, **binding)
        self._apply(state)
        self.snapshots.verify_hash(self._hash(), expected_state_hash)
        observation = self._observe()
        self._render_key = key
        return observation


class AutonomousWorker(StatefulWorker):
    # MuJoCo can end on mj_step. Visible poses still belong to the last
    # pre-integration frame and also seed the next relative OSC command.
    _poses = (
        "xpos",
        "xquat",
        "xmat",
        "geom_xpos",
        "geom_xmat",
        "site_xpos",
        "site_xmat",
        "cam_xpos",
        "cam_xmat",
        "light_xpos",
        "light_xdir",
    )

    def _prepare_render(self, scenario, seed, state, **binding):
        self._bind(scenario, seed, "autonomous", **binding)
        self._reset(scenario, seed)

    def rpc_layouts(self, *, scenario, seeds, **binding):
        self._invalidate()
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("Expected a nonempty list of seeds")
        for seed in seeds:
            self._bind(scenario, seed, "autonomous", **binding)
        return {str(seed): self._layout(scenario, seed) for seed in seeds}

    def _layout(self, scenario, seed):
        return self._reset(scenario, seed)

    def rpc_start(
        self,
        *,
        scenario,
        seed,
        start="autonomous",
        observe=True,
        capture_states=False,
        **binding,
    ):
        self._invalidate()
        self._check_flags(observe, capture_states)
        self._bind(scenario, seed, start, **binding)
        layout = self._reset(scenario, seed)
        self.protocol = self.adapter.protocol("actions", 24, False)
        observation = self._observe(observe)
        self.active = True
        self.success = False
        return {
            **self._initial_state(capture_states),
            "instruction": self.instruction,
            "layout_hash": layout,
            "start_state_hash": observation["state_hash"],
            "observation": observation,
            "prefix_steps": 0,
            "pair": None,
            "injected": None,
        }

    @property
    def _cameras(self):
        return self.adapter.cameras

    def _measurement(self):
        return self.adapter.measurement(self._arms())

    def _targets(self, arms, step):
        targets = {}
        scale = self.adapter.gripper_width_scale
        for side, arm in arms.items():
            try:
                targets[side] = compose_arm_step(
                    arm,
                    step[side],
                    gripper_width_scale=scale,
                    max_carriage_mm=self.adapter.width_cm * 10 / scale,
                )
            except ValueError as exc:
                raise Rejected("OUT_OF_RANGE", [side]) from exc
        return targets

    def rpc_execute(self, *, actions, final=False, observe=True, capture_states=False):
        self._check_flags(observe, capture_states)
        if not self.active or type(final) is not bool:
            raise ValueError("Expected an active episode and a boolean final flag")
        batch = self.protocol.parse_response(compact({"actions": actions}))
        records, waypoints = [], []
        status = "ok"
        for index, (action, step) in enumerate(zip(actions, batch.steps, strict=True), 1):
            start = self._hash()
            arms = self._arms()
            before = self.adapter.measurement(arms)
            target = before
            error = None
            try:
                targets = self._targets(arms, step)
                target = self.adapter.measurement(targets)
                ticks = self._advance(
                    replace(batch, steps=(step,)),
                    targets,
                    final and index == len(actions),
                )
            except Rejected as exc:
                ticks, status, error, failed = 0, "error", str(exc), exc.sides
            after = self.adapter.measurement(self._arms())
            if not error and (failed := _stalled(before, target, after, action)):
                if self.adapter.arms == ("arm",):
                    failed = ["arm"]
                status, error = "stalled", "NO_PROGRESS"
            records.append(
                {
                    "action": action,
                    "before_state": before,
                    "target_state": target,
                    "after_state": after,
                    "measured_outcome": measured_outcome(before, after),
                    "physics_ticks": ticks,
                    "attempted": True,
                    "advanced": ticks > 0,
                    "completed": ticks > 0 and not error,
                    "error_code": error,
                    "start_state_hash": start,
                    "end_state_hash": self._hash(),
                    "commanded_state": target if ticks else before,
                }
            )
            if capture_states and ticks:
                waypoints.append(self._waypoint(index, records[-1]["end_state_hash"]))
            if error:
                break
        outcomes = [r["measured_outcome"] for r in records if r["advanced"]]
        feedback = {
            "status": status,
            "planned_steps": len(actions),
            "executed_steps": len(outcomes),
            "skipped_steps": len(actions) - len(outcomes),
            "measured_outcome": records[-1]["measured_outcome"],
        }
        if status != "ok":
            feedback["failed_arms"] = failed
        observation = self._observe(observe)
        self.active = not (self.success or final)
        return {
            **({"waypoint_states": waypoints} if capture_states else {}),
            "step_records": records,
            "feedback": validate_feedback(feedback, profile=self.adapter),
            "measured_outcomes": outcomes,
            "stop_state_hash": observation["state_hash"],
            "observation": observation,
            "task_success": bool(self.success),
            "stage_progress": float(self.success),
        }
