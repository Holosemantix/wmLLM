"""LIBERO-90 generation via the trusted native state loader and Panda OSC_POSE."""

import os
import random
import sys
from copy import deepcopy

from wmllm.api.types import ArmState
from wmllm.dataset.cot.core.codec import sha256_hex
from wmllm.dataset.cot.sim_adapters import get_sim_adapter
from wmllm.env.robotwin.worker import _encode_rgb_jpeg_b64
from wmllm.env.rpc.server import StdioJsonRpcServer
from wmllm.eval.benchmarks.adapters import libero

from ._generation import AutonomousWorker


class GenerateWorker(AutonomousWorker):
    adapter = get_sim_adapter("libero")
    env = None
    task = None

    def _bind(self, scenario, seed, start, *, suite, task_id):
        self.adapter.validate_job(
            {
                "scenario": scenario,
                "seed": seed,
                "start": start,
                "suite": suite,
                "task_id": task_id,
            }
        )
        self.task_id = task_id

    def _layout(self, scenario, seed):
        if self.task is None or self.task.name != scenario:
            task, states = libero.task_data("libero_90", f"libero_90:{self.task_id}")
            if task.name != scenario or task.problem_folder != "libero_90":
                raise ValueError("LIBERO task binding mismatch")
            self.task, self.states = task, states
        index = seed % len(self.states)
        # Hash the actual native initial state. Seeds wrapping the state bank must collide.
        self.initial = self.states[index]
        return sha256_hex(self.initial.tobytes())

    def _reset(self, scenario, seed):
        self.close()
        layout = self._layout(scenario, seed)
        self.instruction = self.task.language
        index = seed % len(self.states)
        random.seed(index)
        self.env = libero.create_env(self.task, index, use_camera_obs=False)
        self.env.set_init_state(self.initial)
        for _ in range(libero.WARMUP):
            self.env.step(libero.NOOP)
        return layout

    def _hash(self):
        data = self.env.sim.data
        return sha256_hex(
            self.env.get_sim_state().tobytes()
            + data.ctrl.tobytes()
            + data.qacc_warmstart.tobytes()
        )

    def _capture(self):
        env = self.env
        robot, sim = env.robots[0], env.sim
        return {
            "sim": env.get_sim_state().copy(),
            "inputs": {
                k: getattr(sim.data, k).copy()
                for k in ("ctrl", "qacc_warmstart", "act", "qfrc_applied", "xfrc_applied")
                if hasattr(sim.data, k)
            },
            "poses": {k: getattr(sim.data, k).copy() for k in self._poses},
            "site_rgba": sim.model.site_rgba.copy(),
            "gripper": deepcopy(robot.gripper.current_action),
            "controller": {
                k: deepcopy(getattr(robot.controller, k)) for k in ("goal_pos", "goal_ori", "initial_joint")
            },
            "clock": (env.env.timestep, env.env.cur_time, env.env.done),
        }

    def _apply(self, state):
        env = self.env
        robot, sim = env.robots[0], env.sim
        sim.set_state_from_flattened(state["sim"])
        inputs = state["inputs"]
        for name in ("ctrl", "act", "qfrc_applied", "xfrc_applied"):
            if name in inputs:
                getattr(sim.data, name)[:] = inputs[name]
        sim.model.site_rgba[:] = state["site_rgba"]
        sim.forward()
        sim.data.qacc_warmstart[:] = inputs["qacc_warmstart"]
        for name in self._poses:
            getattr(sim.data, name)[:] = state["poses"][name]
        robot.gripper.current_action = deepcopy(state["gripper"])
        for name in ("goal_pos", "goal_ori", "initial_joint"):
            setattr(robot.controller, name, deepcopy(state["controller"][name]))
        robot.controller.new_update = True
        env.env.timestep, env.env.cur_time, env.env.done = state["clock"]

    def _arms(self):
        robot = self.env.robots[0]
        data = self.env.sim.data
        xyz = data.site_xpos[robot.eef_site_id]
        w, x, y, z = data.get_body_xquat(robot.robot_model.eef_name)
        finger, opposite = data.qpos[robot._ref_gripper_joint_pos_indexes]
        carriage = max(0.0, min(40.0, float(finger - opposite) * 500))
        return {
            "arm": ArmState(tuple(float(v) * 1000 for v in xyz), (x, y, z, w), carriage)
        }

    def _frames(self):
        return {
            key: _encode_rgb_jpeg_b64(
                self.env.sim.render(
                    width=256,
                    height=256,
                    camera_name=name,
                )[::-1]
            )[0]
            for key, name in (
                ("agentview", "agentview"),
                ("eye_in_hand", "robot0_eye_in_hand"),
            )
        }

    def _advance(self, batch, targets, final):
        import numpy as np
        from scipy.spatial.transform import Rotation

        env = self.env
        robot = env.robots[0]
        target = targets["arm"]
        goal = Rotation.from_quat(target.quaternion_xyzw)
        t0 = env.sim.data.time
        if any(c.kind == "grip" for c in batch.steps[0]["arm"]):
            # Panda integrates the sign of the last OSC channel into two position
            # setpoints. Set the calibrated drive reference once and send hold (0).
            fraction = target.carriage_mm / 20 - 1
            robot.gripper.current_action = np.array([fraction, -fraction])
        for _ in range(24):
            arm = self._arms()["arm"]
            move = np.subtract(target.position_mm, arm.position_mm) / 1000
            turn = (goal * Rotation.from_quat(arm.quaternion_xyzw).inv()).as_rotvec()
            control = np.clip(np.r_[move, turn] / robot.controller.output_max, -1, 1)
            env.step(np.r_[control, 0.0])
            if (
                env.sim.data.time - t0 >= 0.25
                and np.linalg.norm(move) < 0.0005
                and np.linalg.norm(turn) < 0.005
                and abs(arm.carriage_mm - target.carriage_mm) < 0.3
            ):
                break
        self.success = env.check_success()
        return round((env.sim.data.time - t0) / env.sim.model.opt.timestep)

    def close(self):
        self._invalidate()
        if self.env is not None:
            self.env.close()
            self.env = None


def _worker_env():
    # Native loaders resolve LD_LIBRARY_PATH at process startup. Reuse evaluation's
    # private OSMesa, config and cache paths without touching the parent process.
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", "")
    env.setdefault("LP_NUM_THREADS", "2")
    libero.worker_env("libero_90", env)
    return env


if __name__ == "__main__":
    if not sys.argv[1:]:
        os.execve(
            sys.executable, [sys.executable, "-m", __spec__.name, "--configured"], _worker_env()
        )
    StdioJsonRpcServer(GenerateWorker).serve_forever()
