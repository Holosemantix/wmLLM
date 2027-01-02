"""Train-only PiPER collection with measured full openings and the retail judge."""

from copy import deepcopy
from dataclasses import replace

from wmllm.dataset.cot.sim_adapters import get_sim_adapter
from wmllm.env.libero._generation import AutonomousWorker, Rejected
from wmllm.env.robotwin.worker import _encode_rgb_jpeg_b64
from wmllm.env.rpc.server import StdioJsonRpcServer

from . import scene_config
from .layouts import digest


class GenerateWorker(AutonomousWorker):
    adapter = get_sim_adapter("inspatio_mujoco")
    worker = None

    def _bind(self, scenario, seed, start, *, split, batch, views, scene_digest=None):
        cfg = scene_config()
        if views != list(self.adapter.cameras):
            raise ValueError("Expected all three PiPER views")
        self.adapter.validate_job(
            {
                "scenario": scenario,
                "seed": seed,
                "start": start,
                "split": split,
                "batch": batch,
                "scene_digest": digest(cfg) if scene_digest is None else scene_digest,
            }
        )
        self.ref = cfg["scene_ref"], batch

    def _layout(self, scenario, seed):
        if self.worker is None:
            from .worker import PiperWorker

            worker = PiperWorker(bounded_ik=True)
            worker._load(*self.ref)
            self.worker = worker
        # The signed manifest specifies the geometry and physical perturbations.
        case = self.worker.cases[seed]
        return digest(
            {k: v for k, v in case.items() if k not in ("partition", "seed", "case_id")}
        )

    def _reset(self, scenario, seed):
        layout = self._layout(scenario, seed)
        worker = self.worker
        task = worker.tasks[seed]
        self.instruction = task.instruction
        worker.reset(
            replace(
                task,
                init_kwargs={**task.init_kwargs, "views": []},
            )
        )
        return layout

    def _hash(self):
        return self.worker.rpc_physical_state()["state_hash"]

    _inputs = (
        "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied",
        "eq_active", "mocap_pos", "mocap_quat", "userdata", "plugin_state",
    )

    def _capture(self):
        b = self.worker.env._bundle
        return {
            "time": b.data.time,
            "poses": {k: getattr(b.data, k).copy() for k in self._poses},
            "inputs": {k: getattr(b.data, k).copy() for k in self._inputs if hasattr(b.data, k)},
            "friction": b.model.geom_friction.copy(),
            "episode": deepcopy(self.worker._episode_state()),
        }

    def _apply(self, state):
        import mujoco

        worker = self.worker
        env = worker.env
        b = env._bundle
        b.model.geom_friction[:] = state["friction"]
        b.data.time = state["time"]
        for name in self._inputs:
            if hasattr(b.data, name):
                getattr(b.data, name)[:] = state["inputs"][name]
        mujoco.mj_forward(b.model, b.data)
        b.data.qacc_warmstart[:] = state["inputs"]["qacc_warmstart"]
        for name in self._poses:
            getattr(b.data, name)[:] = state["poses"][name]
        episode = deepcopy(state["episode"])
        if episode["fields"].keys() != worker._episode_state()["fields"].keys():
            raise ValueError("Unexpected PiPER episode fields")
        vars(env).update(episode["fields"])
        env._fidelity._grip_state = episode["grip"]
        env._rng.bit_generator.state = episode["rng"]
        worker.command, worker.result = episode["command"], episode["result"]
        worker.max_steps, worker.judge = episode["max_steps"], episode["judge"]
        worker.obs = env._make_obs()

    def _arms(self):
        return {s: self.worker._arm(s) for s in self.adapter.arms}

    def _frames(self):
        # Use a fresh lazy camera map inside the render-invariance check.
        obs = self.worker.env._make_obs()
        return {
            name: _encode_rgb_jpeg_b64(obs.get_camera(name).rgb)[0]
            for name in self.adapter.cameras
        }

    def _advance(self, batch, targets, final):
        worker = self.worker
        if worker.result is not None:
            raise Rejected("EPISODE_ENDED", self.adapter.arms)
        # PiperWorker._plan expects measured opening deltas in mm, not width_cm.
        arms = self._arms()
        commands = {}
        for side, cmds in batch.steps[0].items():
            delta = targets[side].carriage_mm - arms[side].carriage_mm
            commands[side] = tuple(
                replace(c, value=delta, unit="mm") if c.kind == "grip" else c
                for c in cmds
            )
        bundle = worker.env._bundle
        t0 = bundle.data.time
        try:
            worker.step(replace(batch, steps=(commands,)))
        except ValueError as exc:
            if bundle.data.time != t0:
                raise
            raise Rejected(
                "UNREACHABLE", [exc.side] if hasattr(exc, "side") else self.adapter.arms
            ) from exc
        if final or worker.result is not None:
            self.success = worker.rpc_finalize()["task_success"]
            # grade() advances the settle window. Re-read encoders and pixels at its end.
            worker.obs = worker.env._make_obs()
        return round((bundle.data.time - t0) / bundle.model.opt.timestep)

    def close(self):
        self._invalidate()
        if self.worker is not None:
            self.worker.close()
            self.worker = None


if __name__ == "__main__":
    StdioJsonRpcServer(GenerateWorker).serve_forever()
