"""Generation-only LIBERO configuration and native trajectory parity."""

import base64
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from wmllm.env.libero import generate_worker as worker


def test_create_env_disables_camera_observations_and_closes_on_failure(monkeypatch, tmp_path):
    task = SimpleNamespace(problem_folder="libero_90", bddl_file="test.bddl")
    constructor = Mock()
    env = constructor.return_value
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(get_libero_path=lambda name: tmp_path / name))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=constructor))
    assert worker.libero.create_env(task, 7, use_camera_obs=False) is env
    constructor.assert_called_once_with(
        bddl_file_name=str(tmp_path / "bddl_files/libero_90/test.bddl"),
        camera_heights=256, camera_widths=256, use_camera_obs=False,
    )
    assert env.method_calls == [call.seed(7), call.reset()]
    env.reset.side_effect = RuntimeError("reset failed")
    with pytest.raises(RuntimeError, match="reset failed"):
        worker.libero.create_env(task, 8)
    assert constructor.call_args.kwargs["use_camera_obs"] is True
    assert env.method_calls[-3:] == [call.seed(8), call.reset(), call.close()]


@pytest.mark.parametrize("threads", [None, "6"])
def test_worker_thread_default_is_child_only(threads, monkeypatch):
    if threads is None:
        monkeypatch.delenv("LP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("LP_NUM_THREADS", threads)

    def configure(protocol, env):
        assert protocol == "libero_90"
        assert env["LP_NUM_THREADS"] == (threads or "2")

    monkeypatch.setattr(worker.libero, "worker_env", configure)
    assert worker._worker_env()["LP_NUM_THREADS"] == (threads or "2")
    assert os.getenv("LP_NUM_THREADS") == threads


def test_native_camera_observation_parity():
    paths = worker.libero.paths("libero_90")
    if not paths.python.is_file() or not paths.assets.is_dir():
        pytest.skip("LIBERO runtime or assets unavailable")
    env = worker._worker_env()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env["PYTHONPATH"]])
    subprocess.run([paths.python, __file__], env=env, check=True, timeout=120)


def _trajectory(camera_obs):
    from PIL import Image

    sim = worker.GenerateWorker()
    try:
        create_env = worker.libero.create_env

        def configured(task, seed, *, use_camera_obs):
            assert use_camera_obs is False
            return create_env(task, seed, use_camera_obs=camera_obs)

        with patch.object(worker.libero, "create_env", configured):
            start = sim.rpc_start(
                scenario="KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
                seed=7, suite="libero_90", task_id=0,
            )
        end = sim.rpc_execute(actions=[{"arm": {"x": 1}}])
        assert start["start_state_hash"] != end["stop_state_hash"]
        assert end["step_records"][0]["advanced"]
        for result in (start, end):
            frames = result["observation"]["frames"]
            assert set(frames) == {"agentview", "eye_in_hand"}
            for frame in frames.values():
                with Image.open(io.BytesIO(base64.b64decode(frame))) as image:
                    assert image.size == (256, 256)
        return start, end
    finally:
        sim.close()


if __name__ == "__main__":
    # Run both fresh environments inside the isolated simulator interpreter.
    assert _trajectory(True) == _trajectory(False)
