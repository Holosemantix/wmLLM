"""Offline contract tests for the V1.0 problem bank and resumable collector."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.cot import run_v1_10k_production as runner
from wmllm.dataset.cot import generate
from wmllm.dataset.cot import problem_bank as bank
from wmllm.dataset.cot import sim_adapters as sim
from wmllm.dataset.cot.capabilities import (
    CAPABILITY_COLUMNS,
    TAG_FIELDS,
    derive_static_tags,
    validate_capability_tags,
)
from wmllm.dataset.cot.core.codec import file_sha256, iter_jsonl
from wmllm.paths import current_paths, use_paths


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    # Never probe or link a running production collection.
    root = tmp_path_factory.mktemp("sim_cot")
    bank.build(root, root / bank.MANIFEST.name)
    assert (root / bank.MANIFEST.name).read_bytes() == bank.MANIFEST.read_bytes()
    manifest = json.loads(bank.MANIFEST.read_bytes())
    assert file_sha256(root / bank.BANK) == manifest["sha256"]
    return root, manifest, list(iter_jsonl(root / bank.BANK))


def test_all_cards_and_recipes(built):
    root, manifest, cards = built
    assert (
        len({c["problem_id"] for c in cards})
        == len(cards)
        == manifest["count"]
        == 10000
    )
    shards = manifest["shards"]
    assert len(shards) == len(list((root / "recipes").glob("shard_*.yaml"))) == 26
    assert [s["env_id"] for s in shards] == list(bank.SIZES) * 2 + [
        sim.DEFAULT_ENV,
        "libero",
        "robotwin",
    ] * 6
    assert manifest["task_map"] == bank.task_map()
    matrix = defaultdict(Counter)
    pos = 0
    with use_paths(current_paths()):
        for shard in shards:
            path = root / shard["recipe"]
            assert file_sha256(path) == shard["sha256"]
            (step,) = json.loads(path.read_bytes())["steps"]
            assert step.pop("id") == shard["id"] and step.pop("op") == "generate"
            options = generate.prepare(step, preflight=False)
            env, jobs = options["env_id"], options["jobs"]
            assert len(jobs) == shard["count"] == bank.SIZES[env]
            assert Counter(j["request_mode"] for j in jobs) == shard["modes"]
            assert Counter(j["start"] for j in jobs) == shard["starts"]
            if env == "robotwin":
                assert all(options[k] == v for k, v in bank.ALOHA.items())
            if env != sim.DEFAULT_ENV:
                assert set(shard["starts"]) == {"autonomous"}
            for job in jobs:
                c = cards[pos]
                pos += 1
                assert c["env_id"] == env and c["shard"] == shard["id"]
                assert c["problem_id"] == job["id"] and job.items() <= c.items()
                assert c["task_col"] == manifest["task_map"][env][job["scenario"]]
                assert c["mechanism_col"] in bank.MECHANISMS
                validate_capability_tags(job)
                validate_capability_tags(c)
                assert c["primary_task_tag"] == c["task_col"]
                assert c["primary_mechanism_tag"] == c["mechanism_col"]
                raw = {k: v for k, v in c.items() if k not in TAG_FIELDS}
                assert derive_static_tags(raw).items() <= job.items()
                matrix[env].update([c["task_col"], c["mechanism_col"]])
    assert pos == 10000
    for env, counts in manifest["matrix"].items():
        assert list(counts) == bank.TASKS + bank.MECHANISMS
        assert all(matrix[env][k] == v for k, v in counts.items())


@pytest.mark.parametrize("index,workers", [(0, 64), (1, 64), (2, 64), (3, 27)])
def test_batch_schedule_cli(built, monkeypatch, tmp_path, index, workers):
    root, manifest, _ = built
    shard = manifest["shards"][index]
    recipe = root / shard["recipe"]
    captured = {}
    monkeypatch.setattr(generate, "_preflight", lambda options: ["a" * 64] * len(options["jobs"]))
    monkeypatch.setattr(generate, "execute", lambda options, *a, **kw: captured.update(options))
    monkeypatch.setenv("WM_SIM_GPUS", "7")
    args = ["collect", "--recipe", str(recipe), "--out", str(tmp_path), "--concurrency-profile", "batch"]
    generate.main(args + ["--sim-gpus", "0,1,7"])
    assert captured["env_id"] == shard["env_id"]
    assert captured["sim_gpus"] == ["0", "1", "7"]
    assert (captured["workers"], captured["slots"], captured["initial_slots"]) == (workers, 24, 8)
    assert captured["server_max_calls"] == 512
    if shard["env_id"] == "robotwin":
        generate.main(args)
        assert captured["sim_gpus"] == ["7"]
        assert (captured["workers"], captured["slots"], captured["initial_slots"]) == (9, 24, 8)
    generate.main(args + ["--workers", "5", "--slots", "4", "--initial-slots", "3"])
    assert (captured["workers"], captured["slots"], captured["initial_slots"]) == (5, 4, 3)
    assert file_sha256(recipe) == shard["sha256"]


def test_fineart_pairs_and_holdouts(built):
    rows = [c for c in built[2] if c["env_id"] == sim.DEFAULT_ENV]
    seeds = {c["seed"] for c in rows}
    assert len(seeds) == len({c["layout_hash"] for c in rows}) == 3200
    assert min(seeds) >= 63001 and seeds.isdisjoint(bank.HOLDOUT)
    assert seeds.isdisjoint(j["seed"] for j in bank.history())
    for family in bank.FAMILIES:
        group = [c for c in rows if c["scenario"] == family]
        assert Counter(c["request_mode"] for c in group) == dict.fromkeys(
            bank.MODES, 160
        )
        assert Counter(c["start"] for c in group) == dict.fromkeys(bank.STARTS, 160)
        assert {c["checkpoint"] for c in group if "checkpoint" in c} == set(
            bank.CHECKPOINTS[family]
        )
        assert {c["intervention"] for c in group if "intervention" in c} == set(
            bank.INTERVENTIONS[family]
        )
        pairs = defaultdict(list)
        for c in group:
            if "mirror" in c:
                assert c["start"] == "autonomous" and c["mechanism_col"] == "主动取证"
                pairs[c["split_group_id"]].append(c)
        assert Counter(a["mirror"]["axis"] for a, b in pairs.values()) == {
            "x": 32,
            "y": 32,
        }
        for a, b in pairs.values():
            assert a["shard"] == b["shard"] and a["request_mode"] == b["request_mode"]
            axis = "xy".index(a["mirror"]["axis"])
            x, y = a["mirror"]["xy_mm"], b["mirror"]["xy_mm"]
            assert x[axis] + y[axis] == bank.FAMILIES[family][2][axis]
            assert abs(x[axis] - y[axis]) >= 25 and abs(x[1 - axis] - y[1 - axis]) <= 2


def test_open_task_coverage(built):
    _, manifest, cards = built
    for env, size, target in [
        ("libero", 3200, {35: 40, 36: 50}),
        ("robotwin", 3344, {66: 6, 67: 44}),
    ]:
        group = [c for c in cards if c["env_id"] == env]
        counts = Counter(c["scenario"] for c in group)
        assert Counter(counts.values()) == target
        assert len({(c["scenario"], c["seed"]) for c in group}) == len(group) == size
        if env == "libero":
            assert {c["task_id"] for c in group} == set(range(90))
            assert all(0 <= c["seed"] < 50 for c in group)
        else:
            pairs, blocked = sim.robotwin_holdout()
            assert all(
                c["seed"] not in blocked and (c["scenario"], c["seed"]) not in pairs
                for c in group
            )
    mapping = manifest["task_map"]
    for i, label in {
        0: "铰链机关",
        1: "长程编排",
        12: "方位消歧",
        16: "堆叠排序",
        20: "开关触控",
        27: "姿态对位",
        34: "方位消歧",
        42: "深度净空",
        46: "容器置入",
        73: "姿态对位",
    }.items():
        assert list(mapping["libero"].values())[i] == label
    assert mapping["robotwin"]["press_stapler"] == "工具施力"
    assert mapping["robotwin"]["click_bell"] == "开关触控"
    assert mapping["robotwin"]["hanging_mug"] == "堆叠排序"


def test_signed_retail_layouts(built):
    from wmllm.env.inspatio.layouts import digest

    rows = [c for c in built[2] if c["env_id"] == "inspatio_mujoco"]
    signed = (
        current_paths().runtime / f"assets/inspatio/batches/{sim.INSPATIO_BATCH}.json"
    )
    batch = json.loads(signed.read_bytes())
    assert digest(batch) == sim.INSPATIO_BATCH
    hashes = {
        str(c["seed"]): digest(
            {k: v for k, v in c.items() if k not in {"partition", "case_id", "seed"}}
        )
        for c in batch["cases"]
        if c["partition"] == "train"
    }
    assert len(hashes) == 128
    adapter = sim.get_sim_adapter("inspatio_mujoco")
    for jobs, modes in [
        (rows[:128], {"actions", "adaptive"}),
        (rows[128:], {"rollout"}),
    ]:
        assert {c["request_mode"] for c in jobs} == modes
        expected = adapter.check_layouts(
            jobs, {"piper_retail": hashes}, unique_seeds=True
        )
        assert len(set(expected)) == 128 and expected == [
            c["layout_hash"] for c in jobs
        ]
        with pytest.raises(ValueError, match="Duplicate"):
            adapter.check_layouts(
                jobs + jobs[:1], {"piper_retail": hashes}, unique_seeds=True
            )


@pytest.fixture
def production(tmp_path, monkeypatch, built):
    root, manifest, _ = built
    for path in (bank.BANK, "recipes"):
        (tmp_path / path).symlink_to(root / path)
    monkeypatch.setattr(
        runner, "quota", lambda: {"used_percent": 80, "window_minutes": 10080}
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected collection")
    )
    return tmp_path, manifest["shards"]


def write_summary(dest, n, used=81):
    dest.mkdir(parents=True, exist_ok=True)
    summary = {
        "distribution_summary": {"trajectories": n, "accepted": 36},
        "billing": {"all": {"total_tokens": 200}},
        "batch": {"stage": "collect", "stop_reason": ""},
        "quota_telemetry": {"after": {"used_percent": used}, "used_percent_delta": 1},
    }
    (dest / "summary.json").write_text(json.dumps(summary))


def test_resume_and_limits(production, monkeypatch):
    root, shards = production
    write_summary(root / "runs" / shards[0]["id"], 400)
    partial = root / "runs" / shards[1]["id"]
    write_summary(partial, 399)
    (partial / "responses").mkdir()

    class Fake:
        returncode = 0

        def __init__(self, command, **kwargs):
            assert (
                "--allow-models" in command
                and "--allow-transport-reconnects" in command
            )
            assert (
                Path(command[command.index("--resume-from") + 1]) / "responses"
            ).is_dir()
            assert Path(command[command.index("--out") + 1]) == partial
            status = json.loads((root / "production_status.json").read_bytes())
            assert status["current_shard"] == shards[1]["id"]
            write_summary(partial, 400)

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Fake)
    state = runner.run(root, max_shards=1)
    assert state["stop_reason"] == "max_shards" and state["current_shard"] is None
    assert list(state["completed_shards"]) == [s["id"] for s in shards[:2]]
    assert (
        state["episodes"],
        state["accepted"],
        state["tokens"],
        state["used_percent_delta"],
    ) == (800, 72, 400, 2)
    assert json.loads((root / "production_status.json").read_bytes()) == state
    assert runner.run(root, max_shards=0)["episodes"] == 800


@pytest.mark.parametrize(
    "sample,reason",
    [
        (None, "weekly_quota_unavailable"),
        ({"used_percent": 85, "window_minutes": 10080}, "quota_limit"),
        ({"window_minutes": 300, "used_percent": 5}, "weekly_quota_unavailable"),
    ],
)
def test_quota_stops_before_launch(production, monkeypatch, sample, reason):
    monkeypatch.setattr(runner, "quota", lambda: sample)
    assert runner.run(production[0])["stop_reason"] == reason


@pytest.mark.parametrize("success", [False, True])
def test_quota_retries_fresh_clients(monkeypatch, success):
    weekly = {"window_minutes": 10080, "used_percent": 31}
    readings = iter([None, {"window_minutes": 300, "used_percent": 1}, weekly if success else None])
    calls, sleeps = [], []

    def create(*args, **kwargs):
        calls.append("open")
        if len(calls) == 1:
            raise TimeoutError
        return SimpleNamespace(close=lambda: calls.append("close"))

    monkeypatch.setattr(runner.generate, "create_invoker", create)
    monkeypatch.setattr(runner.generate, "_read_quota", lambda client: next(readings))
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=sleeps.append))
    assert runner.quota() == (weekly if success else None)
    assert calls == ["open"] + ["open", "close"] * 3
    assert sleeps == [2, 2, 2]


def test_quota_fallback_at_shard_boundary(production, monkeypatch):
    root, shards = production
    write_summary(root / "runs" / shards[0]["id"], 400, used=81.9)
    monkeypatch.setattr(runner, "quota", lambda: None)

    def finish(root, shard, state, limit):
        assert shard == shards[1] and state["used_percent"] == 81.9
        assert state["quota_warning"] == "weekly_quota_unavailable"
        write_summary(root / "runs" / shard["id"], shard["count"], used=82)

    monkeypatch.setattr(runner, "collect", finish)
    state = runner.run(root)
    assert state["used_percent"] == 82 and state["episodes"] == 800
    assert state["stop_reason"] == "weekly_quota_unavailable"


def test_stop_after_shard(production, monkeypatch):
    def finish(root, shard, state, limit):
        write_summary(root / "runs" / shard["id"], shard["count"], used=limit)

    monkeypatch.setattr(runner, "collect", finish)
    state = runner.run(production[0], stop_at_used_percent=82)
    assert state["stop_reason"] == "quota_limit" and state["episodes"] == 400
    assert state["used_percent"] == 82


def test_stale_run_is_not_skipped(production):
    root, shards = production
    dest = root / "runs" / shards[0]["id"]
    write_summary(dest, 400)
    (dest / "manifest.json").write_text('{"settings":{"env_id":"libero"}}')
    with pytest.raises(ValueError, match="Run settings mismatch"):
        runner.run(root)


def test_production_batch_resume_and_business_settings(production, monkeypatch):
    import sys

    root, shards = production
    for shard in shards[:3]:
        dest = root / "runs" / shard["id"]
        write_summary(dest, shard["count"])
        step = json.loads((root / shard["recipe"]).read_bytes())["steps"][0]
        (dest / "manifest.json").write_text(json.dumps({"settings": step}))
    shard = shards[3]
    dest = root / "runs" / shard["id"]
    (dest / "responses").mkdir(parents=True)
    step = json.loads((root / shard["recipe"]).read_bytes())["steps"][0]
    settings = {k: v for k, v in step.items() if k not in ("id", "op")}
    (dest / "manifest.json").write_text(json.dumps({"settings": settings}))
    flags = ["--concurrency-profile", "batch", "--sim-gpus", "0,1,7",
             "--workers", "18", "--slots", "24", "--initial-slots", "8", "--server-max-calls", "96"]

    def launch(command, **kwargs):
        for flag, value in zip(flags[::2], flags[1::2], strict=True):
            assert command[command.index(flag) + 1] == value
        assert (Path(command[command.index("--resume-from") + 1]) / "responses").is_dir()
        write_summary(dest, shard["count"])
        settings.update(workers=18, slots=24, initial_slots=8, server_max_calls=96)
        (dest / "manifest.json").write_text(json.dumps({"settings": settings}))
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(sys, "argv", ["runner", "--out", str(root), "--max-shards", "1", *flags])
    runner.main()
    state = runner.run(root, max_shards=0)
    assert list(state["completed_shards"]) == [s["id"] for s in shards[:4]]
    for key, value in (("jobs", settings["jobs"][::-1]), ("model", "other"),
                       ("effort", "low"), ("env_id", "libero")):
        altered = {**settings, key: value}
        (dest / "manifest.json").write_text(json.dumps({"settings": altered}))
        with pytest.raises(ValueError, match="Run settings mismatch"):
            runner.run(root, max_shards=0)


@pytest.mark.parametrize(
    "readings, ticks, reason, last",
    [
        ([84, 85], [0, 299, 300], "quota_limit", 85),
        ([82, None], [0, 299, 300], "weekly_quota_unavailable", 82),
        ([31, None, 85], [0, 299, 300, 304, 603, 604], "quota_limit", 85),
    ],
)
def test_running_quota_pause(production, monkeypatch, readings, ticks, reason, last):
    root, _ = production
    stopped = []
    times = iter(ticks)
    monkeypatch.setattr(
        runner, "time", type("Clock", (), {"monotonic": lambda: next(times)})
    )
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: stopped.append(pid))
    samples = iter(readings)

    def sample():
        used = next(samples)
        if used == 85 and readings[0] == 31:
            status = json.loads((root / "production_status.json").read_bytes())
            assert status["quota_warning"] == "weekly_quota_unavailable"
            assert status["used_percent"] == 31 and status["stop_reason"] is None
        return {"window_minutes": 10080, "used_percent": used} if used is not None else None

    monkeypatch.setattr(runner, "quota", sample)

    class Collecting:
        pid = 123

        def __init__(self, command, **kwargs):
            dest = Path(command[command.index("--out") + 1])
            dest.mkdir()
            (dest / "progress.json").write_text(
                '{"completed_episodes": 5,"live_tokens": 42}'
            )

        def poll(self):
            return None

        def wait(self, timeout):
            if not stopped:
                raise subprocess.TimeoutExpired("collect", timeout)

    monkeypatch.setattr(subprocess, "Popen", Collecting)
    state = runner.run(root)
    assert stopped == [123] and state["current_shard"] is None
    assert list(times) == [] and "quota_warning" not in state
    assert state["stop_reason"] == reason and state["used_percent"] == last
    assert state["progress"]["completed_episodes"] == 5 and not state["completed_shards"]


def test_capability_contract():
    assert CAPABILITY_COLUMNS == tuple(bank.TASKS + bank.MECHANISMS)
    assert len(set(CAPABILITY_COLUMNS)) == 24
    record = {"primary_task_tag": "并行分拣", "primary_mechanism_tag": "标准自主"}
    validate_capability_tags({}, allow_missing=True)
    validate_capability_tags(dict(record, capability_tags=["并行分拣", "标准自主"]))
    for tags in (
        None,
        [],
        ["并行分拣"],
        "标准自主",
        ["标准自主", "并行分拣"],
        ["并行分拣", "标准自主", "标准自主"],
        ["并行分拣", "标准自主", "Real2Sim"],
    ):
        with pytest.raises(ValueError):
            validate_capability_tags(dict(record, capability_tags=tags), allow_missing=True)
    with pytest.raises(ValueError):
        validate_capability_tags(record, allow_missing=True)


@pytest.mark.parametrize(
    "env,name,expected",
    [
        (
            "libero",
            "KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it",
            ["方位消歧", "容器置入", "铰链机关", "长程编排"],
        ),
        (
            "libero",
            "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it",
            ["开关触控", "长程编排"],
        ),
        ("robotwin", "put_object_cabinet", ["深度净空", "容器置入", "铰链机关"]),
        ("robotwin", "blocks_ranking_size", ["方位消歧", "堆叠排序"]),
        ("inspatio_mujoco", "piper_retail", ["深度净空", "容器置入", "并行分拣"]),
        (sim.DEFAULT_ENV, "hold_and_pull", ["深度净空", "铰链机关", "按稳抽拉"]),
    ],
)
def test_compound_tasks(env, name, expected):
    job = {"scenario": name, "start": "autonomous", "request_mode": "actions"}
    assert derive_static_tags(job, env_id=env)["capability_tags"] == [*expected, "标准自主"]


def test_offline_tag_migration_only_changes_metadata(tmp_path):
    from wmllm.dataset.cot.backfill import migrate_collection

    job = {
        "id": "a",
        "seed": 62236,
        "scenario": "dual_bin_sort",
        "start": "autonomous",
        "request_mode": "action",
    }
    sample = {
        "episode_id": "a",
        "turn": 2,
        "split_group_id": "layout",
        "messages": [{"role": "user", "content": "Move"}],
        "eligibility": {"accepted": True},
    }
    row = dict(job, **sample, supervision={"loss": True}, feedback_in={"status": "error"})
    first = dict(row, turn=1, feedback_in={}, supervision={"loss": False})
    (tmp_path / "manifest.json").write_text(json.dumps({"settings": {"jobs": [job]}}))
    (tmp_path / "turns.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(row) + "\n")
    (tmp_path / "candidates").mkdir()
    for view in ("sft_cot.jsonl", "fast_measured_rollout.jsonl"):
        (tmp_path / "candidates" / view).write_text(json.dumps(sample) + "\n")
    dist = {"trajectories": 1, "accepted": 1, "supervised_turns": {"action": 1}}
    (tmp_path / "summary.json").write_text(json.dumps({"distribution_summary": dist}))
    updates = {}
    rows = migrate_collection(tmp_path, updates)
    assert len(updates) == 5 and "capability_tags" not in next(iter_jsonl(tmp_path / "turns.jsonl"))
    assert (
        rows[0]["capability_tags"]
        == rows[1]["capability_tags"]
        == [
            "方位消歧",
            "容器置入",
            "并行分拣",
            "主动取证",
            "回执纠偏",
        ]
    )
    for path, data in updates.items():
        bank._write(path, data)
    for path in (tmp_path / "candidates").iterdir():
        candidate = next(iter_jsonl(path))
        assert {k: v for k, v in candidate.items() if k not in TAG_FIELDS} == sample
        assert candidate["capability_tags"] == rows[0]["capability_tags"]
    again = {}
    migrate_collection(tmp_path, again)
    assert not again


def test_backfill_uses_only_completed_runs(tmp_path, monkeypatch):
    from wmllm.dataset.cot import backfill

    seen = []
    monkeypatch.setattr(backfill, "_interactions", lambda path, updates: seen.append(path.name))
    backfill.backfill_interactions(tmp_path)
    assert seen == [
        "pilot", "pilot_supp", "batch1", "batch1_aligned", "batch2_complete",
        "shard_01_trossen", "shard_02_libero", "shard_03_inspatio", "shard_04_robotwin",
    ]
    assert not list(tmp_path.iterdir())


def test_archive_attempt_shared_mount(tmp_path, monkeypatch):
    dest, target = tmp_path / "run", tmp_path / "archive"
    (dest / "responses").mkdir(parents=True)
    (dest / "responses/a").write_bytes(b"checkpoint")

    def denied(*args):
        raise PermissionError("shared mount")

    monkeypatch.setattr(Path, "rename", denied)
    runner._archive_attempt(dest, target)
    assert not dest.exists()
    assert (target / "responses/a").read_bytes() == b"checkpoint"
