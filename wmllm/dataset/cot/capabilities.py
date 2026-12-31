"""Ordered Sim-CoT coverage metadata. Never used to construct public requests."""

import json
import re
from functools import lru_cache

from wmllm.paths import ROOT

TASKS = [
    "方位消歧",
    "深度净空",
    "姿态对位",
    "容器置入",
    "堆叠排序",
    "铰链机关",
    "开关触控",
    "工具施力",
    "长程编排",
    "并行分拣",
    "同步抬升",
    "按稳抽拉",
    "跨手交接",
    "清障避碰",
    "颗粒柔性",
]
MECHANISMS = [
    "尺度标定",
    "夹爪标定",
    "物性试探",
    "主动取证",
    "标准自主",
    "残局接管",
    "失误恢复",
    "回执纠偏",
    "扰动停手",
]
CAPABILITY_COLUMNS = tuple(TASKS) + tuple(MECHANISMS)
TAG_FIELDS = ("primary_task_tag", "primary_mechanism_tag", "capability_tags")


def _ordered(tags):
    return [column for column in CAPABILITY_COLUMNS if column in tags]


def validate_capability_tags(record, *, allow_missing=False):
    if allow_missing and not any(key in record for key in TAG_FIELDS):
        return
    task, goal, tags = (record.get(key) for key in TAG_FIELDS)
    if (
        task not in TASKS
        or goal not in MECHANISMS
        or not isinstance(tags, list)
        or task not in tags
        or goal not in tags
        or any(not isinstance(tag, str) or tag not in CAPABILITY_COLUMNS for tag in tags)
        or tags != _ordered(set(tags))
    ):
        raise ValueError("Invalid capability tags or primary axes")


# Target and twice its workspace midpoint (mm). Mirror one coordinate, keeping
# the other within 2 mm. The rest of the scene still comes from the native seed.
FAMILIES = {
    "dual_bin_sort": ("并行分拣", "blue_cube", (395, 1100)),
    "simultaneous_lift": ("同步抬升", "balance_beam", (357, 915)),
    "hold_and_pull": ("按稳抽拉", "drawer_box", (420, 995)),
    "handover_reorient": ("跨手交接", "blue_rod", (402, 1335)),
    "obstacle_deconfliction": ("清障避碰", "green_cube", (365, 1230)),
}


def libero_task(name):
    # A pickup followed by placement is one transfer. "yellow_and_white"
    # describes a single mug. Only distinct subgoals count as a sequence.
    if "_stack_" in name:
        return "堆叠排序"
    if any(k in name for k in ("_and_close_", "_and_open_", "_and_put_the_")):
        return "长程编排"
    if "_turn_" in name:
        return "开关触控"
    if "_open_" in name or "_close_" in name:
        return "铰链机关"
    if any(k in name for k in ("_under_", "_on_top_of_", "_cabinet_shelf")):
        return "深度净空"
    if "_compartment_" in name or "_wine_rack" in name:
        return "姿态对位"
    if any(k in name for k in ("_at_the_", "_front_", "_middle_", "_left_", "_right_")):
        return "方位消歧"
    if name.endswith("_stove"):
        return "姿态对位"
    if name.endswith(("_tray", "_basket", "_plate")) or "_drawer_" in name:
        return "容器置入"
    # Additional relations in new task names never change a mapped bank primary.
    fallback = next(_libero_tags(name), None)
    if fallback:
        return fallback
    raise ValueError(f"Unmapped LIBERO task: {name}")


_ROBOTWIN_GROUPS = {
    "工具施力": "beat_block_hammer press_stapler stamp_seal scan_object shake_bottle shake_bottle_horizontally dump_bin_bigbin",
    "开关触控": "click_alarmclock click_bell turn_switch",
    "堆叠排序": "stack_blocks_two stack_blocks_three stack_bowls_two stack_bowls_three blocks_ranking_rgb blocks_ranking_size hanging_mug place_phone_stand place_object_stand",
    "铰链机关": "open_laptop open_microwave",
    "同步抬升": "lift_pot grab_roller",
    "跨手交接": "handover_block handover_mic",
    "并行分拣": "pick_dual_bottles place_dual_shoes place_burger_fries place_cans_plasticbox",
    "姿态对位": "adjust_bottle rotate_qrcode place_empty_cup place_fan place_mouse_pad place_object_scale place_shoe",
    "深度净空": "put_object_cabinet",
    "清障避碰": "move_playingcard_away",
    "方位消歧": "move_can_pot move_pillbottle_pad move_stapler_pad place_a2b_left place_a2b_right pick_diverse_bottles",
    "容器置入": "place_bread_basket place_bread_skillet place_can_basket place_container_plate place_object_basket put_bottles_dustbin",
}


ROBOTWIN = {name: col for col, group in _ROBOTWIN_GROUPS.items() for name in group.split()}


def mechanism(job, task, *, is_mirror=False):
    """Research stratification only. Never expose these labels to the teacher."""
    if is_mirror or "_mirror" in job or "mirror" in job:
        return "主动取证"
    if job["start"] != "autonomous":
        return {
            "checkpoint_takeover": "残局接管",
            "failure_recovery": "失误恢复",
            "feedback_self_correction": "回执纠偏",
        }[job["start"]]
    mode = job.get("request_mode", "actions")
    if job["scenario"] in FAMILIES or mode == "actions":
        return "标准自主"
    if mode == "action":
        return "尺度标定"
    if task in ("深度净空", "方位消歧", "长程编排", "跨手交接") or (
        task == "并行分拣" and mode == "rollout"
    ):
        return "主动取证"
    if task in ("同步抬升", "工具施力", "铰链机关") or (
        task in ("容器置入", "堆叠排序") and mode == "adaptive"
    ):
        return "物性试探"
    if task in ("姿态对位", "容器置入", "堆叠排序", "并行分拣"):
        return "夹爪标定"
    return "标准自主"


@lru_cache(maxsize=1)
def _batch2_pairs():
    path = ROOT / "configs/data/cot/recipes/generate_batch2_300_pairs.json"
    return frozenset((p["scenario"], seed) for p in json.loads(path.read_bytes()) for seed in p["seeds"])


_FINEART_EXTRAS = {
    "dual_bin_sort": ("容器置入",),
    "simultaneous_lift": ("姿态对位",),
    "hold_and_pull": ("铰链机关", "深度净空"),
    "handover_reorient": ("姿态对位",),
    "obstacle_deconfliction": ("深度净空", "容器置入"),
}


def _libero_tags(scenario):
    name = f"_{scenario.lower()}_"
    for label, markers in (
        ("堆叠排序", ("_stack_",)),
        ("长程编排", ("_and_close_", "_and_open_", "_and_put_the_")),
        ("开关触控", ("_turn_",)),
        ("铰链机关", ("_open_", "_close_", "_drawer_", "_microwave_", "_cabinet_")),
        ("深度净空", ("_under_", "_on_top_of_", "_cabinet_shelf")),
        ("姿态对位", ("_compartment_", "_wine_rack", "_caddy_")),
        ("方位消歧", ("_at_the_", "_front_", "_middle_", "_left_", "_right_", "_next_to_", "_between_")),
    ):
        if any(marker in name for marker in markers):
            yield label
    # Look for a placement destination, not a vessel picked up from the table.
    if "_into_" in name or re.search(
        r"_(?:put|place)_.*_(?:in_(?:the|it)_|(?:in|on)_(?:[a-z0-9]+_)*(?:bowl|basket|drawer|microwave|pot|pan)_)",
        name,
    ):
        yield "容器置入"


def _robotwin_tags(name):
    if name.startswith("handover_"):
        yield from ("跨手交接", "姿态对位")
    if name.startswith("blocks_ranking_"):
        yield from ("堆叠排序", "方位消歧")
    if name.startswith(("open_", "close_")) or name == "put_object_cabinet":
        yield "铰链机关"
    if name.endswith(
        (
            "_box",
            "_plasticbox",
            "_basket",
            "_bin",
            "_cabinet",
            "_drawer",
            "_pot",
            "_bowl",
            "_trashcan",
            "_container",
            "_dustbin",
        )
    ):
        yield "容器置入"
    if name.endswith(("_shelf", "_rack")) or name == "put_object_cabinet":
        yield "深度净空"


def derive_static_tags(job, *, env_id=None, is_mirror=False):
    """Preserve both bank axes. FineART recipes omit the card's private pair geometry."""
    validate_capability_tags(job, allow_missing=True)
    env_id = env_id or job.get("env_id", "trossen_bimanual")
    name = job["scenario"]
    task = job.get("task_col", job.get("primary_task_tag"))
    goal = job.get("mechanism_col", job.get("primary_mechanism_tag"))
    mirror = is_mirror or "_mirror" in job or "mirror" in job
    tags = set(job.get("capability_tags", ()))
    if env_id == "trossen_bimanual":
        task = task or FAMILIES[name][0]
        tags.update(_FINEART_EXTRAS[name])
        mirror |= job["start"] == "autonomous" and (
            goal == "主动取证" or (name, job.get("seed")) in _batch2_pairs()
        )
        if mirror and name == "dual_bin_sort":
            tags.add("方位消歧")
    elif env_id == "libero":
        task = task or libero_task(name)
        tags.update(_libero_tags(name))
    elif env_id == "inspatio_mujoco" and name == "piper_retail":
        task = task or "并行分拣"
        tags.update(("容器置入", "深度净空"))
    elif env_id == "robotwin":
        task = task or ROBOTWIN[name]
        tags.update(_robotwin_tags(name))
    else:
        raise ValueError(f"Unknown simulator task: {env_id}/{name}")
    goal = goal or mechanism(job, task, is_mirror=mirror)
    tags.update((task, goal))
    if mirror:
        tags.add("主动取证")
    if job["start"] == "checkpoint_takeover":
        tags.add("残局接管")
    if job["start"] == "failure_recovery":
        tags.add("失误恢复")
    result = {"primary_task_tag": task, "primary_mechanism_tag": goal, "capability_tags": _ordered(tags)}
    validate_capability_tags(result)
    return result


def derive_episode_tags(job, episode_rows, *, env_id=None, is_mirror=False):
    """Merge observed correction only after the terminal verdict, including earlier turns."""
    result = derive_static_tags(job, env_id=env_id, is_mirror=is_mirror)
    final = episode_rows[-1]
    accepted = (
        final.get("eligibility", {}).get("accepted")
        or final.get("accepted")
        or final.get("episode_success")
    )
    if accepted and any(
        (row.get("feedback_in") and row["feedback_in"].get("status") != "ok")
        or row.get("trajectory_category") == "feedback_self_correction"
        or row.get("trajectory_subcategory") == "feedback_self_correction_success"
        for row in episode_rows
    ):
        result["capability_tags"] = _ordered({*result["capability_tags"], "回执纠偏"})
    return result
