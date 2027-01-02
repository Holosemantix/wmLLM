"""Lazy, model-free projection of verified turns and reviewed annotation/control pairs."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

from wmllm.api.protocol import EefDeltaProtocol
from wmllm.protocols.robot_profile import robot_profiles, source_part_keys

from .capabilities import TAG_FIELDS, derive_episode_tags, validate_capability_tags
from .core.codec import sha256_hex
from .sim_adapters import SimEnvAdapter, adapter_for
from .validation.forward import (
    LEGACY_DISTILL,
    LEGACY_V1,
    VERSION,
    compact,
    contains_private,
    messages,
    parse_teacher_reply,
    protocol_for,
    public_measurement,
)

SINGLE = "single_turn_chunk"
MULTI = "multiturn_rethink"
INTERACTION_FIELDS = (
    "interaction_mode",
    "dialogue_turns",
    "visual_turns",
    "has_error_anchor",
)
RECOVERY_STARTS = ("failure_recovery", "feedback_self_correction")


def interaction(turns, anchor=False):
    return {
        "interaction_mode": MULTI if len(turns) > 1 else SINGLE,
        "dialogue_turns": len(turns),
        "visual_turns": turns,
        "has_error_anchor": anchor,
    }


@dataclass(frozen=True)
class VisualHistory:
    turn: int
    state: dict
    images: tuple
    actions: list
    prefix: tuple
    feedback: dict | None


@dataclass(frozen=True)
class SFTSpec:
    task: str
    state: dict
    raw_text: str
    mode: str
    images: tuple
    metadata: dict
    history: tuple = ()
    feedback: dict | None = None
    measured_outcomes: list | None = None
    robot: str = "fineart"
    limit: int = 16
    include_subtask: bool = True
    has_memory: bool = False
    version: str = VERSION
    prior_visual: tuple[VisualHistory, ...] = ()


def _protocol(robot, mode, limit, include_subtask, version=VERSION):
    if isinstance(robot, SimEnvAdapter):
        return robot.protocol(mode, limit, include_subtask, version=version)
    if robot == "fineart":
        return protocol_for(mode, limit, include_subtask, version=version)
    options = {
        "action_mode": "fast" if mode == "action" else mode,
        "max_steps_per_turn": limit,
        "include_subtask": include_subtask,
    }
    if robot == "robodojo":
        return EefDeltaProtocol(
            embodiment="RoboDojo ARX-X5 bimanual",
            frame="Shared frame at the mounting midpoint with +x forward, +y left and +z up.",
            reference_point="Recorded ARX-X5 end-effector reference point.",
            cameras={
                "head": "Fixed overhead camera. Image up is +x and image left is +y.",
                "left_wrist": "Moving camera on the left gripper.",
                "right_wrist": "Moving camera on the right gripper.",
            },
            **options,
        )
    profile = robot_profiles().get(robot)
    if profile is None:
        raise ValueError("Unknown robot profile")
    return EefDeltaProtocol(
        embodiment=robot,
        frame=profile["frame"],
        reference_point=profile["reference_point"],
        arms=tuple(profile["arms"]),
        width_cm=profile["gripper"]["max_width_mm"] / 10,
        cameras={c["name"]: c["type"] + " camera" for c in profile["cameras"]},
        **options,
    )


def _start_times(record):
    cutoffs = {}
    for unit in ("step", "frame"):
        key = "start_" + unit
        starts = [obj[key] for obj in (record, record["action"]) if key in obj]
        if starts:
            if any(type(t) is not int or t < 0 or t != starts[0] for t in starts):
                raise ValueError("Invalid or conflicting start time")
            cutoffs[unit] = starts[0]
    if not cutoffs:
        raise ValueError("Missing start time")
    return cutoffs


def _confirmed_memory(record, cutoffs):
    for entry in record.get("prior_memory", record["state_before"].get("prior_memory", ())):
        # Discrete visibility alone does not establish confirmation. Sealed frame
        # entries encode it in confirmed_frame without a separate status field.
        if not entry.keys() & {
            "confirmed",
            "status",
            "memory_status",
            "confirmed_frame",
            "confirmed_step",
        }:
            continue
        if entry.get("confirmed", True) is not True or any(
            entry.get(k, "confirmed") != "confirmed" for k in ("status", "memory_status")
        ):
            continue
        times = [
            (unit, entry[key])
            for unit in ("step", "frame")
            for key in ("visible_" + unit, "confirmed_" + unit)
            if key in entry
        ]
        if not times or any(type(t) is not int or not 0 <= t <= cutoffs.get(unit, -1) for unit, t in times):
            continue
        if "memory" in entry:
            if "confirmed_frame" not in entry or not isinstance(entry["memory"], list):
                continue
            texts = entry["memory"]
        else:
            texts = [entry.get("text")]
        if texts and all(isinstance(t, str) and t.strip() for t in texts):
            yield " ".join(texts)


def _prose(sentence, names):
    sentence = re.sub(r"^At step \d+, ", "", sentence.strip(), flags=re.IGNORECASE)
    for key, label in names.items():
        sentence = sentence.replace(key, label)
    return sentence[:1].upper() + sentence[1:].replace("_", " ")


def adapt_posthoc(
    record,
    *,
    state,
    action_json,
    forward,
    history=(),
    robot="fineart",
    limit=16,
    images=(),
    measured_outcomes=None,
    include_subtask=True,
    forward_state=None,
):
    """Pair a continuous v4 slice with reviewed forward prose. Never infer a plan from results.

    For posthoc_2A, forward_state must independently describe the scene at the slice start.
    The annotation's state, action description and transition reasoning are then off limits.
    """
    provenance = record.get("provenance", {})
    unsafe = (
        provenance.get("pre_state_mode") == "posthoc_2A"
        or record.get("pre_state_mode") == "posthoc_2A"
        or provenance.get("forward_safe_pre_state") is False
    )
    if unsafe and (not forward_state or forward_state is record["state_before"]):
        raise ValueError("posthoc_2A requires independent forward_state")
    before = forward_state if forward_state is not None else record["state_before"]
    cutoffs = _start_times(record)
    for unit in ("frame", "step"):
        if unit in before and (
            type(before[unit]) is not int or not 0 <= before[unit] <= cutoffs.get(unit, -1)
        ):
            raise ValueError("Scene outside forward time cutoff")
    memory = list(_confirmed_memory(record, cutoffs))
    evidence = memory[-1:]
    if not memory or forward.get("include_summary") or unsafe:
        evidence.append(before.get("summary"))
    for i in forward.get("relations", ()):
        evidence.append(before["relations"][i])
    for obj in before.get("objects", ()):
        if obj["id"] == forward.get("focus") and obj.get("contact_note"):
            evidence.append(obj["contact_note"])
    mode = next(reversed(json.loads(action_json)), None)
    if mode not in ("action", "actions", "rollout"):
        raise ValueError("Expected v4 control")
    profile = _protocol(robot, mode, limit, include_subtask)
    state = public_measurement(state, arms=profile.arms, width_cm=profile.width_cm)
    intent = forward.get("motion")
    if (
        not isinstance(intent, str)
        or not intent.strip()
        or not all(isinstance(s, str) and s.strip() for s in evidence)
    ):
        raise ValueError("Expected independent evidence and reviewed motion")
    for side in profile.arms:
        arm, gripper = source_part_keys(side)
        for key, value in (("width", state[gripper]["width"]), ("z", state[arm]["z"])):
            intent = intent.replace("{" + side + "_" + key + "}", f"{value:.1f}")
    plan = (intent, forward.get("mechanism"), forward.get("criterion"))
    if not all(isinstance(s, str) and s.strip() for s in plan):
        raise ValueError("Expected forward motion, mechanism and criterion")
    names = forward.get("object_names", {})
    reason = "\n\n".join(" ".join(_prose(s, names) for s in block) for block in (evidence, plan))
    source = record.get("source")
    source = source if isinstance(source, dict) else {}
    return SFTSpec(
        task=record["task"],
        state=state,
        raw_text=f"<think>\n{reason}\n</think>\n\n{action_json}",
        mode=mode,
        images=tuple(images),
        metadata={
            "record_id": record.get("record_id"),
            "robot": robot,
            **{k: record.get(k, source.get(k)) for k in ("episode_id", "split_group_id")},
            **interaction([cutoffs.get("frame", cutoffs.get("step"))]),
        },
        history=tuple(history),
        measured_outcomes=measured_outcomes,
        robot=robot,
        limit=limit,
        include_subtask=include_subtask,
        has_memory=bool(memory),
    )


def adapt_generated(row, images=None, *, history=None):
    """Use verified public history and current frames only. Outcomes are fast targets only."""
    if row["supervision"]["loss"] is not True:
        raise ValueError("Unsupervised turn")
    if row.get("split_group_id", row["layout_hash"]) != row["layout_hash"]:
        raise ValueError("Inconsistent layout and split group")
    observation = row["observation"]
    adapter = adapter_for(row)
    if (images is None or "frames" in observation) and observation.get(
        "frames", {}
    ).keys() != adapter.cameras.keys():
        raise ValueError("Unexpected generated camera views")
    if images is None:
        images = [observation["frames"][name] for name in adapter.cameras]
    if len(images) != len(adapter.cameras) or not all(images):
        raise ValueError("Image count differs from simulator camera count")
    if history is None:
        # The verified ledger stores its executed prefix inside the public user message.
        user = row["messages"][-1]["content"]
        prefix = user.partition("\nExecuted prefix (oldest first)\n")[2]
        history = json.loads(prefix.splitlines()[0]) if prefix else ()
    validate_capability_tags(row, allow_missing=True)
    tags = {key: row[key] for key in TAG_FIELDS if key in row}
    if not tags and "scenario" in row and "start" in row:
        tags = derive_episode_tags(row, [row], env_id=adapter.env_id)
    version = row.get("reasoning_version")
    return SFTSpec(
        task=row["instruction"],
        state=public_measurement(observation["state"], profile=adapter),
        robot=adapter.metadata.get("env_id", "fineart"),
        raw_text=row["teacher_reply"]["raw_text"],
        mode=row["request_mode"],
        images=tuple(images),
        history=tuple(history),
        feedback=row["feedback_in"],
        measured_outcomes=row["execution"].get("measured_outcomes"),
        limit=row["max_steps_per_turn"],
        include_subtask=row["include_subtask"],
        version=version if version in (LEGACY_V1, LEGACY_DISTILL) else VERSION,
        metadata={
            **adapter.metadata,
            "episode_id": row["episode_id"],
            "turn": row["turn"],
            "split_group_id": row["layout_hash"],
            **tags,
            **interaction([row["turn"]]),
        },
    )


def assemble_sft(spec, *, think_mode="cot"):
    if think_mode not in ("cot", "fast"):
        raise ValueError("Expected cot or fast")
    if spec.prior_visual:
        if think_mode != "cot":
            raise ValueError("Visual history requires slow supervision")
        return assemble_multiturn_sft(spec)
    slow = think_mode == "cot"
    mode = spec.mode if slow else "rollout"
    robot = adapter_for(spec.metadata) if "env_id" in spec.metadata else spec.robot
    profile = _protocol(robot, spec.mode, spec.limit, spec.include_subtask, spec.version)
    if spec.images and len(spec.images) != len(profile.cameras):
        raise ValueError("Image count differs from robot camera count")
    if spec.history:
        history_protocol = _protocol(robot, "actions", 24, False)
        for item in spec.history:
            history_protocol.parse_response(compact(item))
    reply = parse_teacher_reply(
        spec.raw_text,
        request_mode=spec.mode,
        max_steps_per_turn=spec.limit,
        include_subtask=spec.include_subtask,
        version=spec.version,
        profile=profile,
        has_history=bool(spec.history or spec.has_memory),
        has_feedback=bool(spec.feedback),
    )
    content = spec.raw_text
    if not slow:
        if spec.measured_outcomes is None:
            raise ValueError("Fast supervision requires measured outcomes")
        obj = {"subtask": reply["subtask"]} if spec.include_subtask else {}
        obj["rollout"] = [
            {"action": a, "outcome": o} for a, o in zip(reply["actions"], spec.measured_outcomes, strict=True)
        ]
        content = compact(obj)
        profile = _protocol(robot, mode, spec.limit, spec.include_subtask, spec.version)
        profile.parse_response(content)
    prompt = messages(
        spec.task,
        spec.state,
        spec.history,
        spec.feedback,
        mode,
        spec.limit,
        slow=slow,
        include_subtask=spec.include_subtask,
        version=spec.version,
        profile=profile,
    )
    if contains_private(prompt[-1]["content"].replace("<image>", "")) or contains_private(content):
        raise ValueError("Private SFT content")
    return {
        "messages": [*prompt, {"role": "assistant", "content": content}],
        "images": list(spec.images),
        "metadata": dict(spec.metadata),
    }


def advanced_actions(row):
    if row.get("turn") == 0:
        return []
    return [s["action"] for s in row["execution"]["step_records"] if s["advanced"] is True]


def _abnormal(feedback):
    return bool(feedback and feedback.get("status") != "ok")


def in_recovery(row, anchor=False):
    return bool(
        anchor
        or _abnormal(row.get("feedback_in"))
        or row.get("start") in RECOVERY_STARTS
        or row.get("trajectory_category") in (*RECOVERY_STARTS, "self_corrected_success")
    )


def _anchor(rows, eligible):
    # Explicit recovery jobs span the episode. For incidental faults keep the
    # correction through its next observation, then close on a clean advance.
    anchor = None
    recovery = rows[0].get("start") in RECOVERY_STARTS
    for i in eligible:
        row = rows[i]
        run = row["execution"]
        if run.get("task_success") or run.get("recovery_resolved"):
            anchor, recovery = None, False
        elif _abnormal(run.get("feedback")) or (
            anchor is None and (_abnormal(row.get("feedback_in")) or recovery)
        ):
            anchor = i
        elif (
            not recovery
            and not _abnormal(row.get("feedback_in"))
            and (run.get("feedback") or {}).get("status") == "ok"
        ):
            anchor = None
    return anchor


def _visual_history(spec, history):
    robot = adapter_for(spec.metadata) if "env_id" in spec.metadata else spec.robot
    mode = "action" if len(history.actions) == 1 else "actions"
    protocol = _protocol(robot, mode, spec.limit, False, spec.version)
    control = compact({mode: history.actions[0] if mode == "action" else history.actions})
    protocol.parse_response(control)
    for item in history.prefix:
        _protocol(robot, "actions", 24, False).parse_response(compact(item))
    if len(history.images) != len(protocol.cameras):
        raise ValueError("Wrong historical image count")
    user = messages(
        spec.task,
        history.state,
        history.prefix,
        history.feedback,
        mode,
        spec.limit,
        include_subtask=False,
        version=spec.version,
        profile=protocol,
    )[1]
    return user, {"role": "assistant", "content": control, "loss": False}


def assemble_multiturn_sft(spec):
    """Render only observed actions in context. The final assistant owns all loss."""
    if not isinstance(spec, SFTSpec):
        spec = adapt_generated_multiturn(spec)
    target = assemble_sft(
        replace(spec, prior_visual=(), has_memory=bool(spec.prior_visual or spec.has_memory))
    )
    if not spec.prior_visual:
        return target
    system, user, answer = target["messages"]
    prompt, images, turns = [system], [], []
    for h in spec.prior_visual:
        prompt.extend(_visual_history(spec, h))
        images.extend(h.images)
        turns.append(h.turn)
    prompt.extend((user, answer))
    images.extend(spec.images)
    turns.append(spec.metadata["visual_turns"][-1])
    if len(images) != sum(m["content"].count("<image>") for m in prompt):
        raise ValueError("Unpaired visual evidence")
    return {
        "messages": prompt,
        "images": images,
        "metadata": {
            **spec.metadata,
            **interaction(turns, spec.metadata["has_error_anchor"]),
        },
    }


def _image_tokens(image):
    # Inspect headers only. Rows carry inline evidence, reviewed slices can
    # instead supply local files or PIL images.
    from PIL import Image

    if isinstance(image, dict):
        image = image.get("bytes") or image.get("path")
    if isinstance(image, Image.Image):
        w, h = image.size
    else:
        try:
            if isinstance(image, str) and len(image) > 255:
                image = base64.b64decode(image, validate=True)
            src = io.BytesIO(image) if isinstance(image, bytes) else image
            with Image.open(src) as im:
                w, h = im.size
        except (ValueError, OSError, TypeError, AttributeError):
            # Unresolved relative paths use the full Trossen camera allowance.
            w, h = 640, 360
    return max(4, ((w + 31) // 32) * ((h + 31) // 32)) + 4


def _budget(spec):
    sample = assemble_multiturn_sft(spec)
    # English protocol and prose: reserve a token per two letters, count
    # digits, punctuation and non-ASCII bytes separately, plus chat framing.
    system, *dialogue = sample["messages"]
    text = "\n".join(m["content"] for m in dialogue)
    cost = len(text.encode()) - sum(len(word) // 2 for word in re.findall("[a-zA-Z]+", text))
    # Fixed English robot protocols use <0.33 Qwen tokens/byte.
    cost += (len(system["content"].encode()) * 2 + 4) // 5
    return cost + 12 * len(sample["messages"]) + sum(map(_image_tokens, sample["images"]))


def _window(target, prior, picks, *, error_anchor=False, token_budget=7600):
    """Fold each skipped action exactly once, including when dropping an anchor."""
    while True:
        history = []
        folded = list(target.history)
        for i, h in enumerate(prior):
            if not h.actions:
                continue
            if i in picks:
                history.append(replace(h, prefix=tuple(folded)))
                folded = []
            else:
                folded.append({"actions": h.actions})
        turns = [h.turn for h in history] + target.metadata["visual_turns"]
        result = replace(
            target,
            prior_visual=tuple(history),
            history=tuple(folded),
            metadata={
                **target.metadata,
                **interaction(turns, error_anchor and len(picks) == 2),
            },
        )
        if not picks or _budget(result) <= token_budget:
            return result
        picks = picks[1:]


def adapt_generated_multiturn(episode_rows, *, token_budget=7600):
    """Adapt one causal episode prefix ending at a supervised target."""
    if not episode_rows:
        raise ValueError("Empty episode")
    target = episode_rows[-1]
    profile = adapter_for(target)
    spec = adapt_generated(target, history=())
    prior, eligible = [], []
    for i, row in enumerate(episode_rows[:-1]):
        if (
            row["episode_id"] != target["episode_id"]
            or row["turn"] >= episode_rows[i + 1]["turn"]
            or row.get("layout_hash", target["layout_hash"]) != target["layout_hash"]
            or row.get("split_group_id", target["layout_hash"]) != target["layout_hash"]
            or row.get("instruction", spec.task) != spec.task
            or adapter_for(row) != profile
        ):
            raise ValueError("Inconsistent episode, layout or turn order")
        actions = advanced_actions(row)
        obs = row.get("observation") or {}
        frames = obs.get("frames") or {}
        images = ()
        if actions and frames.keys() == profile.cameras.keys() and all(frames.values()):
            eligible.append(i)
            images = tuple(frames[name] for name in profile.cameras)
        prior.append(
            VisualHistory(
                row["turn"],
                obs.get("state"),
                images,
                actions,
                (),
                row.get("feedback_in"),
            )
        )
    anchor = _anchor(episode_rows, eligible[:-1])
    if eligible and episode_rows[eligible[-1]]["execution"].get("recovery_resolved"):
        anchor = None
    picks = ([] if anchor is None else [anchor]) + eligible[-1:]
    return _window(spec, prior, picks, error_anchor=anchor is not None, token_budget=token_budget)


def select_visual_window(episode_rows, *, token_budget=7600):
    """Return the original rows retained for visual conditioning, oldest first."""
    spec = adapt_generated_multiturn(episode_rows, token_budget=token_budget)
    return [row for row in episode_rows if row["turn"] in spec.metadata["visual_turns"]]


def adapt_posthoc_dialogue(slices, *, robot="fineart", limit=16, include_subtask=True, max_visual_turns=3):
    """Each item supplies adapt_posthoc kwargs and optional keyframe/error_anchor flags."""
    if not slices or max_visual_turns not in (1, 2, 3):
        raise ValueError("Expected forward slices and a one to three turn window")
    specs, times, errors, keys = [], [], [], []
    previous_end = {}
    for i, item in enumerate(slices):
        args = dict(item)
        record = args["record"]
        if args.pop("error_anchor", record.get("error_anchor", False)):
            errors.append(i)
        if args.pop("keyframe", record.get("keyframe", False)):
            keys.append(i)
        times.append(_start_times(record))
        if i and (
            times[-1].keys() != times[0].keys() or any(t <= times[-2][unit] for unit, t in times[-1].items())
        ):
            raise ValueError("Expected strictly increasing slice times")
        if any(t > times[-1][unit] for unit, t in previous_end.items()):
            raise ValueError("Overlapping slice crosses the next observation cutoff")
        previous_end = {}
        for unit, start in times[-1].items():
            field = "end_" + unit
            for obj in (record, record["action"]):
                if field in obj:
                    end = obj[field]
                    if type(end) is not int or end < start or end != previous_end.setdefault(unit, end):
                        raise ValueError("Invalid or conflicting end time")
        for name, value in (
            ("robot", robot),
            ("limit", limit),
            ("include_subtask", include_subtask),
        ):
            if args.setdefault(name, value) != value:
                raise ValueError("Inconsistent slice control profile")
        spec = adapt_posthoc(**args)
        if i and (
            spec.history
            or spec.task != specs[0].task
            or any(spec.metadata.get(k) != specs[0].metadata.get(k) for k in ("episode_id", "split_group_id"))
        ):
            raise ValueError("Inconsistent episode or duplicated history")
        if not spec.images or not all(spec.images):
            raise ValueError("Missing slice images")
        assemble_sft(spec)
        specs.append(spec)
    prior = []
    for spec in specs[:-1]:
        body = json.loads(spec.raw_text.partition("</think>\n\n")[2])
        if spec.mode == "rollout":
            actions = [s["action"] for s in body["rollout"]]
        else:
            actions = body["actions"] if spec.mode == "actions" else [body["action"]]
        prior.append(
            VisualHistory(
                spec.metadata["visual_turns"][0],
                spec.state,
                spec.images,
                actions,
                (),
                None,
            )
        )
    picks = [len(prior) - 1] if prior and max_visual_turns >= 2 else []
    if max_visual_turns == 3:
        earlier = [i for i in keys + errors if i < len(prior) - 1]
        if earlier:
            picks.insert(0, earlier[-1])
    return _window(
        replace(specs[-1], history=specs[0].history),
        prior,
        picks,
        error_anchor=bool(picks and picks[0] in errors),
    )


def _sample_metadata(item):
    return item.get("metadata", item)


def _key(sample):
    meta = _sample_metadata(sample)
    return (
        meta["split_group_id"],
        meta["episode_id"],
        meta.get("turn", meta.get("visual_turns", [None])[-1]),
    )


def _split_map(source):
    if isinstance(source, Mapping):
        return dict(source)
    from .core.codec import iter_jsonl

    result = {}
    for row in iter_jsonl(source):
        layout, component = row["split_group_id"], row["effective_split_group_id"]
        if result.setdefault(layout, component) != component:
            raise ValueError("Conflicting split groups")
    return result


class CoTSFTDataset:
    """One example per target, grouped by layout before choosing either view.

    Accept verified episodes (nested or a contiguous ledger), or exported
    single and multiturn rows, together or in separate iterables. Use the same
    validation_ratio across splits. Changing the mixing seed never moves a layout.
    """

    def __init__(
        self,
        records,
        *,
        think_mode="cot",
        adapter=None,
        interaction_mode=SINGLE,
        multiturn_ratio=0.5,
        seed=42,
        multiturn_records=(),
        split_groups=None,
        split_group_map: Mapping[str, str] | Path | str | None = None,
        split=None,
        validation_ratio=0.1,
    ):
        if split not in (None, "train", "validation") or not 0 <= validation_ratio <= 1:
            raise ValueError("Expected train or validation and a valid validation ratio")
        if interaction_mode not in (SINGLE, MULTI, "mixed") or not 0 <= multiturn_ratio <= 1:
            raise ValueError("Invalid interaction mode or ratio")
        if think_mode != "cot" and interaction_mode != SINGLE:
            raise ValueError("Visual history requires slow supervision")
        self.think_mode, self.adapter = think_mode, adapter
        self.mode, self.ratio, self.seed = interaction_mode, multiturn_ratio, seed
        self.multi = {}
        self.records = []
        for item in multiturn_records:
            self._add_multi(item)
        if isinstance(records, dict):
            records = records.values()
        elif (
            adapter is None
            and isinstance(records, (list, tuple))
            and records
            and isinstance(records[0], dict)
            and "supervision" in records[0]
        ):
            records = (list(group) for _, group in groupby(records, key=lambda row: row["episode_id"]))
        for item in records:
            if isinstance(item, (list, tuple)):
                for i, row in enumerate(item):
                    if (
                        row["episode_id"] != item[0]["episode_id"]
                        or row.get("layout_hash", item[-1].get("layout_hash")) != item[-1].get("layout_hash")
                        or (i and row["turn"] <= item[i - 1]["turn"])
                    ):
                        raise ValueError("Inconsistent episode or turn order")
                    if row["supervision"]["loss"] is True:
                        self.records.append((item, i))
            elif isinstance(item, dict) and _sample_metadata(item).get("interaction_mode") == MULTI:
                self._add_multi(item)
            else:
                self.records.append(item)
        if self.mode == MULTI:
            if self.records:
                self.records = [r for r in self.records if self._has_multi(r)]
            else:
                self.records = list(self.multi.values())
        if split_groups is not None or split is not None:
            components = None if split_group_map is None else _split_map(split_group_map)

            def effective(layout):
                if components is None:
                    return layout
                value = components.get(layout)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Missing effective split group")
                return value

            groups = None if split_groups is None else {effective(g) for g in split_groups}

            def belongs(item):
                group = self._metadata(item)["split_group_id"]
                if not group:
                    raise ValueError("Missing split group")
                group = effective(group)
                held_out = int(sha256_hex(str(group))[:16], 16) < validation_ratio * 2**64
                return (groups is None or group in groups) and (
                    split is None or held_out == (split == "validation")
                )

            self.records = [r for r in self.records if belongs(r)]

    def _add_multi(self, item):
        key = _key(item)
        if key in self.multi or _sample_metadata(item).get("dialogue_turns", 0) < 2:
            raise ValueError("Duplicate or invalid multiturn sample")
        self.multi[key] = item

    @staticmethod
    def _metadata(item):
        if isinstance(item, tuple):
            row = item[0][item[1]]
            return {
                "split_group_id": row["layout_hash"],
                "episode_id": row["episode_id"],
                "turn": row["turn"],
            }
        return item.metadata if isinstance(item, SFTSpec) else _sample_metadata(item)

    def _has_multi(self, item):
        if isinstance(item, tuple):
            return len(select_visual_window(item[0][: item[1] + 1])) >= 2
        return bool(self.multi and _key(self._metadata(item)) in self.multi)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        use_multi = self.mode == MULTI
        if self.mode == "mixed":
            digest = sha256_hex(compact([self.seed, *_key(self._metadata(item))]))
            use_multi = int(digest[:16], 16) < self.ratio * 2**64
        if isinstance(item, tuple):
            rows, i = item
            if use_multi:
                return assemble_multiturn_sft(rows[: i + 1])
            item = adapt_generated(
                rows[i],
                history=[{"actions": a} for r in rows[:i] if (a := advanced_actions(r))],
            )
        elif use_multi and self.multi:
            item = self.multi.get(_key(self._metadata(item)), item)
        if self.adapter and not isinstance(item, SFTSpec):
            item = self.adapter(item)
        if isinstance(item, dict) and "images" in item:
            return {
                "messages": item["messages"],
                "images": item["images"],
                "metadata": {
                    k: v for k, v in _sample_metadata(item).items() if k not in ("images", "messages")
                },
            }
        return assemble_sft(item, think_mode=self.think_mode)


def assemble_posthoc_sft_example(record, **kwargs):
    return {"messages": assemble_sft(adapt_posthoc(record, **kwargs))["messages"]}


def posthoc_examples():
    path = Path(__file__).parent / "validation/posthoc_examples.json"
    for example in json.loads(path.read_bytes()):
        label, source = example.pop("label"), example.pop("source")
        yield label, source, example["record"], assemble_posthoc_sft_example(**example)
