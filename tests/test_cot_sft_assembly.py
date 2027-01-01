"""Generated examples must preserve the calibrated wire profile in both SFT views."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from wmllm.api.types import ArmState
from wmllm.dataset.cot.annotate.generate import build_request
from wmllm.dataset.cot.sft_assembly import CoTSFTDataset, adapt_generated, assemble_sft
from wmllm.dataset.cot.sim_adapters import get_sim_adapter
from wmllm.dataset.cot.validation.generate import compact, measured_outcome
from wmllm.protocols.robot_profile import source_part_keys


@pytest.mark.parametrize(
    "profile,reading,full",
    [
        (get_sim_adapter(), 44, 8.8),
        (get_sim_adapter("libero"), 40, 8.0),
        (get_sim_adapter("inspatio_mujoco"), 89, 8.9),
        (
            get_sim_adapter("robotwin", embodiment="Piper", width_cm=8.9, gripper_width_scale=1.0),
            89,
            8.9,
        ),
    ],
    ids=["trossen", "panda", "piper", "robotwin-piper"],
)
def test_generated_profile_projection(profile, reading, full):
    def state(mm):
        return profile.measurement(
            {
                name: ArmState(
                    position_mm=(10, 20, 30),
                    quaternion_xyzw=(0, 0, 0, 1),
                    carriage_mm=mm,
                )
                for name in profile.arms
            }
        )

    before, after = state(reading), state(reading - 5)
    arm, gripper = source_part_keys(profile.arms[0])
    assert before[gripper]["width"] == full
    outcome = measured_outcome(before, after)
    assert outcome[gripper]["width"] == -0.5 * profile.gripper_width_scale
    frames = {name: "ZmFrZQ==" for name in reversed(profile.cameras)}
    obs = {"frames": frames, "state": before}
    history = {
        "execution": {
            "feedback": {},
            "step_records": [{"advanced": True, "action": {arm: {"z": 1}}}],
        }
    }
    request, slow, fast = build_request(
        "Close on the block",
        obs,
        [history],
        mode="action",
        limit=16,
        effort="medium",
        profile=profile,
    )
    assert [f.camera for f in request.frames] == list(profile.cameras)
    control = compact({"subtask": "Grip", "action": {gripper: {"width": -1.0}}})
    text = (
        "The block rests on the table between the open fingers. Closing the gripper by 1 cm "
        "will reduce the clearance while keeping the wrist steady so that the block stays supported."
    )
    row = {
        **profile.metadata,
        "observation": obs,
        "messages": slow,
        "request_mode": "action",
        "instruction": "Close on the block",
        "supervision": {"loss": True},
        "feedback_in": {},
        "teacher_reply": {"raw_text": f"<think>\n{text}\n</think>\n\n{control}"},
        "execution": {"measured_outcomes": [outcome]},
        "max_steps_per_turn": 16,
        "include_subtask": True,
        "episode_id": "ep",
        "layout_hash": "a" * 64,
        "turn": 2,
    }
    spec = adapt_generated(row)
    assert assemble_sft(spec)["messages"][:-1] == slow
    sample = assemble_sft(spec, think_mode="fast")
    assert sample["messages"][:-1] == fast
    assert json.loads(sample["messages"][-1]["content"])["rollout"][0]["outcome"] == outcome
    tags = {
        "primary_task_tag": "容器置入",
        "primary_mechanism_tag": "标准自主",
        "capability_tags": ["深度净空", "容器置入", "标准自主"],
    }
    for mode in ("cot", "fast"):
        tagged = CoTSFTDataset([dict(row, **tags)], adapter=adapt_generated, think_mode=mode)[0]
        assert tags.items() <= tagged["metadata"].items()
        assert (
            compact(tagged["messages"]).encode()
            == compact(assemble_sft(spec, think_mode=mode)["messages"]).encode()
        )
    with pytest.raises(ValueError, match="Image count"):
        assemble_sft(replace(spec, images=spec.images[:-1]))
    frames["future"] = "ZmFrZQ=="
    with pytest.raises(ValueError, match="camera"):
        adapt_generated(row)
    with pytest.raises(ValueError, match="Width"):
        state(reading + 1)


def _turn(i, *, advance=True, loss=True, start="autonomous"):
    profile = get_sim_adapter()
    state = profile.measurement(
        {
            arm: ArmState(position_mm=(10, 20, 30), quaternion_xyzw=(0, 0, 0, 1), carriage_mm=30)
            for arm in profile.arms
        }
    )
    action = {"left_arm": {"z": i}}
    text = (
        "The block rests on the table between the open fingers. Raising the wrist by 1 cm "
        "will increase clearance above the rim without dragging the loose block across the table."
    )
    return {
        "episode_id": "ep",
        "layout_hash": "A",
        "split_group_id": "A",
        "turn": i,
        "start": start,
        "instruction": "Raise the wrist",
        "request_mode": "action",
        "include_subtask": False,
        "max_steps_per_turn": 16,
        "feedback_in": {},
        "supervision": {"loss": loss},
        "observation": {
            "state": state,
            "frames": {name: f"{i}-{name}" for name in reversed(profile.cameras)},
        },
        "execution": {
            "step_records": [{"action": action, "advanced": advance}],
            "feedback": {"status": "ok"},
        },
        "teacher_reply": {"raw_text": f"<think>\n{text}\n</think>\n\n" + compact({"action": action})},
    }


def test_window_folds_only_skipped_advances_and_preserves_target():
    from wmllm.dataset.cot.sft_assembly import (
        adapt_generated_multiturn,
        assemble_multiturn_sft,
        select_visual_window,
    )

    rows = [_turn(i) for i in range(1, 5)]
    assert [r["turn"] for r in select_visual_window(rows)] == [3, 4]
    rows[0]["start"] = "failure_recovery"
    rows[0]["supervision"]["loss"] = False
    rows[0]["teacher_reply"] = {"raw_text": "PRIVATE ANSWER"}
    rows[0]["execution"]["step_records"].append({"action": {"left_arm": {"z": 19}}, "advanced": False})
    spec = adapt_generated_multiturn(rows)
    sample = assemble_multiturn_sft(spec)
    assert sample["metadata"]["visual_turns"] == [1, 3, 4]
    assert sample["metadata"]["has_error_anchor"]
    assert sample["images"] == [f"{i}-{name}" for i in (1, 3, 4) for name in get_sim_adapter().cameras]
    msgs = sample["messages"]
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3
    assert all(m["loss"] is False and "<think>" not in m["content"] for m in msgs[2:-1:2])
    assert json.loads(msgs[2]["content"]) == {"action": {"left_arm": {"z": 1}}}
    assert "Executed prefix" not in msgs[1]["content"] + msgs[5]["content"]
    assert '[{"actions":[{"left_arm":{"z":2}}]}]' in msgs[3]["content"]
    assert msgs[-1] == {
        "role": "assistant",
        "content": rows[-1]["teacher_reply"]["raw_text"],
    }
    assert "PRIVATE" not in compact(sample)
    rows[0]["observation"]["frames"] = dict.fromkeys(get_sim_adapter().cameras, _large_image())
    short = assemble_multiturn_sft(rows)
    assert short["metadata"]["visual_turns"] == [3, 4] and not short["metadata"]["has_error_anchor"]
    assert '"z":1}' in short["messages"][1]["content"]
    assert len(short["images"]) == 8 and short["messages"][-1] == msgs[-1]
    rows[-1]["supervision"]["loss"] = False
    with pytest.raises(ValueError, match="Unsupervised"):
        adapt_generated_multiturn(rows)


def _large_image():
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1600, 1200)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_zero_progress_partial_error_and_mixed_split():
    from wmllm.dataset.cot.sft_assembly import assemble_multiturn_sft

    episode = [
        {
            "turn": 0,
            "episode_id": "ep",
            "supervision": {"loss": False},
            "injected_fault": True,
        },
        _turn(1, advance=False, loss=False),
        _turn(2),
        _turn(3),
        _turn(4),
    ]
    sample = assemble_multiturn_sft(episode[:3])
    assert sample["metadata"]["visual_turns"] == [2]
    assert "Executed prefix" not in sample["messages"][1]["content"]
    episode[2]["execution"]["feedback"] = {"status": "partial"}
    assert assemble_multiturn_sft(episode)["metadata"]["visual_turns"] == [2, 3, 4]
    episode[2]["execution"]["feedback"] = {"status": "ok"}
    singles = list(CoTSFTDataset([episode]))
    multi = list(CoTSFTDataset([episode], interaction_mode="multiturn_rethink"))
    assert [s["metadata"]["dialogue_turns"] for s in multi] == [2, 2]
    for ratio in (0, 0.5, 1):
        opts = {"interaction_mode": "mixed", "multiturn_ratio": ratio, "seed": 42}
        mixed = list(CoTSFTDataset([episode], **opts))
        assert mixed == list(CoTSFTDataset(singles, multiturn_records=multi, **opts))
        assert mixed[0] == singles[0]
        if ratio in (0, 1):
            assert mixed[1:] == (multi if ratio else singles[1:])
    assert list(CoTSFTDataset(episode)) == singles
    assert list(CoTSFTDataset(multi, interaction_mode="multiturn_rethink")) == multi
    train = list(CoTSFTDataset(singles + multi, interaction_mode="mixed", split="train"))
    held_out = list(CoTSFTDataset(singles + multi, interaction_mode="mixed", split="validation", seed=1))
    assert sorted(map(len, (train, held_out))) == [0, 3]
    assert not len(CoTSFTDataset(singles + multi, interaction_mode="mixed", split_groups={"B"}))
    episode[-1]["episode_id"] = "other"
    with pytest.raises(ValueError, match="episode"):
        assemble_multiturn_sft(episode)


def test_posthoc_dialogue_time_cutoffs_and_folded_visual_history():
    from wmllm.dataset.cot.sft_assembly import adapt_posthoc_dialogue

    slices = []
    for i in range(4):
        item = json.loads(Path("wmllm/dataset/cot/validation/posthoc_examples.json").read_bytes())[-1]
        del item["source"], item["label"]
        item["record"].update(
            episode_id="p",
            start_frame=74 + i,
            prior_memory=[
                {"confirmed_frame": 78, "memory": ["FUTURE"]},
            ],
        )
        item["images"] = [f"{i}-{k}" for k in range(4)]
        item["action_json"] = compact({"subtask": "Raise", "action": {"left_arm": {"z": i + 1}}})
        slices.append(item)
    assert assemble_sft(adapt_posthoc_dialogue(slices))["metadata"]["visual_turns"] == [
        76,
        77,
    ]
    slices[0]["record"]["end_frame"] = 76
    with pytest.raises(ValueError, match="Overlapping"):
        adapt_posthoc_dialogue(slices)
    del slices[0]["record"]["end_frame"]
    slices[0]["error_anchor"] = True
    sample = assemble_sft(adapt_posthoc_dialogue(slices))
    assert sample["metadata"]["visual_turns"] == [74, 76, 77]
    assert sample["metadata"]["has_error_anchor"] and "FUTURE" not in compact(sample)
    assert sample["messages"][2]["loss"] is False
    assert '"z":2}' in sample["messages"][3]["content"]
    assert assemble_sft(adapt_posthoc_dialogue(slices, max_visual_turns=2))["metadata"]["visual_turns"] == [
        76,
        77,
    ]
    with pytest.raises(ValueError, match="increasing"):
        adapt_posthoc_dialogue(slices[::-1])
    slices[0]["record"]["pre_state_mode"] = "posthoc_2A"
    with pytest.raises(ValueError, match="independent"):
        adapt_posthoc_dialogue(slices)
    slices[0]["forward_state"] = {"frame": 75, "summary": "FUTURE"}
    with pytest.raises(ValueError, match="cutoff"):
        adapt_posthoc_dialogue(slices)
