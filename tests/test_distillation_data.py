# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""No remote dataset, tokenizer or model files are needed for these examples."""

import pytest
import torch

from verl.trainer.config import PPOConfig
from verl.utils import dataset


class ByteTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt, tokenize=True):
        assert add_generation_prompt
        text = messages[0]["content"]
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def __call__(self, texts, add_special_tokens, return_tensors):
        ids = torch.tensor([self.encode(text) for text in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def make_dataset(monkeypatch, example, **options):
    monkeypatch.setattr(dataset, "load_dataset", lambda *args, **kwargs: [dict(example)])
    return dataset.RLHFDataset(
        "fixture",
        ByteTokenizer(),
        None,
        max_prompt_length=32,
        max_teacher_prompt_length=192,
        filter_overlong_prompts=False,
        **options,
    )


@pytest.mark.parametrize("fields", [{}, {"answer": "hidden"}])
def test_opd_prompt_only_works_without_labels_and_drops_unused_answers(monkeypatch, fields):
    samples = make_dataset(monkeypatch, {"prompt": "Question", **fields}, prompt_only=True)
    row = samples[0]
    assert set(row) == {"input_ids", "attention_mask", "position_ids", "raw_prompt_ids"}
    assert bytes(row["raw_prompt_ids"]) == b"Question"


def test_opsd_answer_only_reaches_teacher_and_teacher_budget_is_checked(monkeypatch):
    example = {"prompt": "Question", "answer": 0}
    samples = make_dataset(monkeypatch, example, build_opsd_teacher=True)
    assert samples._filter_overlong_prompts(example)
    row = samples[0]
    assert bytes(row["raw_prompt_ids"]) == b"Question"
    teacher = bytes(row["teacher_prompts"][row["teacher_attention_mask"].bool()].tolist())
    assert teacher.startswith(b"Verified answer:\n0\n") and teacher.endswith(b"Question")
    samples.max_teacher_prompt_length = len(teacher) - 1
    assert not samples._filter_overlong_prompts(example)


@pytest.mark.parametrize("key, tag", [("images", "image"), ("videos", "video")])
def test_opsd_preserves_media_order(monkeypatch, key, tag):
    example = {key: [], "prompt": f"<{tag}>first<{tag}>second", "answer": "verified"}
    samples = make_dataset(monkeypatch, example, build_opsd_teacher=True)
    student = samples._build_messages(example)[0]["content"]
    teacher = samples._build_opsd_teacher_messages(example)[0]["content"]
    assert teacher[1:] == student
    assert [item["type"] for item in student] == [tag, "text", tag, "text"]
    assert "verified" in teacher[0]["text"]


@pytest.mark.parametrize("answer", [None, "", "  "])
def test_opsd_requires_a_verified_answer(monkeypatch, answer):
    samples = make_dataset(monkeypatch, {"prompt": "x", "answer": answer}, build_opsd_teacher=True)
    with pytest.raises(ValueError, match="verified answer"):
        samples[0]


def test_prompt_only_disallows_filtering_by_reward():
    config = PPOConfig()
    config.data.train_prompt_only = True
    config.algorithm.adv_estimator = "opd"
    config.worker.teacher.model.model_path = "external"
    config.algorithm.online_filtering = True
    with pytest.raises(ValueError, match="online filtering"):
        config.deep_post_init()
