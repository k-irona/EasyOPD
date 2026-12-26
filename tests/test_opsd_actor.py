# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the teacher scoring path on CPU without downloading a model."""

from types import SimpleNamespace

import pytest
import torch

from verl.protocol import DataProto
from verl.workers.actor.config import ActorConfig
from verl.workers.actor.dp_actor import DataParallelPPOActor


class TinyCausalModel(torch.nn.Module):
    """Each prefix selects a different row of a small, deterministic logit table."""

    def __init__(self):
        super().__init__()
        ids = torch.arange(11, dtype=torch.float32)
        self.table = torch.nn.Parameter(-(ids[:, None] - ids).abs())

    def forward(self, input_ids, attention_mask, position_ids, use_cache):
        assert not use_cache and not self.training
        assert not torch.is_grad_enabled()
        prefix = (input_ids * attention_mask).cumsum(-1) % len(self.table)
        return SimpleNamespace(logits=self.table[prefix])


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("mrope", [False, True])
def test_teacher_scores_original_responses_in_original_order(dynamic, mrope):
    model = TinyCausalModel()
    config = ActorConfig(
        use_torch_compile=False,
        padding_free=False,
        dynamic_batching=dynamic,
        micro_batch_size_per_device_for_experience=1,
    )
    actor = DataParallelPPOActor(config, model)
    prompts = torch.tensor([[0, 0, 0, 7], [1, 3, 2, 4], [0, 0, 1, 4], [0, 1, 2, 3]])
    responses = torch.tensor([[8, 0, 0], [4, 1, 2], [2, 6, 0], [3, 4, 5]])
    mask = prompts.ne(0).long()
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    if mrope:
        # The position offset of each axis must survive continuation.
        positions = positions[:, None, :] + torch.arange(4)[None, :, None]
    batch = {
        "teacher_prompts": prompts,
        "teacher_attention_mask": mask,
        "teacher_position_ids": positions,
        "responses": responses,
        "response_mask": responses.ne(0).long(),
    }
    teacher = actor._build_opsd_teacher_micro_batch(batch)
    torch.testing.assert_close(teacher["input_ids"], torch.cat([prompts, responses], dim=-1))
    torch.testing.assert_close(teacher["attention_mask"], teacher["input_ids"].ne(0).long())
    expected_positions = torch.cat([positions, *(positions[..., -1:] + i for i in (1, 2, 3))], dim=-1)
    torch.testing.assert_close(teacher["position_ids"], expected_positions)

    temperature = 0.7
    data = DataProto.from_dict(tensors=batch, meta_info={"temperature": temperature})
    scores = actor.compute_opsd_teacher_log_prob(data)
    assert not scores.requires_grad
    assert "attention_mask" not in data.batch
    # Enumerate next-token predictions without using the actor's slicing or batch partitioning.
    expected = torch.empty_like(scores)
    for row, prompt in enumerate(prompts):
        prefix = prompt.sum().item()
        for step, token in enumerate(responses[row]):
            logits = model.table.detach()[prefix % len(model.table)] / temperature
            expected[row, step] = logits.log_softmax(-1)[token]
            prefix += token.item()
    torch.testing.assert_close(scores, expected)
