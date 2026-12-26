# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for the actual estimator and the policy update that consumes it."""

import pytest
import torch

from verl.trainer.core_algos import AdvantageEstimator, compute_advantage_return, compute_policy_loss


@pytest.mark.parametrize("name", ["opsd", "opd", AdvantageEstimator.OPSD, AdvantageEstimator.OPD])
def test_opsd_uses_detached_log_ratio_on_sampled_tokens(name):
    teacher = torch.tensor([[-0.5, -3.0, -1.0], [-0.25, -2.0, -9.0]], requires_grad=True)
    old = torch.tensor([[-1.0, -2.0, -1.0], [-1.5, -torch.inf, -5.0]], requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    advantages, returns = compute_advantage_return(
        name,
        teacher_log_probs=teacher,
        old_log_probs=old,
        response_mask=mask,
        token_level_rewards=torch.ones_like(old),
    )

    expected = torch.tensor([[0.5, -1.0, 0.0], [1.25, 0.0, 0.0]])
    for tensor in (advantages, returns):
        torch.testing.assert_close(tensor, expected)
        assert not tensor.requires_grad

    # With ratio=1 and token averaging, dL/dlogp = -A / valid_token_count.
    current = old.detach().clone().requires_grad_()
    loss, _ = compute_policy_loss(
        old_log_probs=old.detach(),
        log_probs=current,
        advantages=advantages,
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        clip_ratio_dual=3.0,
        tau_positive=1.0,
        tau_negative=1.05,
        loss_type="default",
        loss_avg_mode="token",
    )
    assert torch.isfinite(loss)
    loss.backward()
    torch.testing.assert_close(current.grad, -expected / mask.sum())
    assert teacher.grad is None and old.grad is None


def test_padding_cannot_poison_opsd_advantages():
    teacher = torch.tensor([[-1.0, -torch.inf, torch.nan]])
    old = torch.tensor([[-1.5, -torch.inf, -2.0]])
    advantages, _ = compute_advantage_return(
        "opsd", teacher_log_probs=teacher, old_log_probs=old, response_mask=torch.tensor([[True, False, False]])
    )
    torch.testing.assert_close(advantages, torch.tensor([[0.5, 0.0, 0.0]]))


@pytest.mark.parametrize("key", ["teacher_log_probs", "old_log_probs", "response_mask"])
def test_opsd_rejects_accidental_broadcasting(key):
    batch = {name: torch.ones(2, 3) for name in ("teacher_log_probs", "old_log_probs", "response_mask")}
    batch[key] = torch.ones(2, 1)
    with pytest.raises(ValueError, match="shape"):
        compute_advantage_return("opsd", **batch)


def test_opsd_rejects_empty_batch_before_reducing_metrics():
    values = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="valid response"):
        compute_advantage_return("opsd", teacher_log_probs=values, old_log_probs=values, response_mask=values)


def test_opsd_rejects_nonfinite_score_on_a_valid_token():
    with pytest.raises(ValueError, match="non-finite"):
        compute_advantage_return(
            "opsd",
            teacher_log_probs=torch.tensor([[-torch.inf]]),
            old_log_probs=torch.zeros(1, 1),
            response_mask=torch.ones(1, 1),
        )


def test_grpo_still_normalizes_rewards_within_each_group():
    mask = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 1]])
    rewards = torch.tensor([[0.0, 0.0], [0.0, 5.0], [2.0, 0.0], [0.0, 3.0]])
    advantages, _ = compute_advantage_return(
        "grpo", token_level_rewards=rewards, response_mask=mask, index=["a", "b", "a", "b"]
    )
    signs = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])
    torch.testing.assert_close(advantages, signs * mask / (2**0.5 + 1e-6))
