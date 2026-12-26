# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Distillation configuration must resolve before Ray starts any GPU workers."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.trainer.config import PPOConfig
from verl.workers import teacher


def test_trainer_logger_defaults_and_overrides():
    defaults = OmegaConf.structured(PPOConfig())
    assert OmegaConf.to_object(defaults).trainer.logger == ["console", "wandb"]
    for backends in (["console"], ["console", "file", "tensorboard"]):
        merged = OmegaConf.merge(defaults, {"trainer": {"logger": backends}})
        assert OmegaConf.to_object(merged).trainer.logger == backends


def test_external_teacher_is_independent_of_kl_and_self_distillation():
    config = OmegaConf.merge(
        OmegaConf.structured(PPOConfig()),
        OmegaConf.from_dotlist(
            [
                "worker.actor.model.model_path=student",
                "worker.teacher.model.model_path=external",
                "worker.actor.micro_batch_size_per_device_for_experience=3",
                "algorithm.adv_estimator=opd",
                "algorithm.disable_kl=true",
                "worker.rollout.n=1",
            ]
        ),
    )
    config = OmegaConf.to_object(config)
    config.deep_post_init()
    assert config.algorithm.adv_estimator == "opd"
    assert not config.data.build_opsd_teacher and not config.data.build_opd_teacher
    assert config.worker.actor.disable_kl
    assert config.worker.actor.model.tokenizer_path == "student"
    assert config.worker.teacher.model.tokenizer_path == "external"
    assert not config.worker.teacher.model.trust_remote_code
    assert config.worker.teacher.micro_batch_size_per_device_for_experience == 3
    assert config.worker.teacher.fsdp is not config.worker.ref.fsdp


def test_legacy_opd_is_explicitly_migrated():
    config = PPOConfig()
    config.algorithm.adv_estimator = "opd"
    with pytest.warns(FutureWarning, match="OPSD"):
        config.deep_post_init()
    assert config.algorithm.adv_estimator == "opsd"
    assert config.data.build_opsd_teacher and config.data.build_opd_teacher


def test_explicit_reference_is_separate_from_the_teacher():
    config = PPOConfig()
    config.algorithm.adv_estimator = "opd"
    config.worker.teacher.model.model_path = "external"
    with pytest.warns(UserWarning, match="actor loss"):
        config.deep_post_init()
    assert config.algorithm.use_kl_loss and config.worker.actor.use_kl_loss
    assert not config.worker.actor.disable_kl


@pytest.mark.parametrize("mode", ["opsd", "opd"])
def test_reject_zero_scoring_temperature(mode):
    config = PPOConfig()
    config.algorithm.adv_estimator = mode
    config.worker.rollout.temperature = 0.0
    if mode == "opd":
        config.worker.teacher.model.model_path = "external"
    with pytest.raises(ValueError, match="temperature"):
        config.deep_post_init()


@pytest.mark.parametrize("estimator", ["grpo", "opsd"])
def test_unused_external_teacher_is_an_error(estimator):
    config = PPOConfig()
    config.algorithm.adv_estimator = estimator
    config.worker.teacher.model.model_path = "teacher"
    with pytest.raises(ValueError, match="adv_estimator=opd"):
        config.deep_post_init()


def test_opd_rejects_privileged_teacher_prompts():
    config = PPOConfig()
    config.algorithm.adv_estimator = "opd"
    config.worker.teacher.model.model_path = "teacher"
    config.data.build_opsd_teacher = True
    with pytest.raises(ValueError, match="privileged"):
        config.deep_post_init()


@pytest.mark.parametrize("mismatch", ["mapping", "eos_token_id", "vocabulary", "image_token_id", "patch_size"])
def test_incompatible_teachers_fail_before_loading_weights(monkeypatch, mismatch):
    actor_tokens = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}, bos_token_id=0, eos_token_id=1, pad_token_id=1)
    teacher_tokens = SimpleNamespace(**vars(actor_tokens))
    actor = SimpleNamespace(model_type="tiny", image_token_id=0, vision_config=SimpleNamespace(patch_size=2))
    external = SimpleNamespace(**vars(actor), vocab_size=2)
    if mismatch == "mapping":
        teacher_tokens.get_vocab = lambda: {"a": 1, "b": 0}
    elif mismatch == "eos_token_id":
        teacher_tokens.eos_token_id = 0
    elif mismatch == "vocabulary":
        external.vocab_size = 1
    elif mismatch == "image_token_id":
        external.image_token_id = 1
    elif mismatch == "patch_size":
        external.vision_config = SimpleNamespace(patch_size=4)

    monkeypatch.setattr(teacher, "get_tokenizer", lambda *args, **kwargs: teacher_tokens)
    monkeypatch.setattr(teacher.AutoConfig, "from_pretrained", lambda *args, **kwargs: external)
    with pytest.raises(ValueError, match=mismatch):
        teacher.load_teacher_config(PPOConfig().worker.teacher.model, actor, actor_tokens)
