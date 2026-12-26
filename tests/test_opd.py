# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline external OPD integration using two tiny, locally initialized Qwen2 models."""

from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from verl.protocol import DataProto
from verl.trainer import ray_trainer
from verl.trainer.config import PPOConfig
from verl.trainer.core_algos import compute_policy_loss
from verl.trainer.metrics import compute_data_metrics, compute_timing_metrics
from verl.trainer.ray_trainer import compute_advantage
from verl.workers import fsdp_workers
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import FSDPWorker
from verl.workers.sharding_manager import FSDPUlyssesShardingManager


def tiny_qwen(width):
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=width,
            intermediate_size=width * 2,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            attn_implementation="eager",
        )
    )


def test_frozen_teacher_scores_student_rollout_and_only_student_updates(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        student = tiny_qwen(16)
        teacher = tiny_qwen(32)
    vocab = {str(i): i for i in range(16)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab)), pad_token="0", bos_token="1", eos_token="2"
    )
    teacher.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    config = PPOConfig()
    config.algorithm.adv_estimator = "opd"
    config.algorithm.disable_kl = True
    config.data.train_prompt_only = True
    config.worker.teacher.model.model_path = str(tmp_path)
    config.worker.teacher.fsdp.torch_dtype = "fp32"
    config.worker.actor.padding_free = False
    config.worker.actor.use_torch_compile = False
    config.worker.actor.micro_batch_size_per_device_for_experience = 1
    config.worker.rollout.temperature = 0.8
    config.deep_post_init()

    # Keep real checkpoint loading and worker dispatch, replacing only GPU/distributed plumbing.
    worker = FSDPWorker.__new__(FSDPWorker)
    worker._rank, worker._world_size = 0, 1
    worker.config = config.worker
    worker._has_teacher, worker._is_lora = True, False
    worker.tokenizer, worker.model_config = tokenizer, student.config
    worker.device_mesh = SimpleNamespace(ndim=1, get_local_rank=lambda _: 0)
    worker.ulysses_sharding_manager = FSDPUlyssesShardingManager(None)
    worker.fsdp_module = student
    worker.actor = DataParallelPPOActor(worker.config.actor, student)
    monkeypatch.setattr(fsdp_workers.dist, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_workers, "FSDP", lambda model, **kwargs: model)
    monkeypatch.setattr(fsdp_workers, "print_gpu_memory_usage", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    from_pretrained = AutoModelForCausalLM.from_pretrained

    def load_on_cpu(*args, **kwargs):
        kwargs["attn_implementation"] = "eager"
        return from_pretrained(*args, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_on_cpu)
    settings = worker.config.teacher
    worker._build_model_optimizer(settings.model, settings.fsdp, None, False, "teacher")
    worker.teacher_policy = DataParallelPPOActor(settings, worker.teacher_fsdp_module)
    assert worker.fsdp_module is student and worker.model_config is student.config
    assert worker.teacher_fsdp_module.config.hidden_size == 32
    assert not any(p.requires_grad for p in worker.teacher_fsdp_module.parameters())

    # No teacher prompts, verified answers, or KL reference are present in this batch.
    ids = torch.tensor([[1, 5, 3, 4, 2], [1, 6, 7, 2, 0]])
    temperature = config.worker.rollout.temperature
    data = DataProto.from_dict(
        tensors={
            "input_ids": ids,
            "position_ids": torch.arange(5).expand_as(ids),
            "attention_mask": ids.ne(0).long(),
            "responses": ids[:, -2:],
            "response_mask": ids[:, -2:].ne(0).long(),
        },
        meta_info={"temperature": temperature, "global_token_num": [5, 4]},
        non_tensors={"uid": np.array(["a", "b"], dtype=object)},
    )
    with torch.no_grad():
        logits = teacher.eval()(ids, attention_mask=data.batch["attention_mask"]).logits[:, 2:4] / temperature
        expected = logits.log_softmax(-1).gather(-1, ids[:, -2:, None]).squeeze(-1)
    old = worker.actor.compute_log_prob(data)
    data = data.union(worker.compute_opd_teacher_log_probs(data))
    torch.testing.assert_close(data.batch["teacher_log_probs"], expected)
    assert not torch.allclose(expected, old)
    data.batch["old_log_probs"] = old
    data = compute_advantage(data, "opd")
    assert "critic/rewards/mean" not in compute_data_metrics(data)
    mask = data.batch["response_mask"]
    torch.testing.assert_close(data.batch["advantages"], (expected - old) * mask)
    assert compute_timing_metrics(data, {"teacher": 0.009})["timing_per_token_ms/teacher"] == 1.0

    before = student.lm_head.weight.detach().clone()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    current = worker.actor._forward_micro_batch(dict(data.batch), temperature)
    loss, _ = compute_policy_loss(
        old_log_probs=old,
        log_probs=current,
        advantages=data.batch["advantages"],
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        clip_ratio_dual=3.0,
        tau_positive=1.0,
        tau_negative=1.05,
        loss_type="default",
        loss_avg_mode="token",
    )
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, student.lm_head.weight)
    for frozen, original in zip(worker.teacher_fsdp_module.parameters(), teacher.parameters()):
        assert frozen.grad is None
        torch.testing.assert_close(frozen, original, atol=0, rtol=0)


def test_prompt_only_training_step_never_requests_rewards_or_privileged_prompts(monkeypatch):
    config = PPOConfig()
    config.algorithm.adv_estimator = "opd"
    config.algorithm.disable_kl = True
    config.worker.teacher.model.model_path = "external"
    config.worker.actor.global_batch_size = config.data.rollout_batch_size = 2
    config.worker.actor.micro_batch_size_per_device_for_experience = 1
    config.data.train_prompt_only = True
    config.trainer.max_steps = 1
    config.trainer.find_last_checkpoint = False
    config.deep_post_init()
    inputs = {"input_ids": torch.tensor([[1, 3], [1, 4]]), "attention_mask": torch.ones(2, 2, dtype=torch.long)}
    trainer = ray_trainer.RayPPOTrainer(
        config=config,
        tokenizer=None,
        processor=None,
        train_dataloader=[inputs],
        val_dataloader=None,
        role_worker_mapping={},
        resource_pool_manager=SimpleNamespace(get_num_gpus=lambda: 1),
    )
    metrics = {}
    logger = SimpleNamespace(log=lambda data, step: metrics.update(data))
    monkeypatch.setattr(ray_trainer, "Tracker", lambda **kwargs: logger)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda: None)

    def rollout(prompts):
        assert "teacher_prompts" not in prompts.batch
        return DataProto.from_dict(
            tensors={
                "responses": torch.tensor([[2], [5]]),
                "response_mask": torch.ones(2, 1, dtype=torch.long),
                "attention_mask": torch.ones(2, 3, dtype=torch.long),
            }
        )

    def update(batch):
        assert "ground_truth" not in batch.non_tensor_batch
        assert "token_level_scores" not in batch.batch
        torch.testing.assert_close(batch.batch["advantages"], torch.full((2, 1), 0.5))
        return DataProto.from_dict(non_tensors={"actor/updates": np.array([1])})

    trainer.actor_rollout_ref_wg = SimpleNamespace(
        world_size=1,
        prepare_rollout_engine=lambda: None,
        release_rollout_engine=lambda: None,
        generate_sequences=rollout,
        update_actor=update,
        compute_log_probs=lambda _: DataProto.from_dict(tensors={"old_log_probs": torch.full((2, 1), -1.0)}),
        compute_opd_teacher_log_probs=lambda _: DataProto.from_dict(
            tensors={"teacher_log_probs": torch.full((2, 1), -0.5)}
        ),
    )
    trainer.fit()
    assert metrics["actor/updates"] == 1 and metrics["opd/advantage_mean"] == 0.5
    assert "critic/score/mean" not in metrics and "opsd/advantage_mean" not in metrics
