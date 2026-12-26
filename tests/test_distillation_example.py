# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Check generated Bash arguments against the same schema used by the training entry point."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from verl.trainer.config import PPOConfig


SCRIPT = "examples/qwen2_5_vl_3b_geo3k_opsd.sh"
BASH = shutil.which("bash")
if os.name == "nt":
    git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    BASH = str(git_bash) if git_bash.is_file() else None
pytestmark = pytest.mark.skipif(not BASH, reason="The training launcher requires Bash")


def preview(*args, **overrides):
    env = {**os.environ, "DRY_RUN": "1", "ADV_ESTIMATOR": "", "ROLLOUT_N": "", "TEACHER_MODEL_PATH": "", **overrides}
    return subprocess.run([BASH, SCRIPT, *args], env=env, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("mode, samples", [("opsd", 1), ("opd", 1), ("grpo", 4)])
def test_training_arguments(mode, samples):
    teacher = "checkpoints/my teacher" if mode == "opd" else ""
    result = preview("trainer.max_steps=2", ADV_ESTIMATOR=mode, TEACHER_MODEL_PATH=teacher, MODEL_PATH="my student")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[:3] == ["python3", "-m", "verl.trainer.main"]
    overrides = OmegaConf.from_dotlist(command[3:])
    config = OmegaConf.merge(OmegaConf.structured(PPOConfig()), OmegaConf.load(overrides.pop("config")), overrides)
    config = OmegaConf.to_object(config)
    config.deep_post_init()
    assert config.algorithm.adv_estimator == mode
    assert config.worker.actor.model.model_path == "my student"
    assert config.worker.teacher.model.model_path == (teacher or None)
    assert config.data.build_opsd_teacher == (mode == "opsd")
    assert config.worker.rollout.n == samples
    assert config.trainer.max_steps == 2
    assert config.trainer.logger == ["file", "wandb"]
    assert f"_{mode}_" in config.trainer.experiment_name
    if mode == "opd":
        assert config.algorithm.disable_kl and not config.trainer.find_last_checkpoint


@pytest.mark.parametrize(
    "args, message",
    [
        (["algorithm.adv_estimator=opd"], "TEACHER_MODEL_PATH"),
        (["algorithm.adv_estimator=grpo", "worker.rollout.n=1"], "GRPO"),
        (["worker.rollout.n=0"], "positive integer"),
        (["worker.teacher.model.model_path=teacher"], "ADV_ESTIMATOR=opd"),
    ],
)
def test_reject_unsafe_launches(args, message):
    result = preview(*args)
    assert result.returncode == 2 and message in result.stderr


def test_unlabeled_opd_without_validation():
    result = preview(
        "data.val_files=null",
        "data.train_prompt_only=true",
        "trainer.logger=[console]",
        ADV_ESTIMATOR="opd",
        TEACHER_MODEL_PATH="teacher",
    )
    assert result.returncode == 0, result.stderr
    overrides = OmegaConf.from_dotlist(shlex.split(result.stdout)[3:])
    config = OmegaConf.merge(OmegaConf.structured(PPOConfig()), OmegaConf.load(overrides.pop("config")), overrides)
    config = OmegaConf.to_object(config)
    config.deep_post_init()
    assert config.data.train_prompt_only and config.data.val_files is None
    assert config.trainer.logger == ["console"]
