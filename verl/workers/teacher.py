# Copyright 2026 EasyOPD contributors
# SPDX-License-Identifier: Apache-2.0

"""Check that the external teacher can score the actor's token IDs directly."""

from transformers import AutoConfig, PretrainedConfig, PreTrainedTokenizerBase

from ..utils.tokenizer import get_tokenizer
from .actor.config import ModelConfig


def load_teacher_config(
    model: ModelConfig, actor_config: PretrainedConfig, actor_tokenizer: PreTrainedTokenizerBase
) -> PretrainedConfig:
    """Load teacher metadata without replacing the rollout tokenizer or model config."""
    tokenizer = get_tokenizer(model.tokenizer_path, trust_remote_code=model.trust_remote_code, use_fast=True)
    # Equal vocabulary sizes alone do not guarantee equal meanings for token IDs.
    vocab = actor_tokenizer.get_vocab()
    if tokenizer.get_vocab() != vocab:
        raise ValueError("OPD requires identical student and teacher token-to-ID mappings.")
    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(tokenizer, field) != getattr(actor_tokenizer, field):
            raise ValueError(f"OPD requires matching {field} in the student and teacher tokenizers.")

    config = AutoConfig.from_pretrained(
        model.model_path, trust_remote_code=model.trust_remote_code, **model.override_config
    )
    text_config = getattr(config, "text_config", config)
    if text_config.vocab_size <= max(vocab.values()):
        raise ValueError("The OPD teacher vocabulary cannot cover all student token IDs.")

    # The rollout processor and the actor's position IDs are shared by both passes.
    if hasattr(config, "vision_config") or hasattr(actor_config, "vision_config"):
        if config.model_type != actor_config.model_type:
            raise ValueError("Multimodal OPD requires the same model family and image processor layout.")
        for field in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            if getattr(config, field, None) != getattr(actor_config, field, None):
                raise ValueError(f"Multimodal OPD requires matching {field}.")
        for field in ("patch_size", "temporal_patch_size", "spatial_merge_size"):
            if getattr(config.vision_config, field, None) != getattr(actor_config.vision_config, field, None):
                raise ValueError(f"Multimodal OPD requires matching vision {field}.")

    return config
