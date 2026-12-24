from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from lora_transfer_pruning.port.expert_defuser import ExpertDefuser

if TYPE_CHECKING:
    from transformers import PreTrainedModel
    
from compressed_tensors.offload import remove_dispatch
from llmcompressor.modeling.moe.linearize import get_non_linearized_moes, linearize_moe


class LLMCompressorExpertDefuser(ExpertDefuser):
    """Convert fused MoE weights to LinearExperts2D with LLM Compressor 0.12.0."""

    @torch.no_grad()
    def defuse(self, model: PreTrainedModel) -> PreTrainedModel:
        modes = {name: bank.training for name, bank in get_non_linearized_moes(model)}
        if not modes:
            return model

        if getattr(model, "is_quantized", False) or getattr(model, "peft_config", None):
            raise ValueError("Defuse experts before quantization and LoRA injection")

        linearize_moe(model)

        remove_dispatch(model) #do this to avoid a CPU load that can keep routing inputs back to CPU after model.to("cuda").
        for name, training in modes.items():
            model.get_submodule(name).train(training)
        return model
