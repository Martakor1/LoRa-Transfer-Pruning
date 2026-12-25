from __future__ import annotations

from typing import TYPE_CHECKING, cast

from peft import PeftModel
from transformer_lens.factories.architecture_adapter_factory import ArchitectureAdapterFactory
from transformer_lens.model_bridge import TransformerBridge
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .model_adapters import (
    DeepSeekV2ArchitectureAdapterDefusedExperts,
    Gemma4ArchitectureAdapterDefusedExperts,
    Gemma4TextArchitectureAdapterDefusedExperts,
    Qwen3MoeArchitectureAdapterDefusedExperts,
)

if TYPE_CHECKING:
    import torch


class ModelBridger:
    _EXPERT_ADAPTERS = {
        "Qwen3MoeForCausalLM": Qwen3MoeArchitectureAdapterDefusedExperts,
        "DeepseekV2ForCausalLM": DeepSeekV2ArchitectureAdapterDefusedExperts,
        "Gemma4ForCausalLM": Gemma4TextArchitectureAdapterDefusedExperts,
        "Gemma4ForConditionalGeneration": Gemma4ArchitectureAdapterDefusedExperts,
    }

    @staticmethod
    def bridge(
        model: PreTrainedModel | PeftModel | TransformerBridge,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        model_name: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TransformerBridge:
        """Wrap a loaded model or return an existing bridge unchanged.

        Args:
            model: Loaded base model, PEFT model, or existing bridge.
            tokenizer: Tokenizer to use. None delegates selection to the bridge.
            model_name: Model identifier used to initialize the bridge. None uses
                the loaded model's identifier when available.
            dtype: Dtype for the bridge configuration. None uses the loaded
                model's dtype.
        """
        
        if isinstance(model, TransformerBridge):
            return model
        base = cast(PreTrainedModel, model.get_base_model()) if isinstance(model, PeftModel) else model
        trainable = {p for p in model.parameters() if p.requires_grad}

        # TransformerLens selects the registered architecture and configures attention.
        # Match cfg.dtype to the loaded weights and preserve their device placement.
        name = model_name or base.name_or_path or "external"
        dtype = base.dtype if dtype is None else dtype
        
        architecture = type(base).__name__
        adapter = ModelBridger._EXPERT_ADAPTERS.get(architecture)
        if adapter is not None:
            ArchitectureAdapterFactory.register_adapter(architecture, adapter)
        
        bridge = TransformerBridge.boot_transformers(
            name,
            hf_model=base,
            tokenizer=tokenizer,
            dtype=dtype,
            device=None if getattr(base, "hf_device_map", None) else base.device,
        )

        parameters = set(model.parameters())
        if not trainable <= parameters:
            raise RuntimeError("TransformerLens replaced trainable model parameters")

        # note: An unembedding bridge can add a trainable zero bias to a bias-free head.
        return bridge
