"""Prepare a model through independently callable stages."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from lora_transfer_pruning.adapter.model_loading.gptq_model_loader import GPTQModelLoader
from lora_transfer_pruning.port.expert_defuser import ExpertDefuser
from lora_transfer_pruning.port.lora_injector import LoraInjector
from lora_transfer_pruning.port.model_loader import ModelLoader
from lora_transfer_pruning.port.model_pretrain_acceleration import ModelPretrainAcceleration
from lora_transfer_pruning.port.model_quantizer import LayerFilter, ModelQuantizer

if TYPE_CHECKING:
    import torch
    from lora_transfer_pruning.core.transformer_lens.model_bridger import ModelBridger
    from peft import LoraConfig, PeftModel
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


class PrepareModelUseCase:
    """Prepare a pretrained model for LoRA training through a TransformerLens bridge."""

    def __init__(
        self,
        loader: ModelLoader | None = None,
        expert_defuser: ExpertDefuser | None = None,
        lora: LoraInjector | None = None,
        quantizer: ModelQuantizer | None = None,
        bridger: ModelBridger | None = None,
        pretrain_accelerator: ModelPretrainAcceleration | None = None,
    ) -> None:
        """Use the supplied adapters or the defaults for each stage."""
        if loader is None:
            from lora_transfer_pruning.adapter.model_loading.hugging_face_model_loader import HuggingFaceModelLoader

            loader = HuggingFaceModelLoader()
        if lora is None:
            import peft
            from lora_transfer_pruning.adapter.lora_injection.peft_lora_injector import PeftLoraInjector
            from lora_transfer_pruning.adapter.quantization.torchao_quantizer_int4.torchao_int4_linear import TorchAOInt4Linear

            lora = PeftLoraInjector(
                {TorchAOInt4Linear: peft.tuners.lora.layer.Linear}
            )
        if quantizer is None:
            from lora_transfer_pruning.adapter.quantization.torchao_quantizer_int4.torchao_quantizer_int4 import TorchAOQuantizerInt4

            quantizer = TorchAOQuantizerInt4()
        if bridger is None:
            from lora_transfer_pruning.core.transformer_lens.model_bridger import ModelBridger

            bridger = ModelBridger()
        if pretrain_accelerator is None:
            from lora_transfer_pruning.adapter.model_pretrain_acceleration.model_pretrain_accelerator import ModelPretrainAccelerator

            pretrain_accelerator = ModelPretrainAccelerator()
            
        if expert_defuser is None:
            from lora_transfer_pruning.adapter.expert_defusion.llm_compressor_expert_defuser import LLMCompressorExpertDefuser
            
            expert_defuser = LLMCompressorExpertDefuser()
            
        self._loader = loader
        self._expert_defuser = expert_defuser
        self._lora = lora
        self._quantizer = quantizer
        self._bridger = bridger
        self._pretrain_accelerator = pretrain_accelerator

    def load_quantize_lora_and_bridge(
        self,
        model_name: str | Path,
        lora_config: LoraConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype | Literal["auto"] = "auto",
        defuse_experts: bool = True,
        accelerate: bool = True,
    ) -> TransformerBridge:
        """Load -> defuse ->quantize -> inject LoRA -> bridge -> accelerate before training.

        Args:
            model_name: Hugging Face model ID or local checkpoint path.
            lora_config: Configuration passed to the LoRA injector.
            device: Device on which to perform quantization.
            dtype: Dtype to use when loading weights. Auto follows the checkpoint.
            defuse_experts: Whether to split fused MoE experts during loading.
            accelerate: Apply pretrain acceleration after bridging. Disable it if
                you will still replace parameters, and only then call `pretrain_accelerate`.
        """
        # GPTQ owns its expert layout. Otherwise let the injected defuser handle it once.
        is_gptq = isinstance(self._loader, GPTQModelLoader)
        model = self.load_model(model_name, dtype=dtype, defuse_experts=is_gptq and defuse_experts)
        if defuse_experts and not is_gptq:
            model = self.defuse_experts(model)
        model = self.quantize(model, device=device)
        adapted_model = self.add_lora(model, lora_config)
        bridge = self.bridge_model(adapted_model)
        return self.pretrain_accelerate(bridge) if accelerate else bridge

    def pretrain_accelerate(self, bridge: TransformerBridge) -> TransformerBridge:
        """Patch training bookkeeping after the bridge's parameter set is stable."""
        return self._pretrain_accelerator.apply_acceleration_patch(bridge)

    def load_model(
        self,
        model_name: str | Path,
        *,
        dtype: torch.dtype | Literal["auto"] = "auto",
        device_map: str | dict[str, str | int | torch.device] | torch.device | int | None = None,
        defuse_experts: bool = True, #for GPTQModelLoader TODO replace this parameter?
        **options: Any,
    ) -> PreTrainedModel:
        """Load the checkpoint and optionally split fused MoE expert weights."""
        return self._loader.load(
            model_name, dtype=dtype, device_map=device_map,
            defuse_experts=defuse_experts, **options,
        )
        
    def defuse_experts(self, model: PreTrainedModel) -> PreTrainedModel:
        """Split fused MoE expert weights into separate modules."""
        return self._expert_defuser.defuse(model)

    def add_lora(
        self,
        model: PreTrainedModel,
        config: LoraConfig,
        *,
        adapter_name: str = "default",
        autocast_adapter_dtype: bool = True,
    ) -> PeftModel:
        """Attach a named LoRA adapter using the supplied PEFT configuration."""
        return self._lora.add_lora(
            model, config, adapter_name=adapter_name,
            autocast_adapter_dtype=autocast_adapter_dtype,
        )

    def quantize(
        self,
        model: PreTrainedModel,
        *,
        device: torch.device | str | None = None,
        filter_fn: LayerFilter | None = None,
    ) -> PreTrainedModel:
        """Quantize eligible layers on device, or on their current devices."""
        return self._quantizer.quantize(model, device=device, filter_fn=filter_fn)

    def bridge_model(
        self,
        model: PreTrainedModel | PeftModel | TransformerBridge,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        model_name: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TransformerBridge:
        """Wrap the prepared model with TransformerLens or reuse an existing bridge."""
        return self._bridger.bridge(
            model, tokenizer=tokenizer, model_name=model_name, dtype=dtype,
        )
