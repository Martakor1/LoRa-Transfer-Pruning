from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

from torch import nn

from lora_transfer_pruning.port.model_pretrain_acceleration import ModelPretrainAcceleration

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge


class ModelPretrainAccelerator(ModelPretrainAcceleration):
    """Cache model.parameter() references and skip redundant recursive train() from Trainer.

    Intended for a prepared, structurally stable model. 
    After using this accelerator, the model should not be modified in ways that change its parameter set or child module structure. 
    The accelerator is compatible with PEFT adapters, but does not support dynamic adapter replacement or removal.
    """

    def apply_acceleration_patch(self, model: TransformerBridge) -> TransformerBridge:
        """Apply the acceleration patch to the model."""
        # The source model also serves as the HF/PEFT training entry point.
        for target in (model.original_model, model):
            self.cache_parameter_iteration(target)
            self.skip_redundant_train(target)
        return model

    @staticmethod
    def cache_parameter_iteration(model: nn.Module) -> Callable[[bool], Iterator[nn.Parameter]]:
        """Cache all model.parameters(), including frozen ones, and return the original method.

        Changing values, gradients or requires_grad keeps the cache valid.
        Adding/removing/replacing parameters requires refreshing this cache.
        You can restore the original method with object.__setattr__(model, 'parameters', returned_method).
        """
        original_method = cast(
            Callable[[bool], Iterator[nn.Parameter]],
            model.__dict__.get('_pretrain_original_parameters', model.parameters),
        )
        parameters = tuple(original_method(True))

        def cached_recursive_parameters(recurse: bool = True) -> Iterator[nn.Parameter]:
            return iter(parameters) if recurse else original_method(False)

        object.__setattr__(model, '_pretrain_original_parameters', original_method)
        object.__setattr__(model, 'parameters', cached_recursive_parameters)
        return original_method

    @staticmethod
    def skip_redundant_train(model: nn.Module) -> Callable[[bool], nn.Module]:
        """If model.training already matches the requested mode 
        - do nothing, instead of recursion over all modules.
        You can restore the original method with object.__setattr__(model, 'train', returned_method).
        """
        original = cast(
            Callable[[bool], nn.Module],
            model.__dict__.get('_pretrain_original_train', model.train),
        )
        original(model.training)

        def train(mode: bool = True) -> nn.Module:
            if model.training is not mode:
                original(mode)
            return model

        object.__setattr__(model, '_pretrain_original_train', original)
        object.__setattr__(model, 'train', train)
        return original
