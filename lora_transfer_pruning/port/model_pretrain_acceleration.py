from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge


class ModelPretrainAcceleration(Protocol):
    """Reduce training bookkeeping overhead after model preparation."""

    def apply_acceleration_patch(self, model: TransformerBridge) -> TransformerBridge:
        """Patch the bridge and its source model in place and return the same bridge.

        Apply after adding adapters, pruning and moving the model. Parameter
        objects must remain unchanged afterwards!; refreshing the patch is needed
        after replacing them. Control child train/eval module's modes only through the root.
        """
        ...
