from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class ExpertDefuser(Protocol):
    """Expose individual MoE expert projections before quantization and LoRA."""

    def defuse(self, model: PreTrainedModel) -> PreTrainedModel:
        """Split supported fused expert banks (ModuleList, etc...) in place and return the same model.

        Accept a loaded, unquantized model before attaching adapters or creating
        an optimizer. Dense models (MLP without MOE) and already separated experts are unchanged.
        """
        ...
