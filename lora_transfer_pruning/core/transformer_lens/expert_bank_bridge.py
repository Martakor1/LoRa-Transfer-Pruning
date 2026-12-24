from torch import nn
from transformer_lens.model_bridge.generalized_components.base import GeneralizedComponent
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge


class ExpertBridge(GeneralizedComponent):
    """One expert. Its original implementation owns the forward pass."""


class ExpertBankBridge(GeneralizedComponent):
    """Keep the original expert bank (ModuleList, etc) and let TransformerLens wrap its numbered experts."""

    def set_original_component(self, original_component: nn.Module) -> None:
        super().set_original_component(original_component)
        # LinearExperts2D (LLM Compressor lib) is a callable ModuleList with extra children such as act_fn.
        # we need to wrap it this way so that we can access the experts by index and keep the original forward pass.
        self.submodules = {
            key: ExpertBridge(
                name=key,
                submodules={
                    name: LinearBridge(name=name)
                    for name in ("gate_proj", "up_proj", "down_proj")
                    if isinstance(getattr(expert, name, None), nn.Module)
                },
            )
            for key, expert in original_component.named_children()
            if key.isdecimal()
        }

    def __getitem__(self, index: int) -> nn.Module:
        return self.submodules[str(index)]

    def __iter__(self):
        return iter(self.submodules.values())

    def __len__(self) -> int:
        return len(self.submodules)
