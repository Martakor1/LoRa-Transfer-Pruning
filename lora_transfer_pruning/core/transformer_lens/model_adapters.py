from typing_extensions import override

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.supported_architectures.deepseek_v2 import DeepSeekV2ArchitectureAdapter
from transformer_lens.model_bridge.supported_architectures.gemma4 import Gemma4ArchitectureAdapter
from transformer_lens.model_bridge.supported_architectures.gemma4_text import Gemma4TextArchitectureAdapter
from transformer_lens.model_bridge.supported_architectures.qwen3_moe import Qwen3MoeArchitectureAdapter

from .expert_bank_bridge import ExpertBankBridge


class Qwen3MoeArchitectureAdapterDefusedExperts(Qwen3MoeArchitectureAdapter):
    def __init__(self, cfg: TransformerBridgeConfig) -> None:
        super().__init__(cfg)
        mlp = self.component_mapping["blocks"].submodules["mlp"] # type: ignore
        mlp.submodules["experts"] = ExpertBankBridge(name="experts", optional=True)


class DeepSeekV2ArchitectureAdapterDefusedExperts(DeepSeekV2ArchitectureAdapter):
    
    @override
    def _build_mlp_bridge(self):
        mlp = super()._build_mlp_bridge()
        mlp.submodules["experts"] = ExpertBankBridge(name="experts", optional=True)
        return mlp


class Gemma4ArchitectureAdapterDefusedExperts(Gemma4ArchitectureAdapter):
    def __init__(self, cfg: TransformerBridgeConfig) -> None:
        super().__init__(cfg)
        self.component_mapping["blocks"].submodules["experts"] = ExpertBankBridge(name="experts", optional=True) #type: ignore


class Gemma4TextArchitectureAdapterDefusedExperts(Gemma4TextArchitectureAdapter):
    def __init__(self, cfg: TransformerBridgeConfig) -> None:
        super().__init__(cfg)
        self.component_mapping["blocks"].submodules["experts"] = ExpertBankBridge(name="experts", optional=True) #type: ignore
