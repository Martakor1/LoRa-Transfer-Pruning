import torch
from torch import nn
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from lora_transfer_pruning.adapter.expert_defusion.llm_compressor_expert_defuser import (
    LLMCompressorExpertDefuser,
)


def test_defuse_preserves_qwen_outputs_and_removes_dispatch():
    config = Qwen3MoeConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
        attn_implementation="eager",
    )
    model = Qwen3MoeForCausalLM(config).eval()
    tokens = torch.tensor([[1, 2, 3, 5]])
    expected = model(tokens, use_cache=False).logits.detach()
    mlp = model.model.layers[0].mlp
    gate, up = mlp.experts.gate_up_proj.detach().chunk(2, dim=1)
    down = mlp.experts.down_proj.detach()

    defuser = LLMCompressorExpertDefuser()
    assert defuser.defuse(model) is model
    bank = mlp.experts
    assert isinstance(bank, nn.ModuleList)
    assert not any(module.training for module in bank.modules())
    assert not any(hasattr(module, "_original_forward_func") for module in bank.modules())
    for i in range(config.num_experts):
        torch.testing.assert_close(bank[i].gate_proj.weight, gate[i])
        torch.testing.assert_close(bank[i].up_proj.weight, up[i])
        torch.testing.assert_close(bank[i].down_proj.weight, down[i])

    assert defuser.defuse(model) is model
    assert mlp.experts is bank
    actual = model(tokens, use_cache=False).logits
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert any(bank[i].up_proj.weight.grad is not None for i in range(config.num_experts))
