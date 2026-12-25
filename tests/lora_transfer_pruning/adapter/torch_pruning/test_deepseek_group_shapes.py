"""Real MLA dependency graph regression without a pretrained checkpoint."""
from types import SimpleNamespace

import pytest
import torch
import torch_pruning as tp
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, PreTrainedTokenizerFast
from transformer_lens.model_bridge import TransformerBridge

from lora_transfer_pruning.core.prune_task_type import GroupPruneTask, ModelPruneTask
from lora_transfer_pruning.core.torch_pruning_group_mapper import TorchPruningGroupMapper
from lora_transfer_pruning.usecase.local_pruning import LocalPruning


def make_bridge(num_layers=1, with_lora=False):
    config = DeepseekV2Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=32,
        q_lora_rank=None, kv_lora_rank=32, qk_nope_head_dim=16,
        qk_rope_head_dim=8, v_head_dim=16, n_routed_experts=2, num_experts_per_tok=1, first_k_dense_replace=1,
    )
    config.architectures = ["DeepseekV2ForCausalLM"]
    config._attn_implementation = 'eager'
    model = DeepseekV2ForCausalLM(config).half()
    if with_lora:
        model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"])).get_base_model()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({'<unk>': 0, '<s>': 1, '</s>': 2}, unk_token='<unk>')),
        unk_token='<unk>', bos_token='<s>', eos_token='</s>', pad_token='<unk>',
        name_or_path='tiny-local-tokenizer', add_bos_token=True,
    )
    return TransformerBridge.boot_transformers(
        'deepseek-ai/DeepSeek-V2-Lite-Chat', hf_model=model,
        tokenizer=tokenizer, dtype=torch.float16,
    ).eval()


def test_mla_hooks_once_per_projection_across_two_blocks():
    bridge = make_bridge(num_layers=2, with_lora=True)
    group = []
    for i, block in enumerate(bridge.blocks):
        proj = block.attn.q_proj.original_component
        layers = [proj.base_layer, proj.lora_B["default"]]
        for layer in (layers if i == 0 else reversed(layers)):
            dep = SimpleNamespace(
                layer=layer, pruning_fn=tp.prune_linear_out_channels,
                target=SimpleNamespace(name=f"blocks.{i}.attn.q_proj._original_component"),
            )
            group.append((dep, [1, 25, 49, 73]))

    TorchPruningGroupMapper.prepare_group_for_transfer_pruning(
        bridge, group, rescale=False, prune_task_name="default", active_adapters_source=lambda: ["default"]
    )
    for block in bridge.blocks:
        attn = block.attn
        assert len(attn.q_proj.hook_out.fwd_hooks) == 1
        scores = torch.ones(1, 4, 2, 2)
        torch.testing.assert_close(attn.hook_attn_scores(scores), scores * (24 / 23) ** 0.5)


@pytest.mark.parametrize('indices, latent', [([1], None), ([18], None), ([1, 18], None), ([1, 18], [3, 5])])
def test_deepseek_q_mask_and_latent_boundaries(indices, latent):
    bridge = make_bridge()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    local = LocalPruning(bridge, tokens)
    plan = local.get_torch_pruning_groups_and_structural_setups(ModelPruneTask({
        'blocks.0.attn.q_proj': GroupPruneTask(cols=None, rows=indices, kv_lora_idxs_deepseek=latent),
    }))
    attn = bridge.blocks[0].attn
    q = attn.q_proj.original_component
    nope_removed = int(1 in indices)
    rope_removed = 2 if 18 in indices else 0
    q_local = ([1] if nope_removed else []) + ([18, 19] if rope_removed else [])
    expected_indices = sorted(h * 24 + i for h in range(4) for i in q_local)
    q_ops = [(dep, idxs) for dep, idxs in plan.groups[0] if dep.target.module is q]
    assert len(q_ops) == 1
    assert sorted(q_ops[0][1]) == expected_indices
    local.prepare_model_to_transfer_pruning_from_groups(plan.groups, rescale=False)
    try:
        reference = bridge(input=tokens, use_cache=False, return_type="logits").detach()
    finally:
        bridge.reset_hooks()
    for setup in plan.structural_setups:
        setup()
    for group in plan.groups:
        group.prune()
    assert q.out_features == 4 * (24 - nope_removed - rope_removed)
    rank = 32 - len(latent or [])
    assert attn.kv_b_proj.original_component.in_features == rank
    assert attn.kv_a_layernorm.original_component.weight.shape == (rank,)
    assert attn.kv_b_proj.original_component.out_features == 4 * (32 - nope_removed)
    assert attn.kv_a_proj_with_mqa.original_component.out_features == rank + 8 - rope_removed
    assert attn.o_proj.original_component.in_features == 64
    result = bridge(input=tokens, use_cache=False, return_type='logits')
    assert result.shape == (1, 5, 32)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, reference, atol=1e-3, rtol=1e-3)
