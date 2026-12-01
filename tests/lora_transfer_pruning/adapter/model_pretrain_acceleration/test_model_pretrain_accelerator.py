from unittest.mock import Mock

import pytest
import torch
from torch import nn

from lora_transfer_pruning.adapter.model_pretrain_acceleration.model_pretrain_accelerator import (
    ModelPretrainAccelerator,
)


def test_parameter_cache_preserves_identity_gradients_and_root_only_iteration():
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 1))
    model.register_parameter('extra', nn.Parameter(torch.ones(())))
    model[0].requires_grad_(False)
    expected = tuple(model.parameters())
    root_only = tuple(model.parameters(recurse=False))
    traversal = Mock(wraps=model.named_parameters)
    model.named_parameters = traversal
    original = ModelPretrainAccelerator.cache_parameter_iteration(model)
    calls = traversal.call_count

    for _ in range(2):
        assert tuple(model.parameters()) == expected
    assert traversal.call_count == calls
    assert tuple(model.parameters(recurse=False)) == root_only
    model[0].requires_grad_(True)
    model(torch.ones(2, 3)).sum().backward()
    assert all(p.grad is not None for p in model[0].parameters())
    nn.utils.clip_grad_norm_(model.parameters(), 1.)
    model.zero_grad()
    assert all(p.grad is None for p in expected)
    object.__setattr__(model, 'parameters', original)
    assert tuple(model.parameters()) == expected


def test_refresh_does_not_stack_wrappers_or_keep_replaced_parameters():
    model = nn.Sequential(nn.Linear(3, 1))
    original = ModelPretrainAccelerator.cache_parameter_iteration(model)
    model[0] = nn.Linear(3, 2)
    assert ModelPretrainAccelerator.cache_parameter_iteration(model) is original
    assert tuple(model.parameters()) == tuple(original(True))


def test_train_shortcut_preserves_mode_transitions_and_boolean_validation():
    model = nn.Sequential(nn.Dropout(), nn.Linear(2, 2)).eval()
    child_train = Mock(wraps=model[0].train)
    model[0].train = child_train
    original = ModelPretrainAccelerator.skip_redundant_train(model)
    assert not model.training
    child_train.reset_mock()
    assert model.eval() is model
    child_train.assert_not_called()
    assert model.train() is model
    child_train.assert_called_once_with(True)
    model.train()
    assert child_train.call_count == 1
    model.eval()
    assert all(not child.training for child in model.modules())
    with pytest.raises(ValueError, match='boolean'):
        model.train(0)
    assert ModelPretrainAccelerator.skip_redundant_train(model) is original
    object.__setattr__(model, 'train', original)


def test_real_bridge_patch_preserves_forward_backward_and_source_entry_point(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({'<unk>': 0, '<s>': 1, '</s>': 2}, unk_token='<unk>')),
        unk_token='<unk>', bos_token='<s>', eos_token='</s>', pad_token='<unk>', add_bos_token=True,
    )
    tokenizer.save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tmp_path, local_files_only=True)
    source = LlamaForCausalLM(LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
    ))
    bridge = TransformerBridge.boot_transformers(
        'test-llama', hf_model=source, tokenizer=tokenizer, device='cpu', dtype=torch.float32,
    ).eval()
    tokens = torch.tensor([[1, 2, 3]])
    parameters = tuple(bridge.parameters())
    output = bridge(input=tokens)
    gradients = torch.autograd.grad(output.sum(), parameters, allow_unused=True)

    accelerator = ModelPretrainAccelerator()
    assert accelerator.apply_acceleration_patch(bridge) is bridge
    assert accelerator.apply_acceleration_patch(bridge) is bridge
    assert not bridge.training
    assert tuple(bridge.parameters()) == parameters
    assert tuple(source.parameters()) == parameters
    patched_output = bridge(input=tokens)
    patched_gradients = torch.autograd.grad(patched_output.sum(), parameters, allow_unused=True)
    torch.testing.assert_close(patched_output, output, rtol=0, atol=0)
    for expected, actual in zip(gradients, patched_gradients):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    bridge.train()
    assert source.training
    assert all(module.training for module in source.modules())
    bridge.eval()
    assert all(not module.training for module in source.modules())
