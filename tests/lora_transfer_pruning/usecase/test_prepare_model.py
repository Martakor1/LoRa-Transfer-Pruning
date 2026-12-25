from unittest.mock import Mock

import pytest
import torch
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn
from transformers import (
    AutoModelForCausalLM, DeepseekV2Config, DeepseekV2ForCausalLM, Gemma4ForCausalLM,
    LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM,
)
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from lora_transfer_pruning.adapter.expert_defusion.llm_compressor_expert_defuser import LLMCompressorExpertDefuser
from lora_transfer_pruning.adapter.model_loading.hugging_face_model_loader import HuggingFaceModelLoader
from lora_transfer_pruning.adapter.quantization.torchao_quantizer_int4.torchao_int4_linear import TorchAOInt4Linear
from lora_transfer_pruning.core.prune_task_type import GroupPruneTask, ModelPruneTask
from lora_transfer_pruning.core.transformer_lens.expert_bank_bridge import ExpertBankBridge, ExpertBridge
from lora_transfer_pruning.usecase.local_pruning import LocalPruning
from lora_transfer_pruning.usecase.prepare_model import PrepareModelUseCase
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge
from transformer_lens.model_bridge.supported_architectures.qwen3_moe import Qwen3MoeArchitectureAdapter


@pytest.mark.parametrize("with_acceleration", [True, False])
@pytest.mark.parametrize("defuse", [True, False])
def test_preparation_pipeline_accelerates_after_bridging(with_acceleration, defuse):
    ports = Mock()
    prepare = PrepareModelUseCase(
        loader=ports.loader,
        expert_defuser=ports.defuser,
        lora=ports.lora,
        quantizer=ports.quantizer,
        bridger=ports.bridger,
        pretrain_accelerator=ports.accelerator,
    )
    config = LoraConfig()
    options = {} if with_acceleration else {"accelerate": False}
    result = prepare.load_quantize_lora_and_bridge(
        "checkpoint", config, device="cpu", defuse_experts=defuse, **options
    )

    bridge = ports.bridger.bridge.return_value
    expected_order = ["loader.load"]
    assert ports.loader.load.call_args.kwargs["defuse_experts"] is False
    if defuse:
        expected_order.append("defuser.defuse")
        ports.defuser.defuse.assert_called_once_with(ports.loader.load.return_value)
    expected_order.extend(["quantizer.quantize", "lora.add_lora", "bridger.bridge"])
    if with_acceleration:
        expected_order.append("accelerator.apply_acceleration_patch")
        ports.accelerator.apply_acceleration_patch.assert_called_once_with(bridge)
        assert result is ports.accelerator.apply_acceleration_patch.return_value
    else:
        assert result is bridge
    assert [call[0] for call in ports.mock_calls] == expected_order


@pytest.mark.parametrize(
    ("model_class", "config_class", "expert_config", "backend"),
    [
        (LlamaForCausalLM, LlamaConfig, {}, None),
        *((
            Qwen3MoeForCausalLM,
            Qwen3MoeConfig,
            {"moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2},
            backend,
        ) for backend in ("defuser", "llmcompressor")),
    ],
    ids=["llama", "qwen3-moe", "qwen3-moe-llmcompressor"],
)
def test_preparation_preserves_trainable_lora_parameters(
    tmp_path, monkeypatch, model_class, config_class, expert_config, backend,
):
    if backend == "defuser":
        pytest.importorskip("defuser")
    prepare = PrepareModelUseCase()

    config = config_class(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        tie_word_embeddings=True, **expert_config,
    )
    tokens = torch.tensor([[1, 2, 3]])
    original = model_class(config).eval()
    original.save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token="<unk>")),
        unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<unk>", add_bos_token=True,
    )
    tokenizer.save_pretrained(tmp_path)
    base = prepare.load_model(tmp_path, local_files_only=True, defuse_experts=backend == "defuser")
    if backend == "llmcompressor":
        base = LLMCompressorExpertDefuser().defuse(base)
    torch.testing.assert_close(base(tokens).logits, original(tokens).logits, atol=1e-6, rtol=1e-5)
    if expert_config:
        experts = base.model.layers[0].mlp.experts
        assert isinstance(experts.get_submodule("0.up_proj"), nn.Linear)
        fused = prepare.load_model(tmp_path, local_files_only=True, defuse_experts=False)
        assert isinstance(fused.model.layers[0].mlp.experts.gate_up_proj, nn.Parameter)
    attention = base.model.layers[0].self_attn
    dense_projection = attention.q_proj
    with pytest.raises(ValueError, match="requires CUDA FP16/BF16"):
        prepare.quantize(base, device="cpu")
    assert attention.q_proj is dense_projection

    # Exercise LoRA and the bridge around a real packed INT4 layer on CPU.
    # Its forward uses the dense reference because the fused kernel needs CUDA.
    def reference_forward(layer, x):
        return nn.functional.linear(x, layer.reference_weight().to(x.dtype), layer.bias)

    monkeypatch.setattr(TorchAOInt4Linear, "forward", reference_forward)
    packed_projection = TorchAOInt4Linear.from_packed({
        "qweight": torch.full(
            (dense_projection.in_features // 2, dense_projection.out_features), 0x11, dtype=torch.uint8,
        ),
        "scales": torch.full((1, dense_projection.out_features), 0.125, dtype=torch.float16),
        "zeros": torch.zeros((1, dense_projection.out_features), dtype=torch.float16),
    }, device="cpu")
    attention.q_proj = packed_projection

    targets = ["q_proj", "up_proj"] if expert_config else ["q_proj"]
    lora_config = LoraConfig(r=2, target_modules=targets, task_type="CAUSAL_LM")
    model = prepare.add_lora(base, lora_config)
    assert lora_config.base_model_name_or_path is None
    assert model.peft_config["default"].base_model_name_or_path == str(tmp_path)
    original_grad_flags = {p: p.requires_grad for p in model.parameters()}
    expert_adapter_weights = [
        parameter
        for name, parameter in base.named_parameters()
        if ".experts." in name and ".up_proj.lora_B." in name
    ]
    projection = base.model.layers[0].self_attn.q_proj
    assert projection.base_layer is packed_projection
    for adapted in (model, base):
        with pytest.raises(TypeError, match="before adding LoRA"):
            prepare.quantize(adapted, device="cpu")

    bridge = prepare.bridge_model(model)
    assert bridge.original_model is base
    assert prepare.bridge_model(bridge) is bridge
    assert {p: p.requires_grad for p in model.parameters() if p in original_grad_flags} == original_grad_flags

    logits = bridge(input=tokens, use_cache=False, return_type="logits")
    logits.square().mean().backward()
    assert projection.lora_B["default"].weight.grad is not None
    if expert_config:
        assert any(parameter.grad is not None for parameter in expert_adapter_weights)


def test_loader_leaves_gptq_expert_layout_to_the_backend(monkeypatch):
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
    ))
    model.config.quantization_config = {"quant_method": "gptq"}
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", Mock(return_value=model))
    loader = HuggingFaceModelLoader()
    defuse = Mock()
    monkeypatch.setattr(loader, "_defuse", defuse)

    assert loader.load("checkpoint") is model
    defuse.assert_not_called()


def test_bridge_preserves_gptq_style_expert_projections_and_prune_paths(tmp_path):
    defuser = pytest.importorskip("defuser.modeling.unfused_moe.qwen3_moe")
    config = Qwen3MoeConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
        architectures=["Qwen3MoeForCausalLM"],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token="<unk>")),
        unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<unk>", add_bos_token=True,
    )
    tokenizer.save_pretrained(tmp_path)
    tokens = torch.tensor([[1, 2, 3]])
    prepare = PrepareModelUseCase()
    base = Qwen3MoeForCausalLM(config).eval()
    # This is the ModuleList layout used by GPTQModel's Qwen3 loader.
    base.model.layers[0].mlp = defuser.LinearQwen3MoeSparseMoeBlock(config)
    model = prepare.add_lora(base, LoraConfig(r=2, target_modules=["up_proj"], task_type="CAUSAL_LM")).eval()
    base.config._attn_implementation = "eager"
    expected = model(tokens, use_cache=False).logits.detach()
    original_expert = base.model.layers[0].mlp.experts[0]
    original_projections = {name: getattr(original_expert, name)
                            for name in ("gate_proj", "up_proj", "down_proj")}
    adapter_weights = [expert.up_proj.lora_B["default"].weight for expert in base.model.layers[0].mlp.experts]

    bridge = prepare.bridge_model(model, model_name=str(tmp_path))

    assert isinstance(bridge.blocks[0].mlp.experts, ExpertBankBridge)
    assert isinstance(bridge.adapter, Qwen3MoeArchitectureAdapter)
    expert = bridge.blocks[0].mlp.experts[0]
    assert expert.original_component is original_expert
    assert bridge.hook_dict["blocks.0.mlp.experts.0.up_proj.hook_out"] is expert.up_proj.hook_out
    for name, original in original_projections.items():
        projection = getattr(bridge.blocks[0].mlp.experts[0], name)
        assert isinstance(projection, LinearBridge)
        assert projection.original_component is original
    actual = bridge(input=tokens, use_cache=False, return_type="logits")
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert any(weight.grad is not None for weight in adapter_weights)

    name = "blocks.0.mlp.experts.0.up_proj"
    pruning = LocalPruning(bridge, tokens, peft_model=model)
    plan = pruning.get_torch_pruning_groups_and_structural_setups(
        ModelPruneTask({name: GroupPruneTask(cols=None, rows=[2, 5])}),
    )
    pruning.prepare_model_to_transfer_pruning([plan], rescale=False)
    assert not bridge.get_submodule(name)(torch.randn(1, config.hidden_size))[..., [2, 5]].any()


def test_bridge_keeps_defuser_routing_and_wraps_projections(tmp_path):
    defuser = pytest.importorskip("defuser")
    config = Qwen3MoeConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        moe_intermediate_size=32, num_experts=2, num_experts_per_tok=2,
        architectures=["Qwen3MoeForCausalLM"], attn_implementation="eager",
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token="<unk>")),
        unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<unk>", add_bos_token=True,
    )
    tokenizer.save_pretrained(tmp_path)
    prepare = PrepareModelUseCase()
    base = Qwen3MoeForCausalLM(config).eval()
    bank = base.model.layers[0].mlp.experts
    assert defuser.convert_model(base, cleanup_original=True)
    assert base.model.layers[0].mlp.experts is bank and not isinstance(bank, nn.ModuleList)
    expert = bank.get_submodule("0")
    model = prepare.add_lora(
        base, LoraConfig(r=2, target_modules=["up_proj"], task_type="CAUSAL_LM"),
    ).eval()
    originals = {name: getattr(expert, name) for name in ("gate_proj", "up_proj", "down_proj")}
    assert not isinstance(originals["up_proj"], nn.Linear)  # PEFT wraps this projection.
    weight = originals["up_proj"].lora_B["default"].weight
    tokens = torch.tensor([[1, 5, 9, 3]])
    expected = model(tokens, use_cache=False).logits
    expected.square().mean().backward()
    assert weight.grad is not None
    expected_gradient = weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    bridge = prepare.bridge_model(model, model_name=str(tmp_path))

    assert isinstance(bridge.adapter, Qwen3MoeArchitectureAdapter)
    new_bank = bridge.blocks[0].mlp.experts
    assert isinstance(new_bank, ExpertBankBridge)
    expert = new_bank[0]
    assert isinstance(expert, ExpertBridge)
    assert new_bank.original_component is bank
    for name, original in originals.items():
        projection = expert.get_submodule(name)
        assert isinstance(projection, LinearBridge)
        assert projection.original_component is original
        assert isinstance(projection.hook_in, HookPoint)
        assert isinstance(projection.hook_out, HookPoint)
        assert projection.training == original.training
    up = expert.get_submodule("up_proj")
    assert up.original_component.lora_B["default"].weight is weight
    assert prepare.bridge_model(bridge) is bridge
    assert expert.get_submodule("up_proj") is up

    seen = Mock(return_value=None)
    up.hook_out.add_hook(seen)
    try:
        actual = model(tokens, use_cache=False).logits
        torch.testing.assert_close(actual, expected.detach(), atol=1e-6, rtol=1e-5)
        actual.square().mean().backward()
        torch.testing.assert_close(weight.grad, expected_gradient, atol=1e-6, rtol=1e-5)
        seen.assert_called_once()
    finally:
        up.hook_out.remove_hooks()


@pytest.mark.parametrize("kind", ["qwen3", "deepseek", "gemma4"])
@pytest.mark.parametrize("defuse", [False, True], ids=["fused", "linearized"])
def test_bridge_preserves_expert_outputs(tmp_path, kind, defuse):
    common = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, vocab_size=32, attn_implementation="eager")
    if kind == "qwen3":
        config = Qwen3MoeConfig(**common, num_key_value_heads=2, head_dim=16,
                               moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
                               architectures=["Qwen3MoeForCausalLM"])
        model = Qwen3MoeForCausalLM(config).eval()
    elif kind == "deepseek":
        config = DeepseekV2Config(**common, num_key_value_heads=4, q_lora_rank=None, kv_lora_rank=32,
                                  qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16,
                                  n_routed_experts=4, n_shared_experts=2, moe_intermediate_size=32,
                                  num_experts_per_tok=2, first_k_dense_replace=1,
                                  architectures=["DeepseekV2ForCausalLM"])
        model = DeepseekV2ForCausalLM(config).eval()
    else:
        config = Gemma4TextConfig(**common, num_key_value_heads=2, head_dim=16, global_head_dim=16,
                                  vocab_size_per_layer_input=32, hidden_size_per_layer_input=0,
                                  num_kv_shared_layers=0, layer_types=["sliding_attention", "full_attention"],
                                  enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=32,
                                  architectures=["Gemma4ForCausalLM"])
        model = Gemma4ForCausalLM(config).eval()

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token="<unk>")),
        unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<unk>", add_bos_token=True,
    )
    tokenizer.save_pretrained(tmp_path)
    tokens = torch.tensor([[1, 2, 3, 5]])
    with torch.no_grad():
        expected = model(tokens, use_cache=False).logits
    parent = model.model.layers[1]
    if kind != "gemma4":
        parent = parent.mlp
    if defuse:
        LLMCompressorExpertDefuser().defuse(model)
    original_bank = parent.experts

    bridge = PrepareModelUseCase().bridge_model(model, model_name=str(tmp_path))
    bank = parent.experts
    assert isinstance(bank, ExpertBankBridge)
    assert bank.original_component is original_bank
    if defuse:
        assert len(bank) == 4
        assert isinstance(bank[0].up_proj, LinearBridge)
    else:
        assert not bank.submodules
    actual = bridge(input=tokens, use_cache=False, return_type="logits")
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    if defuse:
        assert any(expert.up_proj.weight.grad is not None for expert in bank)
    else:
        assert original_bank.gate_up_proj.grad is not None
