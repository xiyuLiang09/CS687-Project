"""Executable compatibility evidence; CPU-only synthetic tests, no trained-model scores."""

import inspect
import json

import torch
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2MLP,
    Qwen2RMSNorm,
)

from experiments.qwen.adapter import ROOT
from shared.paths import dump
from shared.taylor import graph, pruner_imports

torch.manual_seed(687)
tp, TaylorImportance = pruner_imports()
from LLMPruner.pruner.hf_llama_pruner import MagnitudeImportance

results = {
    "transformers": transformers.__version__,
    "torch": torch.__version__,
    "official_commit": (ROOT.parent / "results/llm_pruner_commit.txt")
    .read_text()
    .strip(),
    "tests": {},
}
for ratio in [0.1, 0.2]:
    m = torch.nn.Sequential(torch.nn.Linear(8, 256, bias=True))
    pruner = tp.pruner.MetaPruner(
        m,
        torch.randn(1, 8),
        importance=MagnitudeImportance(p=2, normalizer=None),
        ch_sparsity=ratio,
        consecutive_groups={m[0]: 128},
        root_instances=[m[0]],
        root_module_types=None,
    )
    try:
        pruner.step()
        outcome = {"exception": None, "remaining_width": m[0].out_features}
    except Exception as e:
        outcome = {"exception": type(e).__name__, "message": str(e)}
    outcome["channels_requested"] = 256 - int(256 * (1 - ratio))
    outcome["whole_groups"] = outcome["channels_requested"] // 128
    results["tests"]["official_two_kv_groups_" + str(ratio)] = outcome

cfg = Qwen2Config(
    vocab_size=256,
    hidden_size=96,
    intermediate_size=192,
    num_hidden_layers=1,
    num_attention_heads=12,
    num_key_value_heads=2,
    tie_word_embeddings=True,
)
cfg._attn_implementation = "eager"
model = Qwen2ForCausalLM(cfg).eval()
a = model.model.layers[0].self_attn
x = torch.tensor([[3, 8, 16]])
with torch.no_grad():
    assert torch.isfinite(model(x, use_cache=False).logits).all()
tp.prune_linear_out_channels(a.q_proj, list(range(48, 96)))
tp.prune_linear_out_channels(a.k_proj, list(range(8, 16)))
tp.prune_linear_out_channels(a.v_proj, list(range(8, 16)))
tp.prune_linear_in_channels(a.o_proj, list(range(48, 96)))
a.num_heads = 6
a.num_key_value_heads = 1
try:
    model(x, use_cache=False)
    results["tests"]["qwen_attention_after_llama3_metadata_update"] = {
        "exception": None
    }
except Exception as e:
    results["tests"]["qwen_attention_after_llama3_metadata_update"] = {
        "exception": type(e).__name__,
        "message": str(e),
    }
a.hidden_size = a.q_proj.out_features
with torch.no_grad():
    repaired = model(x, use_cache=False).logits
assert repaired.shape == (1, 3, 256) and torch.isfinite(repaired).all()
results["tests"]["qwen_attention_internal_width_repair"] = {
    "passes": True,
    "residual_width": cfg.hidden_size,
    "attention_internal_width": a.hidden_size,
}
results["tests"]["norm_registration"] = {
    "qwen_type": Qwen2RMSNorm.__name__,
    "llama_type": LlamaRMSNorm.__name__,
    "is_llama_instance": isinstance(Qwen2RMSNorm(96), LlamaRMSNorm),
    "math_similarity": "same RMSNorm formula; distinct Python types",
}

mlp = Qwen2MLP(Qwen2Config(hidden_size=16, intermediate_size=32)).float()
y = torch.randn(2, 4, 16)
mlp(y).square().mean().backward()
dg = graph(mlp, tp)
group = dg.get_pruning_group(
    mlp.gate_proj, tp.prune_linear_out_channels, idxs=list(range(32))
)
score = TaylorImportance(group_reduction="sum", normalizer=None, taylor="param_first")(
    group
)
manual = (
    (mlp.gate_proj.weight * mlp.gate_proj.weight.grad).abs().sum(1)
    + (mlp.up_proj.weight * mlp.up_proj.weight.grad).abs().sum(1)
    + (mlp.down_proj.weight * mlp.down_proj.weight.grad).abs().sum(0)
)
assert torch.allclose(score, manual, rtol=1e-5, atol=1e-7)
remove = torch.argsort(score)[:6].tolist()
with torch.no_grad():
    hidden = mlp.act_fn(mlp.gate_proj(y)) * mlp.up_proj(y)
    hidden[..., remove] = 0
    expected = mlp.down_proj(hidden)
group = dg.get_pruning_group(mlp.gate_proj, tp.prune_linear_out_channels, idxs=remove)
assert dg.check_pruning_group(group)
group.prune()
with torch.no_grad():
    actual = mlp(y)
assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
results["tests"]["qwen_ffn_official_scores_and_structural_pruning"] = {
    "passes": True,
    "manual_score_max_abs_error": float((score - manual).abs().max()),
    "mask_vs_structural_max_abs": float((expected - actual).abs().max()),
    "remaining_width": mlp.gate_proj.out_features,
}
results["qwen_attention_reshape_source"] = [
    s.strip()
    for s in inspect.getsource(Qwen2Attention.forward).splitlines()
    if "reshape" in s or "view(" in s
]
dump(ROOT / "results/compatibility_checks.json", results)
print(json.dumps(results, indent=2), flush=True)
