"""Taylor scoring for FFN channel pruning."""

import gc
import json
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.paths import P as ROOT
from shared.paths import dump

SEED = 687


def setup():
    """Use the pilot seed and backend settings before loading the model."""
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False


def pruner_imports():
    """Import Taylor scoring and dependency tracing from the pinned checkout."""
    sys.path.insert(0, str(ROOT / "vendor/LLM-Pruner"))
    import LLMPruner.torch_pruning as tp
    from LLMPruner.pruner.hf_llama_pruner import TaylorImportance

    return tp, TaylorImportance


def input_tensor(ids):
    """Move one sequence to the GPU with a batch dimension."""
    return torch.tensor([ids], device="cuda")


def count(m):
    """Count scalar parameters, including frozen weights."""
    return sum(p.numel() for p in m.parameters())


def graph(mlp, tp):
    """Trace the coupled linear projections for structural pruning."""
    with torch.enable_grad():
        return tp.DependencyGraph().build_dependency(
            mlp,
            example_inputs=torch.randn(
                1,
                2,
                mlp.gate_proj.in_features,
                device=mlp.gate_proj.weight.device,
                dtype=mlp.gate_proj.weight.dtype,
            ),
        )


def score(root, model_dir):
    """Rank channels by their first-order Taylor importance on the calibration set."""
    target = root / "results/taylor_scores.npy"
    if target.exists():
        print("SCORES_EXIST", flush=True)
        return
    tp, TaylorImportance = pruner_imports()
    imp = TaylorImportance(group_reduction="sum", normalizer=None, taylor="param_first")
    data = json.loads((root / "data/prepared.json").read_text())
    m = load(model_dir)
    for p in m.parameters():
        p.requires_grad_(False)
    for l in m.model.layers:
        l.mlp.float()
        for p in l.mlp.parameters():
            p.requires_grad_(True)
    m.config.use_cache = False
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for i, seq in enumerate(data["calibration"]):
        x = input_tensor(seq)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x, labels=x, use_cache=False).loss
        (loss / len(data["calibration"])).backward()
        losses.append(float(loss))
        if (i + 1) % 16 == 0:
            print(
                "CALIBRATION",
                i + 1,
                float(loss),
                torch.cuda.max_memory_allocated() / 2**30,
                flush=True,
            )
    scores = []
    validations = []
    for i, l in enumerate(m.model.layers):
        mlp = l.mlp
        dg = graph(mlp, tp)
        group = dg.get_pruning_group(
            mlp.gate_proj,
            tp.prune_linear_out_channels,
            idxs=list(range(mlp.gate_proj.out_features)),
        )
        coupled = {
            dep.target.module
            for dep, idx in group
            if isinstance(dep.target.module, torch.nn.Linear)
        }
        assert coupled == {mlp.gate_proj, mlp.up_proj, mlp.down_proj}, [
            (type(dep.target.module), len(idx)) for dep, idx in group
        ]
        s = imp(group).detach().float()
        manual = (
            (mlp.gate_proj.weight * mlp.gate_proj.weight.grad).abs().sum(1)
            + (mlp.up_proj.weight * mlp.up_proj.weight.grad).abs().sum(1)
            + (mlp.down_proj.weight * mlp.down_proj.weight.grad).abs().sum(0)
        )
        assert torch.allclose(s, manual, rtol=1e-5, atol=1e-7)
        assert torch.isfinite(s).all() and s.max() > 0
        scores.append(s.cpu().numpy())
        validations.append(
            {
                "layer": i + 1,
                "coupled_linear_modules": 3,
                "manual_score_matches": True,
                "minimum": float(s.min()),
                "maximum": float(s.max()),
            }
        )
    np.save(target, np.stack(scores))
    dump(
        root / "results/taylor_validation.json",
        {
            "layers": validations,
            "calibration_mean_nll": float(np.mean(losses)),
            "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "estimator": "sum(abs(w * mean_calibration_gradient)) over all 3 coupled weight groups; not mean(abs(w*g_i))",
        },
    )
    print("SCORING_COMPLETE", flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()


def load(path):
    """Load a local checkpoint for inference."""
    m = (
        AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )
    m.config.use_cache = True
    m.generation_config.temperature = 1.0
    m.generation_config.top_p = 1.0
    return m


def prune_ffn(root, model_dir, ratio, *, tied):
    """Remove the selected channels and verify the reloaded model."""
    tag = "pruned_" + str(round(ratio * 100))
    dst = root / "models" / tag
    if (dst / "complete.json").exists():
        print("PRUNED_EXISTS", tag, flush=True)
        return
    tp, _ = pruner_imports()
    scores = np.load(root / "results/taylor_scores.npy")
    m = load(model_dir)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    dim = m.config.hidden_size
    assert (
        m.config.num_attention_heads,
        m.config.num_key_value_heads,
        dim,
        len(m.model.layers),
    ) == ((12, 2, 1536, 28) if tied else (24, 8, 3072, 28))
    if tied:
        assert m.model.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr()
    before = count(m)
    width = m.config.intermediate_size
    nremove = round(width * ratio)
    masks = []
    checks = []
    for i, l in enumerate(m.model.layers):
        mlp = l.mlp
        remove = np.argsort(scores[i], kind="stable")[:nremove].tolist()
        keep = sorted(set(range(width)) - set(remove))
        masks.append({"layer": i + 1, "remove": remove, "keep": keep})
        for p in mlp.parameters():
            p.requires_grad_(True)
        dg = graph(mlp, tp)
        group = dg.get_pruning_group(
            mlp.gate_proj, tp.prune_linear_out_channels, idxs=remove
        )
        assert dg.check_pruning_group(group)
        x = torch.randn(1, 3, m.config.hidden_size, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            a = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            a[:, :, remove] = 0
            expected = mlp.down_proj(a)
        group.prune()
        mlp.intermediate_size = width - nremove
        with torch.no_grad():
            actual = mlp(x)
        error = float((actual.float() - expected.float()).abs().max())
        scale = float(expected.float().abs().max())
        assert error <= 0.035 * max(scale, 1e-5), (i, error, scale)
        assert (
            mlp.gate_proj.weight.shape == (width - nremove, dim)
            and mlp.up_proj.weight.shape == (width - nremove, dim)
            and mlp.down_proj.weight.shape == (dim, width - nremove)
        )
        checks.append(
            {
                "layer": i + 1,
                "mask_vs_structural_max_abs": error,
                "reference_max_abs": scale,
            }
        )
    m.config.intermediate_size = width - nremove
    for p in m.parameters():
        p.requires_grad_(False)
    sample = input_tensor(
        AutoTokenizer.from_pretrained(model_dir).encode(
            "The capital of France is", add_special_tokens=False
        )
        if tied
        else [128000, 9906, 11, 1917]
    )
    with torch.inference_mode():
        ref = m(sample).logits.float().cpu()
    dst.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(dst, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(dst)
    after = count(m)
    pruning_seconds = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated() / 2**30
    del m
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = load(dst)
    assert not tied or (
        reloaded.model.embed_tokens.weight.data_ptr()
        == reloaded.lm_head.weight.data_ptr()
    )
    with torch.inference_mode():
        test = reloaded(sample).logits.float().cpu()
    reload_error = float((test - ref).abs().max())
    assert reload_error == 0, reload_error
    record = {
        "pruning_and_save_seconds": pruning_seconds,
        "peak_allocated_GiB": peak,
        "tied_embeddings_preserved": tied,
        "requested_ffn_ratio": ratio,
        "removed_channels_per_layer": nremove,
        "original_intermediate_size": width,
        "intermediate_size": width - nremove,
        "actual_ffn_ratio": nremove / width,
        "parameters_before": before,
        "parameters_after": after,
        "actual_total_parameter_reduction": 1 - after / before,
        "attention_heads": reloaded.config.num_attention_heads,
        "kv_heads": reloaded.config.num_key_value_heads,
        "residual_width": dim,
        "layers": 28,
        "reload_max_logit_difference": reload_error,
        "checks": checks,
        "pruner_commit": (ROOT / "results/llm_pruner_commit.txt").read_text().strip(),
    }
    dump(root / "results" / (tag + "_masks.json"), masks)
    dump(root / "results" / (tag + "_pruning.json"), record)
    dump(dst / "complete.json", record)
    print("PRUNING_COMPLETE", json.dumps(record), flush=True)
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()
