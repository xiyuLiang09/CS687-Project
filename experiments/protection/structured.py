"""Fixed-protection, parameter-budget matched LLM-Pruner experiment.
Official dependency graph/pruning operators; param_first FFN estimator;
GQA importance aggregated over the actual contiguous dependency indices.
"""

import gc
import json
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.protection import wanda as w
from shared.paths import P as PROJECT
from shared.paths import dump, read, sha

b = w.b
PREVIOUS = w.OUT
OUT = PROJECT / "protect_structured"
OUT.mkdir(parents=True, exist_ok=True)
for sub in ["results", "masks", "teacher", "logs", "scores"]:
    (OUT / sub).mkdir(exist_ok=True)
w.OUT = b.OUT = OUT
sys.path.insert(0, str(PROJECT / "vendor/LLM-Pruner"))
import LLMPruner.torch_pruning as tp
from LLMPruner.pruner.hf_llama_pruner import TaylorImportance
from transformers.models.llama.modeling_llama import LlamaAttention

START = time.time()
CURRENT = None
TOTAL = 2818572288
HEAD_COST = 3145728
FFN_COST = 9216
N_HEADS = 45
N_FFN = 45807
BUDGET = N_HEADS * HEAD_COST + N_FFN * FFN_COST
CONDITIONS = {"dense": [], "A": [], "B": list(range(7, 13)), "C": list(range(16, 22))}


def status(phase, **kw):
    """Record progress for the current experiment."""
    v = {
        "phase": phase,
        "condition": CURRENT,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - START,
        **kw,
    }
    dump(OUT / "status.json", v)
    print(json.dumps(v), flush=True)


b.status = status


def graph(module, attention=False):
    """Trace the coupled linear projections for structural pruning."""
    module.requires_grad_(True)
    p = next(module.parameters())
    x = torch.zeros(1, 4, 3072, device=p.device, dtype=p.dtype, requires_grad=True)
    with torch.enable_grad():
        if not attention:
            return tp.DependencyGraph().build_dependency(module, example_inputs=x)
        old = module.forward
        try:
            module.forward = types.MethodType(LlamaAttention.forward, module)
            return tp.DependencyGraph().build_dependency(
                module,
                example_inputs={
                    "hidden_states": x,
                    "position_ids": torch.arange(4, device=p.device)[None],
                },
                output_transform=lambda out: out[0],
            )
        finally:
            module.forward = old


def check_attention_group(a, g, heads):
    """Check that the dependency graph respects grouped-query head boundaries."""
    heads = sorted(heads)
    kv = [i for h in heads for i in range(128 * h, 128 * (h + 1))]
    q = [i for h in heads for i in range(384 * h, 384 * (h + 1))]
    expected = {
        a.k_proj: (tp.prune_linear_out_channels, kv),
        a.v_proj: (tp.prune_linear_out_channels, kv),
        a.q_proj: (tp.prune_linear_out_channels, q),
        a.o_proj: (tp.prune_linear_in_channels, q),
    }
    actual = {
        dep.target.module: (dep.handler, sorted(idx))
        for dep, idx in g
        if isinstance(dep.target.module, torch.nn.Linear)
    }
    assert actual == expected, [
        (type(m).__name__, len(v[1])) for m, v in actual.items()
    ]


def score(data):
    """Compute coupled attention-head and FFN Taylor scores."""
    target = OUT / "scores/scores.npz"
    if target.exists():
        result = dict(np.load(target))
        assert (OUT / "scores/calibration.json").exists()
        assert result["ffn"].shape == (28, 8192) and result["heads"].shape == (28, 8)
        assert all(np.isfinite(v).all() and (v >= 0).all() for v in result.values())
        return result
    global CURRENT
    CURRENT = "Taylor calibration"
    status("loading_calibration")
    m = b.load()
    acc = {}
    hooks = []
    # Master weights and accumulated gradients are FP32. Autocast preserves BF16
    # model execution; post-accumulation hooks offload gradients to host memory.
    for i, l in enumerate(m.model.layers):
        for name, mod in l.named_modules():
            if isinstance(mod, torch.nn.Linear):
                mod.float()
                mod.weight.requires_grad_(True)
                key = f"{i}.{name}"
                acc[key] = torch.zeros_like(mod.weight, device="cpu")

                def collect(p, key=key):
                    """Accumulate a parameter gradient for first-order scoring."""
                    acc[key].add_(p.grad.detach().cpu())
                    p.grad = None

                hooks.append(mod.weight.register_post_accumulate_grad_hook(collect))
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    m.train()
    assert m.config.attention_dropout == 0
    losses = []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for i, seq in enumerate(data["prune"]):
        ids = torch.tensor([seq], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss = m(ids, labels=ids, use_cache=False).loss
        (loss / len(data["prune"])).backward()
        losses.append(float(loss.detach()))
        del loss, ids
        if i == 0 or (i + 1) % 8 == 0:
            status(
                "calibration",
                done=i + 1,
                total=len(data["prune"]),
                seconds=time.time() - t0,
                estimated_remaining_seconds=(time.time() - t0)
                / (i + 1)
                * (len(data["prune"]) - i - 1),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
    for h in hooks:
        h.remove()
    m.gradient_checkpointing_disable()
    m.eval()
    m.cpu()
    torch.cuda.empty_cache()
    imp = TaylorImportance(group_reduction="sum", normalizer=None, taylor="param_first")
    ffn = []
    heads = []
    checks = []
    for i, l in enumerate(m.model.layers):
        for name, mod in l.named_modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.grad = acc.pop(f"{i}.{name}")
        mlp = l.mlp
        dg = graph(mlp)
        group = dg.get_pruning_group(
            mlp.gate_proj, tp.prune_linear_out_channels, list(range(8192))
        )
        coupled = {
            dep.target.module
            for dep, idx in group
            if isinstance(dep.target.module, torch.nn.Linear)
        }
        assert coupled == {mlp.gate_proj, mlp.up_proj, mlp.down_proj}
        s = imp(group).detach()
        manual = (
            (mlp.gate_proj.weight * mlp.gate_proj.weight.grad).abs().sum(1)
            + (mlp.up_proj.weight * mlp.up_proj.weight.grad).abs().sum(1)
            + (mlp.down_proj.weight * mlp.down_proj.weight.grad).abs().sum(0)
        )
        assert torch.allclose(s, manual, rtol=1e-5, atol=1e-7)
        ffn.append(s.numpy())
        del dg, group, manual
        a = l.self_attn
        dg = graph(a, True)
        sal = {}
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            p = getattr(a, n).weight
            sal[n] = (p * p.grad).abs().sum(0 if n == "o_proj" else 1).detach()
        hs = (
            sal["q_proj"].reshape(8, 384).sum(1)
            + sal["o_proj"].reshape(8, 384).sum(1)
            + sal["k_proj"].reshape(8, 128).sum(1)
            + sal["v_proj"].reshape(8, 128).sum(1)
        )
        for h in range(8):
            group = dg.get_pruning_group(
                a.k_proj,
                tp.prune_linear_out_channels,
                list(range(128 * h, 128 * (h + 1))),
            )
            check_attention_group(a, group, [h])
        assert (
            torch.isfinite(s).all()
            and torch.isfinite(hs).all()
            and s.min() >= 0
            and hs.min() > 0
        )
        heads.append(hs.numpy())
        checks.append(
            {
                "layer": i + 1,
                "ffn_official_estimator_verified": True,
                "all_8_GQA_dependency_groups_verified": True,
            }
        )
        for p in l.parameters():
            p.grad = None
        del dg, group, s, hs, sal
    assert not acc
    result = {"ffn": np.stack(ffn), "heads": np.stack(heads)}
    np.savez(target, **result)
    dump(
        OUT / "scores/calibration.json",
        {
            "loss_mean": float(np.mean(losses)),
            "losses": losses,
            "seconds": time.time() - t0,
            "checks": checks,
            "estimator": "sum |weight * mean-calibration-gradient| over each structurally coupled group; GQA channels use actual contiguous indices",
            "precision": "FP32 master linear weights/gradients and CPU FP32 accumulation; BF16 autocast forward/backward; no optimizer steps",
            "examples": 128,
            "context": 512,
            "checkpointing": True,
        },
    )
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return result


def allocation(eligible, total):
    """Split an integer budget across eligible layers with a seeded tie break."""
    q, r = divmod(total, len(eligible))
    order = np.random.default_rng(b.SEED).permutation(eligible).tolist()
    return {i: q + (i in order[:r]) for i in eligible}


def prune(m, name, scores):
    """Apply head and channel quotas to the unprotected blocks."""
    protected = CONDITIONS[name]
    eligible = [i for i in range(1, 29) if i not in protected]
    hquota = allocation(eligible, N_HEADS)
    fquota = allocation(eligible, N_FFN)
    before = sum(p.numel() for p in m.parameters())
    records = []
    audit = []
    actual = 0
    protected_hash = {
        n: w.tensor_hash(p)
        for n, p in m.named_parameters()
        if not any(n.startswith(f"model.layers.{i - 1}.") for i in eligible)
    }
    for i, l in enumerate(m.model.layers):
        n = i + 1
        shapes = {
            k: list(mod.weight.shape)
            for k, mod in l.named_modules()
            if isinstance(mod, torch.nn.Linear)
        }
        if n in protected:
            for key, shape in shapes.items():
                audit.append(
                    {
                        "layer": n,
                        "name": key,
                        "before_shape": shape,
                        "after_shape": shape,
                        "removed": 0,
                        "protected": True,
                    }
                )
            continue
        fidx = np.argsort(scores["ffn"][i], kind="stable")[: fquota[n]].tolist()
        hidx = np.argsort(scores["heads"][i], kind="stable")[: hquota[n]].tolist()
        expected_hash = {}
        for key, mod in l.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            ids = (
                fidx
                if key.startswith("mlp.")
                else [
                    k
                    for h in hidx
                    for k in range(
                        (
                            384
                            if key in ["self_attn.q_proj", "self_attn.o_proj"]
                            else 128
                        )
                        * h,
                        (
                            384
                            if key in ["self_attn.q_proj", "self_attn.o_proj"]
                            else 128
                        )
                        * (h + 1),
                    )
                ]
            )
            axis = 1 if key in ["mlp.down_proj", "self_attn.o_proj"] else 0
            keep = sorted(set(range(mod.weight.shape[axis])) - set(ids))
            cpu = mod.weight.detach().cpu()
            expected_hash[key] = w.tensor_hash(
                cpu.index_select(axis, torch.tensor(keep))
            )
            del cpu
        mlp = l.mlp
        dg = graph(mlp)
        group = dg.get_pruning_group(mlp.gate_proj, tp.prune_linear_out_channels, fidx)
        assert dg.check_pruning_group(group)
        group.prune()
        mlp.intermediate_size = mlp.gate_proj.out_features
        del dg, group
        a = l.self_attn
        dg = graph(a, True)
        group = dg.get_pruning_group(
            a.k_proj,
            tp.prune_linear_out_channels,
            [k for h in hidx for k in range(128 * h, 128 * (h + 1))],
        )
        check_attention_group(a, group, hidx)
        assert dg.check_pruning_group(group)
        group.prune()
        a.num_heads = a.q_proj.out_features // 128
        a.num_key_value_heads = a.k_proj.out_features // 128
        a.num_key_value_groups = a.num_heads // a.num_key_value_heads
        a.hidden_size = a.q_proj.out_features
        assert a.num_key_value_groups == 3 and a.num_heads == 3 * a.num_key_value_heads
        del dg, group
        count = 0
        for key, mod in l.named_modules():
            if isinstance(mod, torch.nn.Linear):
                removed = int(np.prod(shapes[key])) - mod.weight.numel()
                count += removed
                after_hash = w.tensor_hash(mod.weight)
                assert after_hash == expected_hash[key]
                audit.append(
                    {
                        "layer": n,
                        "name": key,
                        "before_shape": shapes[key],
                        "after_shape": list(mod.weight.shape),
                        "removed": removed,
                        "protected": False,
                        "retained_weights_bitwise_equal": True,
                        "weight_sha256": after_hash,
                    }
                )
        assert count == len(fidx) * FFN_COST + len(hidx) * HEAD_COST
        actual += count
        records.append(
            {
                "layer": n,
                "ffn_removed_indices": fidx,
                "kv_group_removed_indices": hidx,
                "q_heads_per_kv": 3,
                "remaining_ffn_width": mlp.intermediate_size,
                "remaining_query_heads": a.num_heads,
                "remaining_kv_heads": a.num_key_value_heads,
                "removed_parameters": count,
            }
        )
        l.requires_grad_(False)
    after = sum(p.numel() for p in m.parameters())
    assert actual == before - after == BUDGET
    for n, p in m.named_parameters():
        if n in protected_hash:
            assert protected_hash[n] == w.tensor_hash(p), n
    assert len(m.model.layers) == 28 and m.config.hidden_size == 3072
    m.requires_grad_(False)
    m.eval()
    dump(
        OUT / "masks" / name / "complete.json",
        {
            "name": name,
            "protected_layers_1based": protected,
            "all_prunable_weights": TOTAL,
            "budget": BUDGET,
            "actual_global_prunable_sparsity": BUDGET / TOTAL,
            "candidate_weights": len(eligible) * 100663296,
            "candidate_sparsity": BUDGET / (len(eligible) * 100663296),
            "parameters_before": before,
            "parameters_after": after,
            "all_model_parameter_reduction": BUDGET / before,
            "protected_and_non_linear_weights_bitwise_equal": True,
            "head_groups_removed": N_HEADS,
            "ffn_channels_removed": N_FFN,
            "layers": audit,
            "structures": records,
        },
    )
    status("pruning_complete", removed=actual, parameters_after=after)


def main():
    """Compare protected and uniform structured pruning at equal cost."""
    global CURRENT
    source = read(PREVIOUS / "protocol.json")
    data = read(PROJECT / "steering/data/prepared.json")
    assert sha(PROJECT / "steering/data/prepared.json") == source["data_sha256"]
    assert sha(Path(b.__file__)) == source["source_script_sha256"]
    commit = subprocess.check_output(
        ["git", "-C", str(PROJECT / "vendor/LLM-Pruner"), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    assert commit == "128a07d977f9b205d60ab14cfbc6a78f8a8e39d2"
    assert not subprocess.check_output(
        ["git", "-C", str(PROJECT / "vendor/LLM-Pruner"), "status", "--porcelain"],
        text=True,
    ).strip()
    protocol = {
        k: source[k]
        for k in [
            "model",
            "model_source",
            "official_HF_hash_comparison",
            "seed",
            "mmlu",
            "ppl",
            "shift",
            "wiki_shift",
            "metrics",
            "data_sha256",
            "source_script_sha256",
        ]
    }
    protocol.update(
        conditions=CONDITIONS,
        method="LLM-Pruner block-wise width pruning: FFN channels + GQA head groups, Taylor param_first, group_reduction=sum, one pruning step; no LoRA, no steering",
        official_commit=commit,
        runner_sha256=sha(__file__),
        pruning_calibration="Same 128 WikiText train blocks, 512 tokens",
        precision="BF16 inference, FP32 shift; FP32 master linear weights and accumulated Taylor gradients with BF16 autocast",
        batch_size=b.BATCH,
        budget_definition="20% of all Transformer linear weights. Preserve attention/FFN removal mix across A/B/C: nearest 45/224 GQA groups; fill remaining budget with nearest 45807/229376 FFN channels.",
        all_prunable_weights=TOTAL,
        requested_removed_parameters=round(0.2 * TOTAL),
        actual_removed_parameters=BUDGET,
        actual_global_ratio=BUDGET / TOTAL,
        allocation="Within each type, equal eligible-layer quotas with seeded largest-remainder allocation. Stable ranking by Taylor score within each layer; no global score ranking across layers.",
        adaptations=[
            "Official DependencyGraph and Group.prune are reused without modifying vendor source.",
            "GQA importance sums true contiguous Q/K/V/O dependency indices; legacy TaylorImportance dimension-folding is not used for unequal Q/KV widths.",
            "Per-type integer quotas enforce equal removed parameter counts and equal attention/FFN totals across conditions.",
            "Per-layer attention metadata updated after physical pruning.",
        ],
        limitations=[
            "One calibration/pruning seed.",
            "Previously inspected test reused: exploratory follow-up.",
            "B and C fixed from Wanda experiment; C is not reselected as low-shift under LLM-Pruner.",
            "No recovery fine-tuning; results do not describe post-LoRA LLM-Pruner.",
            "Integer head groups require small unequal per-layer ratios.",
            "Budget differs from Wanda by 614 parameters (<0.000022 percentage points).",
        ],
    )
    dump(OUT / "protocol.json", protocol)

    scores = score(data)
    reference = None
    wiki_teacher = None
    wiki_bands = None
    indices = source["wiki_shift"]["test_block_indices"]
    positions = source["wiki_shift"]["positions_0based"]
    seqs = [data["ppl"][i]["input_ids"] for i in indices]
    for name in ["dense", "A", "B", "C"]:
        CURRENT = name
        status("loading")
        m = b.load()
        if name != "dense":
            prune(m, name, scores)
        result = b.evaluate(m, data, name, reference)
        if name == "dense":
            q = read(OUT / "results/dense/test_questions.json")
            oldq = read(PREVIOUS / "results/dense/test_questions.json")
            assert all(
                a[k] == z[k]
                for a, z in zip(q, oldq)
                for k in ["id", "pred", "correct", "choice_logits", "answer_nll"]
            )
            assert result["ppl"] == read(PREVIOUS / "results/dense/summary.json")["ppl"]
            dump(
                OUT / "dense_reproduction_check.json",
                {"all_1446_questions_exact": True, "full_ppl_exact": True},
            )
            reference = {
                "bands": read(OUT / "teacher/bandwidths.json"),
                "validation": np.load(OUT / "teacher/validation_hidden.npy"),
                "test": np.load(OUT / "teacher/test_hidden.npy"),
                "vr": read(OUT / "results/dense/validation_questions.json"),
                "tr": q,
            }
            cal = w.capture_wiki(
                m,
                data["repair"][:32],
                source["wiki_shift"]["calibration_positions_0based"],
            )
            wiki_bands = b.bandwidth(cal)
            del cal
            dump(OUT / "teacher/wiki_bandwidths.json", wiki_bands)
            assert wiki_bands == read(PREVIOUS / "teacher/wiki_bandwidths.json")
        status("wiki_shift_evaluation")
        hidden = w.capture_wiki(m, seqs, positions)
        if name == "dense":
            wiki_teacher = hidden
            np.save(OUT / "teacher/wiki_hidden.npy", wiki_teacher)
        dump(
            OUT / "results" / name / "wiki_test_shift.json",
            b.shift_metrics(hidden, wiki_teacher, wiki_bands, [], []),
        )
        if name != "dense":
            del hidden
        dump(
            OUT / "results" / name / "condition_complete.json",
            {
                "protected_layers_1based": CONDITIONS[name],
                "all_mmlu_and_wikitext_metrics_complete": True,
            },
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()
        status("condition_complete")
    (OUT / "RAW_COMPLETE.txt").write_text(datetime.now(timezone.utc).isoformat())
    status("complete", seconds=time.time() - START)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=repr(exc), traceback=traceback.format_exc())
        raise
