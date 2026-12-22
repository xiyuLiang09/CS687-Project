"""Equal-budget Wanda: dense, uniform A, protected-middle B, validation-selected C."""

import gc
import hashlib
import json
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.steering import run as b
from shared.paths import P as PROJECT
from shared.paths import dump, read, sha

OLD = b.OUT
OUT = PROJECT / "protect_wanda"
OUT.mkdir(parents=True, exist_ok=True)
for sub in ["data", "results", "masks", "teacher", "logs"]:
    (OUT / sub).mkdir(exist_ok=True)
b.OUT = OUT
START = time.time()
CURRENT = None


def status(phase, **kw):
    """Record progress for the current experiment."""
    value = {
        "phase": phase,
        "condition": CURRENT,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - START,
        **kw,
    }
    dump(OUT / "status.json", value)
    print(json.dumps(value), flush=True)


b.status = status


def specs(model):
    """Enumerate the linear weights eligible for pruning."""
    return [
        (i + 1, name, mod)
        for i, layer in enumerate(model.model.layers)
        for name, mod in layer.named_modules()
        if isinstance(mod, torch.nn.Linear)
    ]


def quota_plan(items, protected, budget):
    """Distribute the fixed pruning budget over unprotected weights."""
    eligible = [
        (layer, name, mod) for layer, name, mod in items if layer not in protected
    ]
    denominator = sum(mod.weight.numel() for _, _, mod in eligible)
    assert 0 <= budget <= denominator
    plan = {}
    remainders = []
    for layer, name, mod in eligible:
        count = mod.weight.numel()
        q, r = divmod(budget * count, denominator)
        plan[(layer, name)] = q
        remainders.append((r, layer, name))
    leftover = budget - sum(plan.values())
    for _, layer, name in sorted(remainders, key=lambda r: (-r[0], r[1], r[2]))[
        :leftover
    ]:
        plan[(layer, name)] += 1
    assert sum(plan.values()) == budget
    assert all(layer not in protected for layer, _ in plan)
    return plan, denominator


def tensor_hash(t):
    """Compute a checksum of the tensor bytes."""
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@torch.inference_mode()
def prune(model, data, name, protected, budget):
    """Apply Wanda scores under a fixed global weight budget."""
    directory = OUT / "masks" / name
    directory.mkdir(exist_ok=True)
    items = specs(model)
    total = sum(mod.weight.numel() for _, _, mod in items)
    plan, candidate = quota_plan(items, set(protected), budget)
    protected_before = {
        (l, n): tensor_hash(mod.weight) for l, n, mod in items if l in protected
    }
    x, kw = b.initial(model, data["prune"])
    records = []
    selected_total = 0
    actual_total = 0
    t0 = time.time()
    for i, layer in enumerate(model.model.layers):
        modules = {
            n: mod
            for n, mod in layer.named_modules()
            if isinstance(mod, torch.nn.Linear)
        }
        assert len(modules) == 7
        packed = {}
        if i + 1 not in protected:
            sums = {
                n: torch.zeros(mod.in_features, device="cuda")
                for n, mod in modules.items()
            }
            handles = []
            for n, mod in modules.items():

                def hook(mod, ins, out, n=n):
                    """Build a hook for one decoder block."""
                    sums[n].add_(
                        ins[0].float().reshape(-1, ins[0].shape[-1]).square().sum(0)
                    )

                handles.append(mod.register_forward_hook(hook))
            b.forward_block(layer, x, kw)
            for h in handles:
                h.remove()
        for n, mod in modules.items():
            mask = torch.zeros_like(mod.weight, dtype=torch.bool)
            module_budget = plan.get((i + 1, n), 0)
            q, remainder = divmod(module_budget, mod.out_features)
            row_counts = np.full(mod.out_features, q, dtype=np.int64)
            seed = b.SEED + int.from_bytes(
                hashlib.sha256(f"{i + 1}/{n}".encode()).digest()[:4], "little"
            )
            row_counts[
                np.random.default_rng(seed).permutation(mod.out_features)[:remainder]
            ] += 1
            if module_budget:
                norm = (sums[n] / len(x)).sqrt()
                for start in range(0, mod.out_features, 256):
                    weight = mod.weight[start : start + 256]
                    original = weight.clone()
                    counts = torch.tensor(
                        row_counts[start : start + len(weight)], device="cuda"
                    )
                    top = int(counts.max())
                    order = torch.argsort(
                        weight.float().abs() * norm, dim=1, stable=True
                    )[:, :top]
                    take = torch.arange(top, device="cuda")[None, :] < counts[:, None]
                    part = torch.zeros_like(weight, dtype=torch.bool)
                    part.scatter_(1, order, take)
                    assert torch.equal(part.sum(1), counts)
                    weight[part] = 0
                    assert torch.equal(weight[~part], original[~part])
                    mask[start : start + len(weight)] = part
            selected = int(mask.sum())
            actual = int((mod.weight == 0).sum())
            assert selected == module_budget and actual == selected, (
                name,
                i + 1,
                n,
                selected,
                module_budget,
                actual,
            )
            packed[n] = np.packbits(mask.cpu().numpy().reshape(-1))
            row = {
                "layer": i + 1,
                "name": n,
                "n": mod.weight.numel(),
                "selected": selected,
                "actual_zero": actual,
                "sparsity": actual / mod.weight.numel(),
                "row_count_min": int(row_counts.min()),
                "row_count_max": int(row_counts.max()),
                "protected": i + 1 in protected,
                "mask_sha256": hashlib.sha256(packed[n].tobytes()).hexdigest(),
            }
            if i + 1 in protected:
                row["weight_hash_before"] = protected_before[(i + 1, n)]
                row["weight_hash_after"] = tensor_hash(mod.weight)
                assert row["weight_hash_before"] == row["weight_hash_after"]
            records.append(row)
            selected_total += selected
            actual_total += actual
        np.savez_compressed(directory / f"{i}.npz", **packed)
        x = b.forward_block(layer, x, kw)
        if (i + 1) % 4 == 0:
            status("pruning", layer=i + 1, layers=28, seconds=time.time() - t0)
    assert selected_total == actual_total == budget
    result = {
        "name": name,
        "protected_layers_1based": protected,
        "budget": budget,
        "candidate_weights": candidate,
        "all_prunable_weights": total,
        "actual_global_prunable_sparsity": actual_total / total,
        "candidate_sparsity": actual_total / candidate,
        "all_model_parameters": sum(p.numel() for p in model.parameters()),
        "zeros_over_all_model_parameters": actual_total
        / sum(p.numel() for p in model.parameters()),
        "nonpruned_weights_unchanged": True,
        "protected_weights_bitwise_equal": True,
        "layers": records,
        "seconds": time.time() - t0,
    }
    dump(directory / "complete.json", result)
    return result


@torch.inference_mode()
def capture_wiki(model, seqs, positions):
    """Collect WikiText hidden states at fixed positions."""
    hidden = np.empty((len(seqs) * len(positions), 28, 3072), dtype=np.float32)
    for start in range(0, len(seqs), b.BATCH):
        ids = torch.tensor(seqs[start : start + b.BATCH], device="cuda")
        handles = []
        for i, layer in enumerate(model.model.layers):

            def capture(mod, ins, out, i=i):
                """Save the requested activation for later comparison."""
                hidden[
                    start * len(positions) : (start + len(ids)) * len(positions), i
                ] = out[0][:, positions].reshape(-1, 3072).float().cpu().numpy()

            handles.append(layer.register_forward_hook(capture))
        try:
            model.model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    assert np.isfinite(hidden).all()
    return hidden


def select_control():
    """Select a comparison band using validation measurements."""
    validation = read(OUT / "results/A/validation_shift.json")
    windows = []
    for start in range(1, 24):
        layers = list(range(start, start + 6))
        if set(layers) & set(range(7, 13)):
            continue
        windows.append(
            {
                "layers": layers,
                "validation_mean_mmd2_v": float(
                    np.mean([validation[i - 1]["mmd2_v"] for i in layers])
                ),
            }
        )
    windows.sort(key=lambda v: (v["validation_mean_mmd2_v"], v["layers"][0]))
    record = {
        "rule": "Lowest mean MMD2-v contiguous six-layer window outside 7-12, using only A MMLU validation; tie -> earliest start.",
        "selected_layers": windows[0]["layers"],
        "ranked_candidates": windows,
        "selection_uses_test": False,
    }
    dump(OUT / "C_selection.json", record)
    return record["selected_layers"]


def main():
    """Compare uniform and protected Wanda masks at equal sparsity."""
    global CURRENT
    source = read(OLD / "protocol.json")
    assert sha(Path(b.__file__)) == source["script_sha256"]
    assert sha(OLD / "data/prepared.json") == source["data_sha256"]
    assert shutil.disk_usage(OUT).free > 5 * 2**30
    data = read(OLD / "data/prepared.json")
    full = [i for i, v in enumerate(data["ppl"]) if len(v["input_ids"]) == 512]
    indices = np.linspace(0, len(full) - 1, 64, dtype=int)
    indices = [full[int(i)] for i in indices]
    positions = np.linspace(31, 495, 16, dtype=int).tolist()
    wiki_sequences = [data["ppl"][i]["input_ids"] for i in indices]
    wiki_calibration = data["repair"][:32]
    cal_positions = [31, 185, 340, 495]
    protocol = {
        "model": source["model"],
        "model_source": source["model_source"],
        "official_HF_hash_comparison": source["official_HF_hash_comparison"],
        "seed": b.SEED,
        "budget_definition": "Exactly round(0.20 * all 28 blocks linear weights), same integer zero count for A/B/C. Embedding, head and norms excluded.",
        "conditions": {
            "dense": [],
            "A": [],
            "B": list(range(7, 13)),
            "C": "six contiguous layers selected only on A validation MMD2-v, disjoint from B",
        },
        "method": "Wanda scores; sequential blocks, simultaneous modules within block; no fine-tuning, no activation steering",
        "integer_allocation": "Module quotas proportional to eligible weight counts using largest remainders. Within each module, row counts differ by at most one; seeded fixed row ordering assigns remainder. Rank weights by Wanda score within each output row.",
        "pruning_calibration": source["pruning"]["calibration"],
        "precision": "BF16 model, FP32 scores and captured activations; TF32 disabled",
        "batch_size": b.BATCH,
        "mmlu": source["mmlu"],
        "ppl": source["ppl"],
        "shift": source["shift"],
        "wiki_shift": {
            "test_block_indices": indices,
            "test_block_starts": [data["ppl"][i]["start"] for i in indices],
            "positions_0based": positions,
            "n_test_tokens": 1024,
            "bandwidth_calibration": "first 32 disjoint repair-calibration train blocks, 4 positions each",
            "calibration_positions_0based": cal_positions,
            "n_bandwidth_tokens": 128,
            "sampling_unit": "paired identical token positions within identical fixed 512-token contexts; post-block outputs",
            "bandwidth": "per-layer dense train-calibration median squared distance; frozen across all conditions",
        },
        "metrics": [
            "mmd2_v",
            "mmd2_paired_u",
            "normalized_mse",
            "linear_cka",
            "mean_component",
            "scale_component",
            "decorrelation_component",
        ],
        "source_script_sha256": sha(Path(b.__file__)),
        "runner_sha256": sha(__file__),
        "data_sha256": source["data_sha256"],
        "limitations": [
            "One calibration/pruning seed.",
            "MMLU test was inspected in previous experiments; this is exploratory follow-up.",
            "C uses validation, never test, for selection; its validation numbers are selected estimates.",
            "Unstructured masks preserve tensor sizes and do not imply hardware speedup.",
            "New exact budgets differ slightly from previous row-floor 19.989% baseline; A is freshly pruned and evaluated.",
        ],
    }
    dump(OUT / "protocol.json", protocol)
    reference = None
    wiki_teacher = None
    wiki_bands = None
    budget = None
    c_layers = None
    for name in ["dense", "A", "B", "C"]:
        CURRENT = name
        status("loading")
        model = b.load()
        if budget is None:
            total = sum(mod.weight.numel() for _, _, mod in specs(model))
            budget = (total + 2) // 5
            assert total == 2818572288 and len(specs(model)) == 196
            protocol.update(
                all_prunable_weights=total,
                integer_zero_budget=budget,
                all_model_parameters=sum(p.numel() for p in model.parameters()),
            )
            for protected in [[], list(range(7, 13)), list(range(16, 22))]:
                plan, count = quota_plan(specs(model), set(protected), budget)
                assert sum(plan.values()) == budget
            dump(
                OUT / "quota_checks.json",
                {"budget": budget, "all_three_candidate_set_sizes_passed": True},
            )
            dump(OUT / "protocol.json", protocol)
        protected = (
            []
            if name in ["dense", "A"]
            else list(range(7, 13))
            if name == "B"
            else c_layers
        )
        if name != "dense":
            prune(model, data, name, protected, budget)
        result = b.evaluate(model, data, name, reference)
        if name == "dense":
            q = read(OUT / "results/dense/test_questions.json")
            oldq = read(OLD / "results/dense/test_questions.json")
            assert all(
                a[k] == z[k]
                for a, z in zip(q, oldq)
                for k in ["id", "pred", "correct", "choice_logits", "answer_nll"]
            )
            assert result["ppl"] == read(OLD / "results/dense/summary.json")["ppl"]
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
            status("wiki_bandwidth_calibration")
            cal = capture_wiki(model, wiki_calibration, cal_positions)
            wiki_bands = b.bandwidth(cal)
            del cal
            dump(OUT / "teacher/wiki_bandwidths.json", wiki_bands)
        if name == "A":
            c_layers = select_control()
            protocol["conditions"]["C"] = c_layers
            dump(OUT / "protocol.json", protocol)
        status("wiki_shift_evaluation")
        hidden = capture_wiki(model, wiki_sequences, positions)
        if name == "dense":
            wiki_teacher = hidden
            np.save(OUT / "teacher/wiki_hidden.npy", wiki_teacher)
        metrics = b.shift_metrics(hidden, wiki_teacher, wiki_bands, [], [])
        dump(OUT / "results" / name / "wiki_test_shift.json", metrics)
        if name != "dense":
            del hidden
        dump(
            OUT / "results" / name / "condition_complete.json",
            {
                "protected_layers_1based": protected,
                "all_mmlu_and_wikitext_metrics_complete": True,
            },
        )
        del model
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
