"""Llama structural FFN masks, CE-LoRA, and cached distribution regularization."""

import gc
import json
import math
import os
import pathlib
import random
import sys
import time

from shared.paths import (
    BASE,
    ROOT,
    P,
    dump,
    read,
)

ROOT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(P / "shift"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["NLTK_DATA"] = str(P / "shift" / "nltk_data")
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM

LAYERS = [6, 13, 20, 26]
KEEP = 6554
SEED = 42
for d in ["artifacts", "results", "checkpoints", "logs", "audit", "data"]:
    (ROOT / d).mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
START = time.time()


def seed():
    """Reset Python, NumPy and Torch random states."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def save(p, x):
    """Store a tensor checkpoint using an atomic rename."""
    p = pathlib.Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(x, tmp)
    tmp.replace(p)


def load(p):
    """Load a tensor artifact on the CPU."""
    return torch.load(p, map_location="cpu", weights_only=False)


def status(phase, done=0, total=0, **kw):
    """Record progress for the current experiment."""
    r = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "unix_time": time.time(),
        "pid": os.getpid(),
        "phase": phase,
        "done": done,
        "total": total,
        **kw,
    }
    dump(ROOT / "status.json", r)
    with open(ROOT / "events.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)


def cleanup(m=None):
    """Collect unused objects and release cached CUDA allocations."""
    if m is not None:
        del m
    gc.collect()
    torch.cuda.empty_cache()


def model(mask=None, adapter=None):
    """Load Dense, then apply the requested channel mask and LoRA adapter."""
    seed()
    m = AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    m.config.use_cache = False
    for p in m.parameters():
        p.requires_grad_(False)
    if mask is not None:
        structural(m, mask)
    if adapter is not None:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, str(adapter), is_trainable=False)
    return m.eval()


def base(m):
    """Unwrap a PEFT model to access its decoder and output head."""
    return m.get_base_model() if hasattr(m, "get_base_model") else m


def structural(m, mask):
    """Slice the gate, up and down projections using identical channel indices."""
    for i, l in enumerate(base(m).model.layers):
        idx = mask[i].to(l.mlp.gate_proj.weight.device)
        assert idx.numel() == KEEP and idx.unique().numel() == KEEP
        for name, dim in [("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)]:
            old = getattr(l.mlp, name)
            w = old.weight.detach().index_select(dim, idx).clone()
            new = nn.Linear(
                w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype
            )
            new.weight = nn.Parameter(w, requires_grad=False)
            setattr(l.mlp, name, new)
        l.mlp.intermediate_size = KEEP
    base(m).config.intermediate_size = KEEP


class Hooks:
    def close(self):
        """Remove the hooks before reusing the model."""
        for h in self.handles:
            h.remove()


class Capture(Hooks):
    def __init__(self, m, layers=None):
        """Register per-block hooks on the frozen backbone."""
        if layers is None:
            layers = LAYERS
        self.values = {}
        self.pos = None
        self.handles = []
        for i in layers:
            self.handles.append(
                base(m).model.layers[i].register_forward_hook(self.hook(i))
            )

    def hook(self, i):
        """Build a hook for one decoder block."""

        def f(mod, args, out):
            """Capture the block output for the current input."""
            x = out[0] if isinstance(out, tuple) else out
            self.values[i] = x[:, self.pos, :]

        return f

    def tensor(self, layers=None):
        """Stack the captured states in the requested layer order."""
        return torch.stack(
            [self.values[i] for i in (LAYERS if layers is None else layers)], dim=1
        )


def positions(n, k=32):
    """Choose evenly spaced token indices, including both endpoints."""
    return torch.linspace(0, n - 1, k, device="cuda").long()


def hidden(m, ids, mask=None):
    """Return the final normalized decoder output without computing logits."""
    return (
        base(m)
        .model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
        .last_hidden_state
    )


def ce(m, ids, start=1):
    """Average next-token negative log likelihood over the scored positions."""
    h = hidden(m, ids)
    loss = torch.zeros((), device=ids.device, dtype=torch.float32)
    count = 0
    for j in range(max(0, start - 1), ids.shape[1] - 1, 128):
        e = min(j + 128, ids.shape[1] - 1)
        logits = base(m).lm_head(h[:, j:e]).float()
        target = ids[:, j + 1 : e + 1]
        loss = loss + F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="sum"
        )
        count += target.numel()
    return loss / count, count


class Gates(Hooks):
    def __init__(self, m, scores):
        """Initialize the straight-through channel gates from Taylor ranks."""
        self.params = nn.ParameterList()
        self.handles = []
        for i, l in enumerate(base(m).model.layers):
            # Rank initialization preserves Taylor ordering without scale-dependent saturation.
            s = scores[i].float()
            rank = s.argsort().argsort().float()
            p = nn.Parameter(
                (2 * rank / (len(s) - 1) - 1).to(l.mlp.down_proj.weight.device)
            )
            self.params.append(p)
            self.handles.append(l.mlp.down_proj.register_forward_pre_hook(self.hook(p)))

    def hard(self, p):
        """Construct a binary mask with exactly the prescribed channel count."""
        h = torch.zeros_like(p)
        h.scatter_(0, p.topk(KEEP).indices, 1)
        return h

    def hook(self, p):
        """Build a hook for one decoder block."""

        def f(mod, args):
            """Apply hard gates with a straight-through sigmoid gradient."""
            h = self.hard(p)
            s = torch.sigmoid(p / 0.5)
            g = h + (s - s.detach())
            return (args[0] * g.to(args[0].dtype),)

        return f

    def mask(self):
        """Return sorted surviving channel indices for every block."""
        return [p.detach().topk(KEEP).indices.sort().values.cpu() for p in self.params]


def squared(x, y):
    """Compute pairwise squared distances per hidden dimension."""
    return ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T).clamp_min(
        0
    ) / x.shape[1]


def mmd(x, y, band):
    """Estimate biased squared MMD with an RBF kernel."""
    return (
        torch.exp(-squared(x, x) / (2 * band)).mean()
        + torch.exp(-squared(y, y) / (2 * band)).mean()
        - 2 * torch.exp(-squared(x, y) / (2 * band)).mean()
    ).clamp_min(0)


def kl(x, y):
    """Compute diagonal Gaussian KL from the current states to Dense."""
    mx = x.mean(0)
    my = y.mean(0)
    vx = x.var(0, unbiased=False) + 1e-4
    vy = y.var(0, unbiased=False) + 1e-4
    return (
        (0.5 * (torch.log(vy / vx) + (vx + (mx - my).square()) / vy - 1))
        .mean()
        .clamp_min(0)
    )


FISHER_LAYERS = {
    "Ftask": [6, 13, 20, 26],
    "Flm": [6, 13, 20, 26],
    "Fshallow": [0, 2, 4, 6],
    "Fdeep": [21, 23, 25, 27],
}
EXTRA_LAYERS = [0, 2, 4, 21, 23, 25, 27]
DEFAULT_LAYERS = [6, 13, 20, 26]


def configure(kind):
    """Select the decoder blocks used by this penalty."""
    global LAYERS
    LAYERS = FISHER_LAYERS.get(kind, DEFAULT_LAYERS)


def training_refs(split, kind):
    """Gather the requested Dense blocks in the same order as student activations."""
    old = load(ROOT / f"artifacts/ref_{split}.pt")
    if kind not in ["Fshallow", "Fdeep"]:
        return old
    extra = load(ROOT / f"artifacts/ref_extra_{split}.pt")
    combined = {i: old[:, k] for k, i in enumerate(DEFAULT_LAYERS)}
    combined.update({i: extra[:, k] for k, i in enumerate(EXTRA_LAYERS)})
    return torch.stack([combined[i] for i in FISHER_LAYERS[kind]], dim=1)


def penalty(cur, ref, kind, stats):
    """Measure hidden-state discrepancy at the selected blocks."""
    if kind in FISHER_LAYERS:
        w = stats["fisher"][None, :, None, :]
        x = cur.float()
        y = ref.detach().float()
        return (
            (w * (x - y).square()).mean(dim=(0, 2, 3))
            / (w * y.square()).mean(dim=(0, 2, 3)).clamp_min(1e-8)
        ).mean()
    vals = []
    for k, i in enumerate(LAYERS):
        mu = stats["mean"][i].cuda()
        sd = stats["std"][i].cuda()
        x = (cur[:, k].reshape(-1, 3072).float() - mu) / sd
        y = (ref[:, k].reshape(-1, 3072).float() - mu) / sd
        vals.append(kl(x, y) if kind == "KL" else mmd(x, y, stats["band"][i].cuda()))
    return torch.stack(vals).mean()


def reference(data):
    """Cache Dense activations, normalization statistics and kernel bandwidths."""
    if (ROOT / "artifacts/reference.done").exists():
        return
    m = model()
    c = Capture(m, list(range(28)))
    stats_path = ROOT / "artifacts/stats.pt"
    if not stats_path.exists():
        values = []
        for j, row in enumerate(data["validation"]):
            c.pos = positions(512)
            ids = torch.tensor([row], device="cuda")
            with torch.inference_mode():
                hidden(m, ids)
                values.append(c.tensor(list(range(28))).cpu())
            if j % 8 == 0:
                status("dense_reference_stats", j + 1, 64)
        h = torch.cat(values).transpose(0, 1).flatten(1, 2).float()
        mu = h.mean(1)
        var = h.var(1, unbiased=False)
        sd = (var + 1e-4 * var.mean(1, keepdim=True).clamp_min(1e-6)).sqrt()
        bands = []
        for i in range(28):
            z = (h[i, ::4] - mu[i]) / sd[i]
            dist = squared(z, z)
            bands.append(
                dist[torch.triu(torch.ones_like(dist, dtype=torch.bool), diagonal=1)]
                .median()
                .clamp_min(1e-3)
            )
        save(stats_path, {"mean": mu, "std": sd, "band": torch.stack(bands)})
        del values, h
    c.close()
    c = Capture(m)
    for split in ["prune", "recovery", "validation"]:
        f = ROOT / f"artifacts/ref_{split}.pt"
        if f.exists():
            continue
        values = []
        t = time.time()
        for j, row in enumerate(data[split]):
            c.pos = positions(512)
            with torch.inference_mode():
                hidden(m, torch.tensor([row], device="cuda"))
                values.append(c.tensor().cpu())
            if (j + 1) % 16 == 0:
                status(
                    "dense_reference_" + split,
                    j + 1,
                    len(data[split]),
                    seconds_per_item=(time.time() - t) / (j + 1),
                )
        save(f, torch.cat(values))
        del values
    c.close()
    del m
    cleanup()
    (ROOT / "artifacts/reference.done").touch()


def taylor(data):
    """Compute first-order FFN channel scores for mask initialization."""
    f = ROOT / "artifacts/taylor.pt"
    if f.exists():
        return load(f)
    from shared.taylor import pruner_imports

    tp, TaylorImportance = pruner_imports()

    m = model().train()
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for l in m.model.layers:
        l.mlp.float()
        for p in l.mlp.parameters():
            p.requires_grad_(True)
    t = time.time()
    for j, row in enumerate(data["prune"]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = ce(m, torch.tensor([row], device="cuda"))
        (loss / len(data["prune"])).backward()
        if (j + 1) % 4 == 0:
            status(
                "taylor_calibration",
                j + 1,
                128,
                loss=float(loss),
                seconds_per_item=(time.time() - t) / (j + 1),
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            )
    imp = TaylorImportance(group_reduction="sum", normalizer=None, taylor="param_first")
    scores = []
    for l in m.model.layers:
        mlp = l.mlp
        dg = tp.DependencyGraph().build_dependency(
            mlp, example_inputs=torch.randn(1, 2, 3072, device="cuda")
        )
        group = dg.get_pruning_group(
            mlp.gate_proj, tp.prune_linear_out_channels, idxs=list(range(8192))
        )
        s = imp(group).detach()
        manual = sum(
            [
                (getattr(mlp, n).weight * getattr(mlp, n).weight.grad).abs().sum(dim)
                for n, dim in [("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)]
            ]
        )
        assert torch.isfinite(s).all() and torch.allclose(
            s, manual, rtol=1e-4, atol=1e-6
        )
        scores.append(s.cpu())
    save(f, scores)
    del m
    cleanup()
    return scores


@torch.no_grad()
def validation(m, data, capture, kind, stats, refs, n=16):
    """Average held-out CE and representation drift over WikiText blocks."""
    m.eval()
    ls = []
    rs = []
    for j, row in enumerate(data["validation"][:n]):
        capture.pos = positions(512)
        a, _ = ce(m, torch.tensor([row], device="cuda"))
        ls.append(float(a))
        if kind != "0":
            rs.append(
                float(penalty(capture.tensor(), refs[j : j + 1].cuda(), kind, stats))
            )
    return {"ce": float(np.mean(ls)), "shift": float(np.mean(rs)) if rs else 0.0}


def train(
    data,
    stage,
    kind,
    lam,
    steps,
    name,
    mask=None,
    score=None,
    pilot=False,
    reference_loader=training_refs,
):
    """Optimize channel gates or LoRA weights under the fixed update budget."""
    final = ROOT / "artifacts" / name
    done = final.with_suffix(".done.json")
    if done.exists():
        return read(done)
    configure(kind)
    seed()
    m = model(mask=mask)
    g = None
    if stage == "P":
        g = Gates(m, score)
        params = list(g.params)
        lr = 0.01
        split = "prune"
    else:
        from peft import (
            get_peft_model_state_dict,
            set_peft_model_state_dict,
        )

        m = attach_lora(m)
        params = [p for p in m.parameters() if p.requires_grad]
        lr = 2e-4
        split = "recovery"
    c = Capture(m)
    stats = load(ROOT / "artifacts/stats.pt")
    refs = reference_loader(split, kind)
    vrefs = reference_loader("validation", kind)
    if kind in FISHER_LAYERS:
        stats["fisher"] = load(ROOT / f"artifacts/fisher_{kind}.pt")[
            "normalized"
        ].cuda()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ck = ROOT / "checkpoints" / f"{name}.pt"
    start = 0
    scale = None
    if ck.exists():
        state = load(ck)
        if stage == "P":
            for p, v in zip(params, state["parameters"]):
                p.data.copy_(v.to(p.device))
        else:
            set_peft_model_state_dict(m, state["parameters"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        scale = state["scale"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if scale is None:
        c.pos = positions(512)
        with torch.no_grad():
            l, _ = ce(m, torch.tensor([data[split][0]], device="cuda"))
            r = (
                penalty(c.tensor(), refs[:1].cuda(), kind, stats)
                if kind != "0"
                else l * 0
            )
            scale = float(l / max(float(r), 1e-6)) if kind != "0" else 1.0
        # A common scale for each stage/method is reused across masks and lambda candidates.
        sf = ROOT / f"artifacts/scale_{stage}_{kind}.json"
        if sf.exists():
            scale = read(sf)["scale"]
        else:
            dump(
                sf,
                {
                    "scale": scale,
                    "ce": float(l),
                    "raw_shift": float(r),
                    "anchor": "first calibration training example only",
                },
            )
    order = np.random.default_rng(SEED).permutation(len(data[split]))
    t = time.time()
    last = {}
    m.eval()
    for step in range(start, steps):
        opt.zero_grad(set_to_none=True)
        ces = []
        regs = []
        rate = (
            lr
            * min(1.0, (step + 1) / 20)
            * (0.5 + 0.5 * math.cos(math.pi * max(0, step - 20) / max(1, steps - 20)))
        )
        for pg in opt.param_groups:
            pg["lr"] = rate
        for micro in range(2):
            idx = int(order[(step * 2 + micro) % len(order)])
            c.pos = positions(512)
            l, _ = ce(m, torch.tensor([data[split][idx]], device="cuda"))
            r = (
                penalty(c.tensor(), refs[idx : idx + 1].cuda(), kind, stats)
                if kind != "0"
                else l * 0
            )
            loss = (l + lam * scale * r) / 2
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss {name} {step}")
            loss.backward()
            ces.append(float(l.detach()))
            regs.append(float(r.detach()))
            c.values.clear()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradient")
        opt.step()
        last = {
            "ce": float(np.mean(ces)),
            "raw_shift": float(np.mean(regs)),
            "scaled_shift": float(np.mean(regs)) * scale,
            "gradient_norm": float(norm),
        }
        last.update(
            lr=rate,
            weighted=lam * last["scaled_shift"],
            total_loss=last["ce"] + lam * last["scaled_shift"],
            scale=scale,
            lam=lam,
        )
        with open(ROOT / "logs" / f"{name}_train.jsonl", "a") as f:
            print(json.dumps({"step": step + 1, **last}, allow_nan=False), file=f)
        if (step + 1) % 5 == 0 or step == start:
            status(
                name,
                step + 1,
                steps,
                **last,
                seconds_per_step=(time.time() - t) / (step + 1 - start),
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                pilot=pilot,
            )
        if (step + 1) % 50 == 0 or step + 1 == steps:
            state = {
                "parameters": [p.detach().cpu() for p in params]
                if stage == "P"
                else {k: v.cpu() for k, v in get_peft_model_state_dict(m).items()},
                "optimizer": opt.state_dict(),
                "step": step + 1,
                "scale": scale,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            }
            save(ck, state)
            del state
            if not pilot:
                v = validation(m, data, c, kind, stats, vrefs)
                with open(ROOT / "logs" / f"{name}_validation.jsonl", "a") as f:
                    f.write(json.dumps({"step": step + 1, **v}) + "\n")
    v = validation(m, data, c, kind, stats, vrefs, n=16 if pilot else 64)
    result = {
        "name": name,
        "stage": stage,
        "kind": kind,
        "lambda": lam,
        "steps": steps,
        "scale": scale,
        "validation": v,
        "last_train": last,
        "seconds_this_invocation": time.time() - t,
    }
    if stage == "P":
        indices = g.mask()
        save(final.with_suffix(".pt"), indices)
        initial = [s.topk(KEEP).indices for s in score]
        result["mask_changed_channels"] = sum(
            KEEP - len(set(a.tolist()) & set(b.tolist()))
            for a, b in zip(initial, indices)
        )
        assert all(len(a) == KEEP for a in indices)
        if result["mask_changed_channels"] == 0:
            raise RuntimeError("Mask optimization did not change any channel")
        g.close()
    else:
        m.save_pretrained(str(final), safe_serialization=True)
    c.close()
    dump(done, result)
    del m, params, opt, refs, vrefs
    cleanup()
    return result


def attach_lora(m):
    """Attach the same rank-16 adapters to all decoder blocks."""
    from peft import LoraConfig, get_peft_model

    return get_peft_model(
        m,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )


def lora_model(mask, s):
    """Initialize a fresh pruned student with zero-output adapters."""
    if s != SEED:
        raise ValueError("The published recovery protocol uses seed 42.")
    seed()
    return attach_lora(model(mask=mask)).eval()


def stats_for(kind):
    """Load normalization statistics and the optional frozen LM Fisher weights."""
    stats = load(ROOT / "artifacts/stats.pt")
    if kind == "Flm":
        stats["fisher"] = load(ROOT / "artifacts/fisher_Flm.pt")["normalized"].cuda()
    return stats


DOMAINS = ["wiki", "qa", "summary", "instruction"]


@torch.no_grad()
def validate_balanced(m, data, c, kind, stats, refs):
    """Evaluate CE on 32 held-out blocks per domain."""
    losses = []
    regs = []
    for j, row in enumerate(data["validation"]):
        c.pos = positions(512)
        loss, _ = ce(m, torch.tensor([row], device="cuda"))
        losses.append(float(loss))
        if kind != "0":
            regs.append(float(penalty(c.tensor(), refs[j : j + 1].cuda(), kind, stats)))
        c.values.clear()
    result = {
        "ce": float(np.mean(losses)),
        "per_domain_ce": {
            d: float(np.mean(losses[k * 32 : (k + 1) * 32]))
            for k, d in enumerate(DOMAINS)
        },
        "raw_shift": float(np.mean(regs)) if regs else None,
        "n": 128,
    }
    assert all(math.isfinite(v) for v in losses)
    return result


def pilot(data, stage, kind, scores, mask=None):
    """Select the penalty weight by short-run validation CE."""
    candidates = []
    for lam in [0.01, 0.1, 1.0]:
        tag = f"pilot_{stage}{kind}_{str(lam).replace('.', 'p')}"
        candidates.append(
            train(data, stage, kind, lam, 20, tag, mask=mask, score=scores, pilot=True)
        )
    best = min(candidates, key=lambda r: (r["validation"]["ce"], r["lambda"]))
    return {
        "lambda": best["lambda"],
        "selection": "lowest held-out validation CE after 20 steps; ties prefer smaller lambda",
        "candidates": candidates,
    }


class FullCapture(Hooks):
    def __init__(self, m, layers):
        """Register per-block hooks on the frozen backbone."""
        self.values = {}
        self.handles = []
        for i in layers:

            def hook(module, args, out, i=i):
                """Build a hook for one decoder block."""
                self.values[i] = out[0] if isinstance(out, tuple) else out

            self.handles.append(base(m).model.layers[i].register_forward_hook(hook))
