import math
import time
import traceback

import torch

from shared.core import (
    Gates,
    attach_lora,
    ce,
    cleanup,
    hidden,
    kl,
    mmd,
    model,
    reference,
    seed,
    status,
    structural,
    taylor,
)
from shared.paths import BASE, ROOT, dump, read


def smoke(data):
    """Verify numerical consistency before launching the full experiment."""
    if (ROOT / "smoke.json").exists():
        return
    status("llama_smoke_test")
    seed()
    m = model()
    assert len(m.model.layers) == 28 and m.config.hidden_size == 3072
    ids = torch.tensor([data["validation"][0]], device="cuda")
    t = time.time()
    with torch.inference_mode():
        logits = m(ids, use_cache=False, num_logits_to_keep=1).logits
        assert torch.isfinite(logits).all()
        m.generate(
            ids[:, :128],
            max_new_tokens=64,
            min_new_tokens=64,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=128001,
            use_cache=True,
        )
    torch.cuda.synchronize()
    gen_seconds = time.time() - t
    x = torch.randn(64, 64, device="cuda", requires_grad=True)
    y = x.detach().clone()
    assert (
        float(kl(x, y)) < 1e-6
        and float(mmd(x, y, torch.tensor(2.0, device="cuda"))) < 1e-6
    )
    z = kl(x + 1, y) + mmd(x + 1, y, torch.tensor(2.0, device="cuda"))
    z.backward()
    assert float(z) > 0 and x.grad.norm() > 0
    # Fixed channel masks and sliced FFN must implement the same computation.
    testscore = [torch.arange(8192).float() for _ in range(28)]
    g = Gates(m, testscore)
    with torch.no_grad():
        a = hidden(m, ids[:, :64]).float()
    masks = g.mask()
    g.close()
    structural(m, masks)
    with torch.no_grad():
        b = hidden(m, ids[:, :64]).float()
    err = float((a - b).norm() / a.norm())
    assert err < 0.03, err

    seed()
    m = attach_lora(m)
    with torch.no_grad():
        bb = hidden(m, ids[:, :64]).float()
    assert torch.equal(b, bb), "Zero-initialized LoRA changed outputs"
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
    times = []
    for j in range(3):
        t = time.time()
        opt.zero_grad()
        for _ in range(2):
            l, _ = ce(m, ids)
            (l / 2).backward()
        grad = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in m.parameters() if p.requires_grad], 1.0
            )
        )
        assert grad > 0 and math.isfinite(grad)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    report = {
        "model": str(BASE),
        "generation_64_tokens_seconds": gen_seconds,
        "lora_effective_batch2_step_seconds": times,
        "structural_hidden_relative_error": err,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "final_smoke_ce": float(l),
        "trainable_parameters": sum(
            p.numel() for p in m.parameters() if p.requires_grad
        ),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
    }
    dump(ROOT / "smoke.json", report)
    status("smoke_passed", **report)
    del m, opt
    cleanup()


if __name__ == "__main__":
    try:
        data = read(ROOT / "prepared.json")
        smoke(data)
        reference(data)
        taylor(data)
        status("stage1_complete")
        (ROOT / "stage1.done").touch()
    except BaseException as e:
        status("failed", error=repr(e), traceback=traceback.format_exc())
        raise
