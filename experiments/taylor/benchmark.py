import gc
import json
import time

import numpy as np
import torch

from shared.paths import BASE, dump
from shared.paths import P as ROOT
from shared.taylor import input_tensor, load, setup

setup()

R = ROOT / "results"
data = json.loads((ROOT / "data/prepared.json").read_text())
records = []
for tag in ["dense", "pruned_10", "pruned_20"]:
    m = load(BASE if tag == "dense" else ROOT / "models" / tag)
    x = input_tensor(data["ppl"][0])
    mask = torch.ones_like(x)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(5):
            m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -1])
        times = []
        for ids in data["ppl"]:
            z = input_tensor(ids)
            torch.cuda.synchronize()
            start = time.perf_counter()
            m.lm_head(m.model(z, use_cache=False).last_hidden_state[:, -1])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        # Fixed-length generation to avoid content-dependent stopping time.
        m.generate(
            x,
            attention_mask=mask,
            do_sample=False,
            min_new_tokens=64,
            max_new_tokens=64,
            pad_token_id=(
                m.config.eos_token_id[0]
                if isinstance(m.config.eos_token_id, list)
                else m.config.eos_token_id
            ),
        )
        gen = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            m.generate(
                x,
                attention_mask=mask,
                do_sample=False,
                min_new_tokens=64,
                max_new_tokens=64,
                pad_token_id=(
                    m.config.eos_token_id[0]
                    if isinstance(m.config.eos_token_id, list)
                    else m.config.eos_token_id
                ),
            )
            torch.cuda.synchronize()
            gen.append(time.perf_counter() - start)
    record = {
        "model": tag,
        "batch_size": 1,
        "prompt_tokens": 256,
        "prefill_samples": 32,
        "prefill_wall_median_seconds": float(np.median(times)),
        "prefill_tokens_per_second": float(256 / np.median(times)),
        "generation_new_tokens": 64,
        "generation_repeats": 5,
        "generation_wall_median_seconds": float(np.median(gen)),
        "generation_tokens_per_second_including_prefill": float(64 / np.median(gen)),
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "method": "no representation hooks; last-token LM head for prefill; fixed 64-token greedy generation including prefill; single-device wall timing after warmup",
    }
    records.append(record)
    summary = json.loads((R / tag / "summary.json").read_text())
    summary["instrumented_prefill_median_seconds"] = summary.pop(
        "prefill_median_seconds", summary.get("instrumented_prefill_median_seconds")
    )
    summary["clean_cost"] = record
    dump(R / tag / "summary.json", summary)
    print("COST", record, flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()
dump(R / "inference_cost.json", records)
