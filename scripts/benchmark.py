#!/usr/bin/env python3
"""
Reproducible benchmark suite for Strata-NemoChonk-EXL3-V100.
Measures:
  1. Solo (B=1) decode throughput across diverse prompts (coding, technical, reasoning, prose)
  2. Long-context fresh prefill scaling (2K / 8K / 16K / 32K) + needle recall verification
  3. 4-way concurrent SSE continuous batching (aggregate & per-stream tok/s + TTFT)
  4. Multi-turn SSD prefix checkpoint reload speedup (after overwriting all 4 VRAM slots)
"""

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.request


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_chat(base_url, messages, max_tokens=160, temperature=0.0, timeout=600, reasoning_effort=None):
    payload = {
        "model": "nemochonk",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    text_parts = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if "usage" in ev and ev["usage"]:
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    text_parts.append(c)
    total_s = time.perf_counter() - t0
    gen_s = max(total_s - (ttft or 0.0), 1e-6)
    out_text = "".join(text_parts)
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft if ttft is not None else total_s,
        "total_s": total_s,
        "decode_s": gen_s,
        "decode_tps": (comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / max(total_s, 1e-6),
        "e2e_tps": comp_toks / max(total_s, 1e-6),
        "text": out_text,
    }


def make_filler_doc(target_tokens, nonce, needle_code):
    # Diverse technical paragraphs (~110 tokens per paragraph) so suffix lookup / compression stay realistic
    vocab_blocks = [
        "Volta SM_70 Tensor Cores execute 4x4x4 FP16 matrix multiply-accumulate operations across warp groups, "
        "delivering high throughput when shared-memory bank conflicts are avoided and tiles stay aligned to 128-byte cache lines.",
        "Mixture-of-Experts routing activates 10 routed experts plus shared dense layers per token across 36 sparse blocks, "
        "making VRAM residency and host DDR4 memory channel interleaving the primary determinants of decode latency.",
        "Paged key-value memory divides attention history into fixed 256-token blocks mapped through per-slot page tables, "
        "allowing four concurrent generation streams to share a single bounded GPU memory pool without fragmentation.",
        "Adaptive hot-set exchange reserves one spare slot in GPU memory and one spare slot in page-locked host RAM per MoE layer, "
        "enabling zero-duplication background swapping whenever token traffic shifts toward a different domain.",
        "Multi-token prediction attaches a lightweight speculative head that proposes up to three candidate tokens per step, "
        "while cost-aware depth gating tracks realized tokens per second against cold-expert CPU verification overhead.",
        "Sequential solid-state prefix checkpointing streams compact 4-bit key-value blocks and 8-bit indexer keys through a "
        "small pinned staging buffer, eliminating prompt re-computation across multi-turn sessions without extra system RAM.",
    ]
    lines = [f"[BENCH-NONCE-{nonce}] Technical system log excerpt follows.\n"]
    # Roughly ~28-32 tokens per sentence above -> ~4 lines per ~120 tokens
    n_paras = max(4, int(target_tokens / 34))
    needle_pos = n_paras // 2
    for i in range(n_paras):
        if i == needle_pos:
            lines.append(
                f"Section {i:04d} (CRITICAL RECORD): The verified diagnostic authorization code for cluster node {nonce} is {needle_code}. Retain this exact six-digit number.\n"
            )
        else:
            b = vocab_blocks[(i + nonce) % len(vocab_blocks)]
            lines.append(f"Section {i:04d} (run={nonce}, seq={i*17+3}): {b}\n")
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    ap.add_argument("--skip-long", action="store_true", help="Skip 16K/32K prefill tests")
    ap.add_argument("--out-json", default="", help="Optional JSON output path")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    nonce_base = int(time.time()) % 100000

    status0 = http_json(f"{base}/v1/status")
    print("=== SERVER STATUS ===")
    print(json.dumps(status0, indent=2))
    results = {"status_before": status0, "solo_decode": [], "prefill": [], "batch4": {}, "ssd_multiturn": {}}

    # 1. Solo Decode Benchmarks (B=1, 4 diverse prompts, 200 tokens each)
    print("\n=== 1. SOLO DECODE (B=1, max_tokens=200, temperature=0) ===")
    solo_prompts = [
        ("Coding (C++ lock-free ring buffer)",
         "Write a clean, well-commented C++20 single-producer single-consumer lock-free ring buffer class with power-of-two capacity, cache-line padding, and acquire/release atomics."),
        ("Coding (Python async scheduler)",
         "Implement a compact Python asyncio task scheduler with priority queues, per-key rate limiting, exponential backoff retries, and graceful cancellation."),
        ("Technical (GPU Tensor Cores)",
         "Explain in clear technical detail how NVIDIA Volta sm_70 FP16 Tensor Core WMMA tiles, shared-memory padding, and warp-level reductions work together in a GEMM kernel."),
        ("Reasoning & Prose (Systems design)",
         "Compare NUMA-interleaved host memory arenas against local-node allocation for large sparse Mixture-of-Experts CPU offload on multi-die AMD Threadripper CPUs."),
    ]
    for idx, (label, prompt) in enumerate(solo_prompts):
        nonce = nonce_base + idx + 1
        r = stream_chat(
            base,
            [{"role": "user", "content": f"[run-{nonce}] {prompt}"}],
            max_tokens=200,
            temperature=0.0,
        )
        print(f"  {label:38s} | pp={r['prompt_tokens']:4d} | tg={r['completion_tokens']:3d} | "
              f"TTFT={r['ttft_s']:.2f}s | decode={r['decode_tps']:5.2f} tok/s | e2e={r['e2e_tps']:5.2f} tok/s")
        results["solo_decode"].append({
            "label": label,
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "ttft_s": round(r["ttft_s"], 3),
            "total_s": round(r["total_s"], 3),
            "decode_tps": round(r["decode_tps"], 2),
            "e2e_tps": round(r["e2e_tps"], 2),
        })

    avg_decode = sum(x["decode_tps"] for x in results["solo_decode"]) / len(results["solo_decode"])
    print(f"  --> Solo B=1 average decode: {avg_decode:.2f} tok/s")

    # 2. Multi-turn SSD Prefix Checkpoint Setup (Turn 1: ~6K fresh prompt, reasoning_effort="none" for exact Turn 2 match)
    print("\n=== 2. SSD MULTI-TURN TURN 1 (Cold ~6K prompt) ===")
    mt_nonce = nonce_base + 501
    mt_needle = "739412"
    mt_doc = make_filler_doc(3600, mt_nonce, mt_needle)
    mt_msg1 = [
        {"role": "user", "content": mt_doc + "\nQuestion 1: Reply with ONLY the exact six-digit diagnostic authorization code from the text above."}
    ]
    r_mt1 = stream_chat(base, mt_msg1, max_tokens=24, temperature=0.0, reasoning_effort="none")
    mt1_ok = mt_needle in r_mt1["text"]
    mt1_pp_tps = r_mt1["prompt_tokens"] / max(r_mt1["ttft_s"], 1e-6)
    print(f"  Turn 1 (cold) | pp={r_mt1['prompt_tokens']:5d} | TTFT={r_mt1['ttft_s']:.2f}s "
          f"(~{mt1_pp_tps:.1f} tok/s) | total={r_mt1['total_s']:.2f}s | needle_ok={mt1_ok} | ans={r_mt1['text'].strip()!r}")

    # 3. True 4-Way Concurrent Continuous Batching (also overwrites all 4 VRAM slots!)
    print("\n=== 3. 4-WAY CONCURRENT CONTINUOUS BATCHING (B=4 simultaneous SSE, max_tokens=128) ===")
    b4_prompts = [
        ("Slot A (C++ SIMD)", f"[b4-{nonce_base}-1] Write a concise C++ AVX2 function to compute a horizontal dot product of two float arrays with tail handling."),
        ("Slot B (Python LRU)", f"[b4-{nonce_base}-2] Write a thread-safe Python LRU cache using OrderedDict with TTL expiration and hit/miss counters."),
        ("Slot C (Math proof)", f"[b4-{nonce_base}-3] Give a concise proof of the AM-GM inequality for n positive real numbers using Cauchy's forward-backward induction."),
        ("Slot D (JSON schema)", f"[b4-{nonce_base}-4] Output a compact JSON configuration example for a multi-GPU inference server with health checks and rate limits."),
    ]
    peak_active = {"v": 0}
    stop_poll = {"flag": False}

    def poll_status():
        while not stop_poll["flag"]:
            try:
                st = http_json(f"{base}/v1/status", timeout=5)
                peak_active["v"] = max(peak_active["v"], st.get("active_slots", 0))
            except Exception:
                pass
            time.sleep(0.35)

    t_b4_0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        poller = ex.submit(poll_status)
        futs = [
            ex.submit(stream_chat, base, [{"role": "user", "content": p}], 128, 0.0)
            for _, p in b4_prompts
        ]
        b4_res = [f.result() for f in futs]
        stop_poll["flag"] = True
        poller.result()
    b4_wall = time.perf_counter() - t_b4_0
    b4_tot_toks = sum(x["completion_tokens"] for x in b4_res)
    b4_agg_tps = b4_tot_toks / max(b4_wall, 1e-6)
    for (lbl, _), x in zip(b4_prompts, b4_res):
        print(f"  {lbl:22s} | tg={x['completion_tokens']:3d} | TTFT={x['ttft_s']:.2f}s | "
              f"decode={x['decode_tps']:5.2f} tok/s | wall={x['total_s']:.2f}s")
    print(f"  --> 4-Way Aggregate: {b4_tot_toks} tok in {b4_wall:.2f}s = {b4_agg_tps:.2f} tok/s "
          f"(peak active_slots={peak_active['v']}/4)")
    results["batch4"] = {
        "wall_s": round(b4_wall, 2),
        "total_tokens": b4_tot_toks,
        "aggregate_tps": round(b4_agg_tps, 2),
        "peak_active_slots": peak_active["v"],
        "streams": [
            {
                "label": lbl,
                "completion_tokens": x["completion_tokens"],
                "ttft_s": round(x["ttft_s"], 2),
                "decode_tps": round(x["decode_tps"], 2),
                "wall_s": round(x["total_s"], 2),
            }
            for (lbl, _), x in zip(b4_prompts, b4_res)
        ],
    }

    # 4. Multi-turn SSD Prefix Checkpoint Reuse (Turn 2 after all 4 VRAM slots were overwritten!)
    print("\n=== 4. SSD MULTI-TURN TURN 2 (Warm SSD Prefix Hit after 4-way VRAM eviction) ===")
    mt_msg2 = mt_msg1 + [
        {"role": "assistant", "content": r_mt1["text"].strip()},
        {"role": "user", "content": "Question 2: Repeat that six-digit code and briefly state what the document said about Volta Tensor Cores."},
    ]
    r_mt2 = stream_chat(base, mt_msg2, max_tokens=64, temperature=0.0, reasoning_effort="none")
    mt2_ok = mt_needle in r_mt2["text"]
    speedup = r_mt1["ttft_s"] / max(r_mt2["ttft_s"], 1e-6)
    print(f"  Turn 2 (SSD hit) | pp={r_mt2['prompt_tokens']:5d} | TTFT={r_mt2['ttft_s']:.2f}s "
          f"({speedup:.1f}x faster TTFT) | decode={r_mt2['decode_tps']:.2f} tok/s | needle_ok={mt2_ok}")
    results["ssd_multiturn"] = {
        "turn1_prompt_tokens": r_mt1["prompt_tokens"],
        "turn1_ttft_s": round(r_mt1["ttft_s"], 2),
        "turn1_pp_tps": round(mt1_pp_tps, 1),
        "turn1_needle_ok": mt1_ok,
        "turn2_prompt_tokens": r_mt2["prompt_tokens"],
        "turn2_ttft_s": round(r_mt2["ttft_s"], 2),
        "turn2_decode_tps": round(r_mt2["decode_tps"], 2),
        "ttft_speedup_x": round(speedup, 1),
        "turn2_needle_ok": mt2_ok,
    }

    # 5. Long-Context Fresh Prefill Scaling (2K / 8K / 16K / 32K)
    print("\n=== 5. LONG-CONTEXT FRESH PREFILL SCALING + NEEDLE RECALL ===")
    targets = [2048, 8192] if args.skip_long else [2048, 8192, 16384, 32768]
    for idx, tgt in enumerate(targets):
        nonce = nonce_base + 800 + idx
        needle = f"{410000 + idx * 13579:06d}"
        doc = make_filler_doc(tgt, nonce, needle)
        r = stream_chat(
            base,
            [{"role": "user", "content": doc + "\nReply with ONLY the exact six-digit diagnostic authorization code from the text above."}],
            max_tokens=20,
            temperature=0.0,
            timeout=900,
        )
        ok = needle in r["text"]
        pp_tps = r["prompt_tokens"] / max(r["ttft_s"], 1e-6)
        print(f"  Target ~{tgt:5d} | actual pp={r['prompt_tokens']:5d} | TTFT={r['ttft_s']:6.2f}s | "
              f"prefill={pp_tps:6.1f} tok/s | needle_ok={ok} | ans={r['text'].strip()!r}")
        results["prefill"].append({
            "target_tokens": tgt,
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": round(r["ttft_s"], 2),
            "prefill_tps": round(pp_tps, 1),
            "needle_ok": ok,
        })

    status1 = http_json(f"{base}/v1/status")
    results["status_after"] = status1
    print("\n=== SERVER STATUS AFTER BENCHMARK ===")
    print(json.dumps(status1, indent=2))

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
