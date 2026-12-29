"""Summarize the W7900D real-hardware Chapter 8.1 replays from request ledgers.

Reads the chapter's frozen DAG inputs (inputs/{large,small}.json) and the two
hardware ledgers under results/, validates every row against the frozen trace,
and writes results/w7900d-replay-summary.json.
"""

from __future__ import annotations

import collections
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {
    "large": ("inputs/large.json", "results/w7900d-20261215-large.jsonl"),
    "small": ("inputs/small.json", "results/w7900d-20261223-small.jsonl"),
}
MODELS = {"32B": "qwen3.6-35b-a3b", "7B": "qwen3-8b"}


def summarize(trace_path: Path, ledger_path: Path) -> dict:
    plan = json.loads(trace_path.read_text())
    nodes = {n["node_id"]: n for n in plan["nodes"]}
    rows = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    by = {r["key"]: r for r in rows}
    assert len(rows) == len(by) == len(nodes), (len(rows), len(by), len(nodes))
    assert set(by) == set(nodes)

    for key, row in by.items():
        node = nodes[key]
        if (
            row["model"] != MODELS[node["model_id"]]
            or row["usage"]["prompt_tokens"] != node["input_tokens"]
            or row["usage"]["completion_tokens"] != node["output_tokens"]
            or row["finish"] != "length"
        ):
            raise ValueError(f"ledger mismatch: {key}")

    max_release_error = 0.0
    for key, row in by.items():
        node = nodes[key]
        deps = node.get("dependencies", [])
        if deps:
            expected = max(by[d]["end"] for d in deps) + node.get("gap_after_deps_ms", 0) / 1000
        else:
            expected = node.get("release_ms", 0) / 1000
        max_release_error = max(max_release_error, abs(row["release"] - expected))

    last = max(rows, key=lambda r: r["end"])
    chain = []
    cur = last
    while cur:
        chain.append(cur)
        deps = nodes[cur["key"]].get("dependencies", [])
        cur = max((by[d] for d in deps), key=lambda x: x["end"]) if deps else None

    chain_stats = {
        "nodes": len(chain),
        "last_node": last["key"],
        "models": dict(collections.Counter(n["model"] for n in chain)),
        "release_wait_s": 0.0,
        "after_release_s": 0.0,
        "client_inflight_wait_s": 0.0,
        "client_request_s": 0.0,
    }
    has_first_token = "first_token" in rows[0]
    if has_first_token:
        chain_stats["ttft_s"] = 0.0
        chain_stats["decode_s"] = 0.0
    for i, node in enumerate(chain):
        parent_end = chain[i + 1]["end"] if i + 1 < len(chain) else 0.0
        chain_stats["release_wait_s"] += node["release"] - parent_end
        chain_stats["after_release_s"] += node["end"] - node["release"]
        chain_stats["client_inflight_wait_s"] += node["begin"] - node["release"]
        chain_stats["client_request_s"] += node["end"] - node["begin"]
        if has_first_token:
            chain_stats["ttft_s"] += node["first_token"] - node["begin"]
            chain_stats["decode_s"] += node["end"] - node["first_token"]
    for key in list(chain_stats):
        if key.endswith("_s"):
            chain_stats[key] = round(chain_stats[key], 3)

    makespan = max(r["end"] for r in rows)
    prompt_tokens = sum(r["usage"]["prompt_tokens"] for r in rows)
    completion_tokens = sum(r["usage"]["completion_tokens"] for r in rows)
    out = {
        "input": str(trace_path.relative_to(ROOT)),
        "ledger": str(ledger_path.relative_to(ROOT)),
        "ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        "requests": len(rows),
        "completed": len(rows),
        "makespan_s": round(makespan, 3),
        "first_release_s": round(min(r["release"] for r in rows), 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "output_tokens_per_s": round(completion_tokens / makespan, 1),
        "input_tokens_per_s": round(prompt_tokens / makespan, 1),
        "completion_chain": chain_stats,
        "per_model": {},
        "validation": {
            "row_mismatches": 0,
            "max_release_error_s": round(max_release_error, 9),
        },
    }
    for model in ("qwen3-8b", "qwen3.6-35b-a3b"):
        sub = [r for r in rows if r["model"] == model]
        lat = sorted(r["end"] - r["begin"] for r in sub)
        aft = sorted(r["end"] - r["release"] for r in sub)
        stats = {
            "requests": len(sub),
            "client_latency_median_s": round(statistics.median(lat), 1),
            "client_latency_p90_s": round(lat[int(len(lat) * 0.9)], 1),
            "client_latency_max_s": round(lat[-1], 1),
            "after_release_median_s": round(statistics.median(aft), 1),
            "after_release_p90_s": round(aft[int(len(aft) * 0.9)], 1),
        }
        if has_first_token:
            ttft = sorted(r["first_token"] - r["begin"] for r in sub)
            dec = sorted(r["end"] - r["first_token"] for r in sub)
            stats.update(
                ttft_median_s=round(statistics.median(ttft), 2),
                ttft_p90_s=round(ttft[int(len(ttft) * 0.9)], 2),
                decode_median_s=round(statistics.median(dec), 1),
                decode_p90_s=round(dec[int(len(dec) * 0.9)], 1),
            )
        out["per_model"][model] = stats
    return out


def main() -> None:
    summary = {
        "schema_version": 1,
        "experiment_id": "ch93_w7900d_real_replay",
        "kind": "real_hardware_replay_summary",
        "environment": {
            "host": "wx-ms-w7900d-0049",
            "gpus": "8 x AMD Radeon PRO W7900D 48 GiB",
            "os": "Ubuntu 24.04.3 LTS, kernel 6.8.0-142-generic",
            "host_rocm": "7.2.4 (amdgpu 6.16.13, amd-smi 26.2.2)",
            "docker": "29.8.1",
            "server_image": "docker.m.daocloud.io/vllm/vllm-openai-rocm:v0.34.0",
            "server_args_common": "--max-num-batched-tokens 4096 --gpu-memory-utilization 0.92 --enforce-eager --language-model-only",
        },
        "deployment": {
            "32B_side": {
                "substitute_model": "Qwen3.6-35B-A3B BF16 (not the chapter's 32B dense teaching geometry)",
                "replicas": 2,
                "tensor_parallel_size": 2,
                "devices": [[0, 1], [2, 3]],
                "max_model_len": 54000,
                "max_num_seqs": {"large": [12, 8], "small": [12, 12]},
                "enable_prefix_caching": False,
                "client_inflight_limit": 12,
            },
            "7B_side": {
                "substitute_model": "Qwen3-8B BF16 (not the chapter's 7B teaching geometry)",
                "replicas": 4,
                "tensor_parallel_size": 1,
                "devices": [4, 5, 6, 7],
                "max_model_len": 32000,
                "max_num_seqs": 8,
                "client_inflight_limit": 24,
            },
            "workload": "frozen 9.3 DAG request lengths/dependencies/gaps/target routing; synthetic equal-length token IDs; temperature 0; ignore_eos; exact target completion length",
        },
        "results": {
            name: summarize(ROOT / trace, ROOT / ledger)
            for name, (trace, ledger) in RUNS.items()
        },
        "limitations": [
            "Replay uses substitute models (Qwen3.6-35B-A3B and Qwen3-8B, BF16) on 8 W7900D cards; the chapter's predictions use four 48 GiB teaching cards with declared 32B/7B dense geometry and INT4/FP8 quantization. Times are not directly comparable.",
            "The replay validates end-to-end replayability, completion and scale on real hardware; it is not a calibration of the teaching-card simulation.",
            "large (2026-12-15) and small (2026-12-23) used the same pool topology and client in-flight limits; large's second 35B replica had --max-num-seqs 8 (others 12), small used 12 on both. Prefix caching was enabled by default on 8B replicas (0.0% hit on random prompts).",
            "Outputs are fixed target lengths on synthetic prompts; answer quality is not evaluated.",
        ],
    }
    out = ROOT / "results/w7900d-replay-summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
