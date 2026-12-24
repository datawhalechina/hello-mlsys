"""Chapter 9.2 real-hardware replay of the frozen 12-request mixed burst.

Sends the fixed workload open-loop to an already-running vLLM OpenAI server,
using deterministic synthetic token ids of the frozen input lengths and forced
output lengths. Records TTFT/TPOT/E2E and SLA/goodput under the chapter rules.

  python3 hw_replay.py --tag 9070xt --base-url http://127.0.0.1:18003 --out results/hw_9070xt.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WORKLOAD = Path("/mnt/luyuzhou/hello-mlsys/hello-mlsys-agent/packages/lab/tasks/9.2-sla/workloads/mixed_burst.requests.jsonl")
SLO_TTFT_MS = 2000.0


def percentile(values, p):
    data = sorted(float(v) for v in values if v is not None and math.isfinite(v))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return data[lo]
    return data[lo] * (hi - pos) + data[hi] * (pos - lo)


def replay_one(r: dict, base_url: str, model: str, t0: float, barrier: threading.Barrier) -> dict:
    arrival_s = r["arrival_ms"] / 1000.0
    target = t0 + arrival_s
    while time.perf_counter() < target:
        time.sleep(0.0005)
    prompt = random.Random(r["request_id"]).choices(range(1000, 150000), k=r["input_tokens"])
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": r["output_tokens_target"],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    send_s = time.perf_counter() - t0
    first_token_s = None
    end_s = None
    usage = None
    finish = None
    error = None
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    if choice.get("text") and first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        end_s = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)
        end_s = time.perf_counter() - t0
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return {
        "request_id": r["request_id"],
        "category": r.get("category"),
        "arrival_ms": r["arrival_ms"],
        "input_tokens_target": r["input_tokens"],
        "output_tokens_target": r["output_tokens_target"],
        "send_ms": round(send_s * 1000, 3),
        "first_token_ms": round(first_token_s * 1000, 3) if first_token_s is not None else None,
        "end_ms": round(end_s * 1000, 3),
        "ttft_ms": round((first_token_s - arrival_s) * 1000, 3) if first_token_s is not None else None,
        "tpot_ms": round((end_s - first_token_s) * 1000 / (completion_tokens - 1), 3)
        if first_token_s is not None and completion_tokens and completion_tokens > 1 else None,
        "e2e_ms": round((end_s - arrival_s) * 1000, 3),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "finish": finish,
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--slo-ttft-ms", type=float, default=SLO_TTFT_MS)
    args = ap.parse_args()
    out = args.out or ROOT / "results" / f"hw_{args.tag}.json"
    rows_in = [json.loads(l) for l in args.workload.read_text().splitlines() if l.strip()]
    t0 = time.perf_counter() + 0.2
    barrier = threading.Barrier(len(rows_in))
    results: list[dict] = [None] * len(rows_in)

    def worker(i, r):
        barrier.wait()
        results[i] = replay_one(r, args.base_url, args.model, t0, barrier)

    threads = [threading.Thread(target=worker, args=(i, r)) for i, r in enumerate(rows_in)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    ok = [r for r in results if r["error"] is None and r["ttft_ms"] is not None and r["finish"] == "length"]
    completed = sum(r["error"] is None and r["finish"] == "length" for r in results)
    qualified = [r for r in ok if r["ttft_ms"] <= args.slo_ttft_ms]
    output_tokens = sum(r["completion_tokens"] or 0 for r in ok)
    qualified_output = sum(r["completion_tokens"] or 0 for r in qualified)
    window_s = (max(r["end_ms"] for r in results) - min(r["arrival_ms"] for r in results)) / 1000.0
    ttfts = [r["ttft_ms"] for r in ok]
    tports = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
    completion_rate = completed / len(results)
    ttft_p99 = percentile(ttfts, 99)
    summary = {
        "requests": len(results),
        "completed": completed,
        "completion_rate": round(completion_rate, 4),
        "qualified_requests": len(qualified),
        "ttft_ms": {"p50": round(percentile(ttfts, 50), 3), "p99": round(ttft_p99, 3), "max": round(max(ttfts), 3)} if ttfts else None,
        "tpot_ms": {"p50": round(percentile(tports, 50), 3), "p99": round(percentile(tports, 99), 3)} if tports else None,
        "window_s": round(window_s, 3),
        "output_tokens": output_tokens,
        "output_tokens_per_s": round(output_tokens / window_s, 2) if window_s else None,
        "goodput_tok_s_window": round(qualified_output / window_s, 2) if window_s else None,
        "goodput_tok_s_60s": round(qualified_output / 60.0, 2),
        "slo": {"ttft_p99_ms": args.slo_ttft_ms, "completion_rate_min": 0.99},
        "meets_constraints": bool(completion_rate >= 0.99 and ttft_p99 is not None and ttft_p99 <= args.slo_ttft_ms),
    }
    payload = {
        "model": args.model,
        "base_url": args.base_url,
        "workload": str(args.workload),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_validated": True,
        "summary": summary,
        "requests": results,
        "command": f"python3 hw_replay.py --tag {args.tag} --base-url {args.base_url}",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
