"""Replay a frozen Chapter 8.1 DAG trace against real vLLM endpoints on WX-7900.

Preserves node ids, input/output lengths, dependencies, relative gaps and the
frozen model routing. Prompts are random synthetic token IDs of the frozen
input length; decoding is forced to the frozen output target (`ignore_eos`).
The client keeps at most `--inflight-per-replica * replicas` requests in flight
per model pool, matching the reported W7900D replays.

Run from a directory containing the trace file, e.g.:

    python replay_w7900d.py --trace deep_research_large.requests.jsonl \
        --ledger full.jsonl

The endpoints must already be serving the model names below (see README).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from graphlib import TopologicalSorter
from pathlib import Path

EXPECTED_SHA = {
    "large": "f5a20ecdb114ed909fd1cc5b41ced14b36252f296dddc9d2c0d5160ddb84edf4",
    "small": "6700a1cc9948a0833153fe0ff2b7eebf84f35ffbd27386fbdb557aaf6c45b547",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("deep_research_large.requests.jsonl"))
    parser.add_argument("--ledger", type=Path, default=Path("full.jsonl"))
    parser.add_argument("--ports32", default="18101,18103", help="comma separated ports serving the 32B-side model")
    parser.add_argument("--ports7", default="18104,18105,18106,18107", help="comma separated ports serving the 7B-side model")
    parser.add_argument("--model32", default="qwen3.6-35b-a3b")
    parser.add_argument("--model7", default="qwen3-8b")
    parser.add_argument("--inflight-per-replica", type=int, default=6)
    parser.add_argument("--stream", action="store_true", help="record first_token from streaming responses")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_path = args.trace
    sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    stem = trace_path.name.split(".")[0].removeprefix("deep_research_")
    if stem in EXPECTED_SHA:
        assert sha == EXPECTED_SHA[stem], f"unexpected trace sha256: {sha}"
    nodes = {r["request_id"]: r for r in map(json.loads, trace_path.read_text().splitlines())}
    order = list(TopologicalSorter({k: r.get("depends_on", []) for k, r in nodes.items()}).static_order())
    assert len(order) == len(nodes)
    pools = {
        "llm-7b": (args.model7, [int(p) for p in args.ports7.split(",")]),
        "llm-32b": (args.model32, [int(p) for p in args.ports32.split(",")]),
    }
    ledger = args.ledger

    def generate(k: str, model: str, port: int, base: float) -> dict:
        r = nodes[k]
        prompt = random.Random(k).choices(range(1000, 30000), k=r["input_tokens"])
        body = {
            "model": model,
            "prompt": prompt,
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": r["output_tokens_target"],
        }
        result = {"first_token": None, "finish": None, "id": None, "served_model": None}
        if args.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        usage = None
        try:
            with urllib.request.urlopen(req, timeout=3600) as res:
                if not args.stream:
                    data = json.load(res)
                    usage = data["usage"]
                    result["finish"] = data["choices"][0]["finish_reason"]
                    result["id"] = data.get("id")
                    result["served_model"] = data.get("model")
                else:
                    for raw_line in res:
                        if not raw_line.startswith(b"data: "):
                            continue
                        payload = raw_line[6:].strip()
                        if payload == b"[DONE]":
                            break
                        data = json.loads(payload)
                        if data.get("id"):
                            result["id"] = data["id"]
                        if data.get("model"):
                            result["served_model"] = data["model"]
                        if data.get("usage"):
                            usage = data["usage"]
                        for choice in data.get("choices", []):
                            if choice.get("text") and result["first_token"] is None:
                                result["first_token"] = time.monotonic() - base
                            if choice.get("finish_reason"):
                                result["finish"] = choice["finish_reason"]
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read()[:400]) from exc
        if usage is None or result["served_model"] != model:
            raise ValueError((k, usage, result["served_model"]))
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (
            len(prompt),
            body["max_tokens"],
        ):
            raise ValueError((k, usage, len(prompt), body["max_tokens"]))
        if result["finish"] != "length":
            raise ValueError((k, result["finish"]))
        result["usage"] = usage
        return result

    async def run_all() -> None:
        done = (
            {r["key"]: r for r in map(json.loads, ledger.read_text().splitlines())}
            if ledger.exists()
            else {}
        )
        start = next(iter(done.values()))["epoch"] if done else time.time()
        base = time.monotonic() - (time.time() - start)

        def now() -> float:
            return time.monotonic() - base

        tasks: dict[str, asyncio.Task] = {}
        load = {p: 0 for _, ports in pools.values() for p in ports}
        limits = {
            m: asyncio.Semaphore(args.inflight_per_replica * len(ports))
            for m, (_, ports) in pools.items()
        }

        async def run(k: str):
            if k in done:
                return done[k]["end"]
            r = nodes[k]
            parents = [await tasks[p] for p in r.get("depends_on", [])]
            release = (
                max(parents) + r.get("gap_after_deps_ms", 0) / 1000
                if parents
                else r["arrival_ms"] / 1000
            )
            while now() < release:
                await asyncio.sleep(max(0.0, release - now()))
            m = r["target_model"]
            model, ports = pools[m]
            async with limits[m]:
                for attempt in range(10):
                    port = min(ports, key=lambda p: load[p])
                    load[port] += 1
                    try:
                        begin = now()
                        result = await asyncio.to_thread(generate, k, model, port, base)
                        break
                    except Exception as exc:
                        print("retry", k, port, exc, flush=True)
                        if attempt == 9:
                            raise
                        await asyncio.sleep(10)
                    finally:
                        load[port] -= 1
                end = now()
                row = {
                    "key": k,
                    "epoch": start,
                    "release": release,
                    "begin": begin,
                    "end": end,
                    "port": port,
                    "model": model,
                    "usage": result["usage"],
                    "id": result["id"],
                    "finish": result["finish"],
                }
                if result["first_token"] is not None:
                    row["first_token"] = result["first_token"]
                with ledger.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                done[k] = row
                print(len(done), k, model, round(end, 2), flush=True)
                return end

        for k in order:
            tasks[k] = asyncio.create_task(run(k))
        await asyncio.gather(*tasks.values())
        assert len(done) == len(nodes)
        print("complete", sha, max(x["end"] for x in done.values()))

    asyncio.run(run_all())


if __name__ == "__main__":
    main()
