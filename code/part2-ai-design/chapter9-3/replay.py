"""Replay one registered placement and verify the full request ledger."""

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def make_plan(split, key):
    plan = read(f"inputs/{split}.json")
    preset, *changes = map(int, key.split("-"))
    plan["pools"] = read(f"inputs/pools{preset}.json")
    if changes:
        cards, big, small, chunk, kv_gib, *options = changes
        for j, pool in enumerate(plan["pools"]):
            experiment = pool["experiment"]
            strategy = experiment["strategy"]
            infra = experiment["infra"]
            devices = range(cards, 4) if j else range(cards)
            infra["devices"] = [
                dict(infra["devices"][0], id=f"gpu{x}") for x in devices
            ]
            active = small if j else big
            strategy.update(
                replicas=len(devices) // strategy["tensor_parallel_size"],
                max_active_requests=active,
                prefill_chunk_tokens=chunk,
                max_batch_size=max(8, active),
            )
            strategy["memory"]["kv_pool_bytes"] = (36 if j else kv_gib) * 2**30
            if options:
                strategy["model"].update(kv_bytes=1, kv_dtype="float8_e4m3")
                if len(options) > 1 and j:
                    strategy["prefill_chunk_tokens"] = options[1]
                if options[0] == 2 and j:
                    strategy["model"].update(weight_bytes=0.515625, weight_dtype="auto")
    return plan


def summarize(plan, d):
    rows = {r["node_id"]: r for r in d["nodes"]}
    assert len(rows) == len(plan["nodes"]) == len(d["nodes"])
    summary = {
        k: d[k]
        for k in (
            "configuration_sha256",
            "trace_sha256",
            "status",
            "error_code",
            "counts",
            "events_processed",
        )
    }
    summary["prefill_chunks"] = sum(r["prefill_chunks"] for r in rows.values())
    summary["recomputed_tokens"] = sum(r["recomputed_tokens"] for r in rows.values())
    summary["preemptions"] = sum(r.get("preemption_count", 0) for r in rows.values())
    if d["status"] != "COMPLETED":
        return summary
    assert (
        d["resources_drained"]
        and max(r["completion_ms"] for r in rows.values()) == d["makespan_ms"]
    )
    for n in plan["nodes"]:
        r = rows[n["node_id"]]
        assert r["model_id"] == n["model_id"] and r["input_tokens"] == n["input_tokens"]
        assert (
            r["status"] == "COMPLETED"
            and r["output_tokens_actual"] == n["output_tokens"]
        )
        last = max((rows[i]["completion_ms"] for i in n["dependencies"]), default=0)
        assert math.isclose(
            r["ready_ms"],
            max(n["release_ms"], last + n["gap_after_deps_ms"]),
            abs_tol=1e-6,
        )
        assert r["ready_ms"] <= r["first_compute_start_ms"] <= r["completion_ms"]
    chain = [rows[i] for i in d["critical_path"]["nodes"]]
    parts = [
        sum(d["critical_path"]["release_wait_ms"]),
        sum(r["queue_wait_ms"] for r in chain),
        sum(r["completion_ms"] - r["first_compute_start_ms"] for r in chain),
    ]
    assert math.isclose(sum(parts), d["makespan_ms"])
    summary.update(
        makespan_s=d["makespan_ms"] / 1000,
        chain_nodes=len(chain),
        chain_release_queue_execution_s=[x / 1000 for x in parts],
        last_model=chain[-1]["model_id"],
    )
    summary["chain"] = [
        {
            "node": r["node_id"],
            "pool": r["model_id"],
            "queue_s": r["queue_wait_ms"] / 1000,
        }
        for r in chain
    ]
    for m in ["32B", "7B"]:
        group = [r for r in rows.values() if r["model_id"] == m]
        cards = [x for x in d["devices"] if x["model_id"] == m]
        summary[m] = {
            "requests": len(group),
            "input_tokens": sum(r["input_tokens"] for r in group),
            "output_tokens": sum(r["output_tokens_actual"] for r in group),
            "utilization_pct": [x["utilization"] * 100 for x in cards],
            "kv_gib": [x["peak_kv_used_bytes"] / 2**30 for x in cards],
            "last_s": max(r["completion_ms"] for r in group) / 1000,
            "median_queue_s": statistics.median(r["queue_wait_ms"] for r in group)
            / 1000,
        }
    return summary


if __name__ == "__main__":
    from mlsys_sim.dag import simulate_dag

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["large", "small"])
    parser.add_argument("key", help="Candidate key from results/summary.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected = read("results/summary.json")[args.split][args.key]
    plan = make_plan(args.split, args.key)
    result = simulate_dag(plan)
    summary = summarize(plan, result)
    print(json.dumps(summary, indent=2))
    args.out.write_text(
        json.dumps(
            {
                "plan": plan,
                "summary": summary,
                "nodes": result["nodes"],
                "devices": result["devices"],
            }
        )
    )
    if summary != expected:
        raise SystemExit(
            "Replay differs from the reference. Compare versions and output before drawing conclusions."
        )
