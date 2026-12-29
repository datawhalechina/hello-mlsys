"""Run from repo root with hello-mlsys-agent/packages/simulator on PYTHONPATH."""
import hashlib
import json
import statistics
from pathlib import Path

from mlsys_sim.agent_adapter import simulate_agent_request
from mlsys_sim.agent_contract import validate_agent_response

packages = Path("../hello-mlsys-agent/packages")
for task, folder, workload in [
    ("9.1", "9.1-edge", "assistant_prompts"),
    ("9.2", "9.2-sla", "mixed_burst"),
]:
    root = Path("code/part2-ai-design/chapter" + task.replace(".", "-") + "/results")
    runs = [json.loads((root / "395" / f"{task.replace('.', '')}-{i}.json").read_text())
            for i in range(1, 4)]
    spec = json.loads((packages / f"simulator/examples/agent/task-{task}.protocol.request.json").read_text())
    trace = (packages / f"lab/tasks/{folder}/workloads/{workload}.requests.jsonl").read_bytes()
    assert [json.loads(line) for line in trace.splitlines()] == spec["workload"]["requests"]
    spec["catalog_version"] = "mlsys-agent-catalog-v3"
    spec["infra"]["nodes"][0]["devices"][0]["hardware"] = "ryzen-ai-max-395"
    spec["infra"]["id"] = "395-x1"
    if task == "9.2":
        spec["strategy"]["serving"]["gpu_memory_utilization"] = 0.35
    raw = json.dumps(spec, indent=2).encode()
    sim = simulate_agent_request(raw)
    validate_agent_response(raw, sim)
    assert sim["status"] == "succeeded"
    report = {"trace_sha256": hashlib.sha256(trace).hexdigest(), "spec": spec,
              "comparison": "post-hoc, median of three hardware runs", "requests": []}
    for i, pred in enumerate(sim["requests"]):
        rows = [r["requests"][i] for r in runs]
        assert all(x["request_id"] == pred["request_id"] and x.get("error") is None for x in rows)
        assert pred["status"] == "completed"
        data = {"request_id": pred["request_id"]}
        for key, estimate in [
            ("ttft_ms", pred["first_token_ms"] - pred["ready_ms"]),
            ("tpot_ms", (pred["finished_ms"] - pred["first_token_ms"]) / (pred["output_tokens"] - 1))
        ]:
            measured = statistics.median(x[key] for x in rows)
            data[key] = {"sim": round(estimate, 3), "hw": measured,
                         "sim_minus_hw_pct": round(100 * (estimate / measured - 1), 2)}
        report["requests"].append(data)
    (root / "sim_vs_hw_395.json").write_text(json.dumps(report, indent=2))
    # Preserve a real run in the single-run schema, with all three retained alongside.
    (root / "hw_395.json").write_text(json.dumps(runs[1], indent=2))
