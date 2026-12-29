"""Check the archived measurements without requiring a GPU."""
import json
import math
import re
from pathlib import Path

base = Path("code/part1-modeling")
serving = Path("code/part2-serving")
parallel = Path("code/part3-multi-gpu")


def reject_constant(value):
    raise ValueError(value)


def read(path):
    return json.loads(path.read_text(), parse_constant=reject_constant)


for directory in [*(base / f"chapter{i}" for i in (1, 2, 3, 4)), parallel / "chapter8"]:
    files = list((directory / "results").glob("*395.json"))
    assert files
    for f in files:
        d = read(f)
        if f.name.startswith("latency"):
            assert len(d["runs"]) == 10
            for r in d["runs"]:
                assert r["n_out"] > 0 and r["wall_s"] > 0
                assert abs(r["ttft_ms"] + sum(r["intervals_ms"]) - 1000 * r["wall_s"]) < 1
        if f.name.startswith("ppl"):
            assert d["ppl"] > 0 and d["n_tokens"] > 0
            assert d.get("misses", 0) == d.get("misses_fixed", 0)
ch5 = serving / "chapter5/results/hw-395"
for mode, n, count in [("closed", 200, 4), ("open", 120, 2), ("low", 120, 2)]:
    points = read(ch5 / mode / "summary.json")["points"]
    assert len(points) == count
    for x in points:
        raw = read(ch5.parent / x["raw_json"])
        assert x["completed"] == raw["completed"] == n
        assert x["failed"] == raw["failed"] == x["returncode"] == 0
        assert x["metrics"]["n_samples"] > 0
for engine in ["vllm", "llamacpp"]:
    directory = serving / "chapter6/results/framework-395" / engine
    points = read(directory / "summary.json")["points"]
    assert len(points) == 4
    for c, point in zip([1, 8, 32, 64], points):
        reqs = [json.loads(x) for x in (directory / f"c{c}/requests.jsonl").read_text().splitlines()]
        assert len(reqs) == point["successful_requests"] == 200
        assert sum(x["n_completion_tokens"] for x in reqs) == point["output_tokens_total"]
        assert all(x["status"] == 200 and not x["error"] for x in reqs)
for i in (1, 2):
    directory = serving / f"chapter6-{i}/results"
    comparison = read(directory / "sim_vs_hw_395.json")
    for rep in (1, 2, 3):
        data = read(directory / f"395/9{i}-{rep}.json")
        assert len(data["requests"]) == 6 * i == len(comparison["requests"])
        assert all(r["ttft_ms"] > 0 and r["tpot_ms"] > 0 for r in data["requests"])
        if i == 2:
            assert data["summary"]["completed"] == 12
            assert all(r["completion_tokens"] == r["output_tokens_target"] for r in data["requests"])
        if rep == 2:
            assert data == read(directory / "hw_395.json")
for size in (4, 14, 32):
    d = read(serving / f"chapter6-1/results/395/capacity_{size}b.json")
    assert any(re.search(r"offloaded ([1-9]\d*)/\1 layers to GPU", line) for line in d["offload"])
    assert [p["input_tokens"] for p in d["points"]] == [512, 4096]
    for point in d["points"]:
        assert len(point["requests"]) == 3 and math.isfinite(point["decode_tok_s"])
        for row in point["requests"]:
            assert row["status"] == 200 and not row["error"]
            assert row["n_prompt_tokens"] == point["input_tokens"]
            assert row["n_completion_tokens"] == 64
print("395 measurements verified")
