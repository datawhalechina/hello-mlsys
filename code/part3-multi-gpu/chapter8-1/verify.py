"""Check the archived comparisons and reproduce the development selections."""

from math import isclose

from replay import make_plan, read


def verify():
    data = read("results/summary.json")
    picks = read("results/selection.json")["development_picks"]
    for split, runs in data.items():
        assert len({x["trace_sha256"] for x in runs.values()}) == 1
        assert len({x["configuration_sha256"] for x in runs.values()}) == len(runs)
        nodes = read(f"inputs/{split}.json")["nodes"]
        for key, row in runs.items():
            assert row["counts"]["completed"] == row["counts"]["total"] == len(nodes)
            assert row["status"] == "COMPLETED"
            assert isclose(
                sum(row["chain_release_queue_execution_s"]), row["makespan_s"]
            )
            assert isclose(
                sum(r["queue_s"] for r in row["chain"]),
                row["chain_release_queue_execution_s"][1],
            )
            for m in ["32B", "7B"]:
                group = [n for n in nodes if n["model_id"] == m]
                assert len(group) == row[m]["requests"]
                for metric in ["input_tokens", "output_tokens"]:
                    assert sum(n[metric] for n in group) == row[m][metric]
            assert (
                row["configuration_sha256"]
                == data["large"][key]["configuration_sha256"]
            )
        print(split, len(runs), "completed configurations")
    allowed = {k: [] for k in picks}
    for key, row in data["large"].items():
        big, small = [
            p["experiment"]["strategy"]["model"]
            for p in make_plan("large", key)["pools"]
        ]
        score = (row["makespan_s"], key)
        allowed["all"].append(score)
        if big["weight_bytes"] == 0.515625 and small["weight_bytes"] == 1:
            allowed["compact_kv"].append(score)
            if big["kv_bytes"] == small["kv_bytes"] == 2:
                allowed["original_precision"].append(score)
    for label, group in allowed.items():
        seconds, key = min(group)
        assert key == picks[label]
        print(label, key, round(seconds, 3), "s")


if __name__ == "__main__":
    verify()
