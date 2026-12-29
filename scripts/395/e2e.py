"""Ch2 matched 512/32, three measured requests after warmup."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

workload = Path("results/e2e.requests.jsonl")
workload.write_text("".join(json.dumps(dict(request_id=str(i), input_tokens=512,
    output_tokens_target=32)) + "\n" for i in range(3)))
out = Path("code/part1-modeling/chapter2/results/e2e_qwen1.7b_395.json")
subprocess.run([sys.executable, "code/part2-ai-design/chapter9-1/hw_replay.py",
                "--tag", "395", "--model", "/work/models/Qwen3-1.7B",
                "--workload", str(workload), "--out", str(out)], check=True)
data = json.loads(out.read_text())
for key in ["ttft_ms", "tpot_ms", "decode_tok_s"]:
    values = [r[key] for r in data["requests"]]
    data[key + "_p50"] = statistics.median(values)
    data[key + "_p99"] = float(np.percentile(values, 99))
out.write_text(json.dumps(data, indent=2))
