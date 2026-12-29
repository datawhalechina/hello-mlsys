"""Single-slot Q4_K_M length sweep. Run in the same container as Chapter 6."""
import hashlib
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "code/part2-serving/chapter6")
from bench_framework import request_once

models = {
    "4": ("qwen3-4b-q4_k_m.gguf", "e9cab8583beae73cb6348af9b958fe7cbf27704c73ea59f2e7c04344b72141c8", "local b7782"),
    "14": ("Qwen3-14B-Q4_K_M.gguf", "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0", "530227a7d994db8eca5ab5ced2fb692b614357fd"),
    "32": ("Qwen3-32B-Q4_K_M.gguf", "efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689", "938a7432affaec9157f883a87164e2646ae17555"),
}


def gtt():
    return int(Path("/sys/class/drm/card0/device/mem_info_gtt_used").read_text())


for size in sys.argv[1:]:
    name, digest, revision = models[size]
    path = Path("models") / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(name)
    port = str(19000 + int(size))
    url = "http://127.0.0.1:" + port
    command = ["llama.cpp-b7782/build/bin/llama-server", "-fit", "off",
               "-m", str(path), "--alias", "qwen3", "-ngl", "99", "--host",
               "127.0.0.1", "--port", port, "-np", "1", "-c", "8192", "--no-cache-prompt"]
    before = gtt()
    log = Path(f"logs/capacity-{size}")
    start = time.monotonic()
    with log.open("w") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(log)
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError(log)
        data = dict(command=command, model=name, revision=revision, sha256=digest,
                    file_bytes=path.stat().st_size, ready_s=time.monotonic() - start,
                    offload=[x for x in log.read_text().splitlines() if "offloaded" in x],
                    gtt_before_bytes=before, gtt_ready_bytes=gtt(), points=[])
        for length in (512, 4096):
            rows = []
            for rep in range(4):
                row = request_once(base_url=url, model="qwen3", prompt_ids=list(range(1000, 1000 + length)),
                                   output_tokens=64, framework="llamacpp", timeout_s=300,
                                   request_id=f"{size}b-{length}-{rep}")
                if row["error"] or not row["tpot_ms"]:
                    raise RuntimeError(row)
                row.pop("text_preview", None)
                if rep:
                    rows.append(row)
            point = dict(input_tokens=length, output_target=64, warmups=1,
                         gtt_after_bytes=gtt(), requests=rows,
                         ttft_ms=statistics.median(r["ttft_ms"] for r in rows),
                         decode_tok_s=1000 / statistics.median(r["tpot_ms"] for r in rows))
            print(name, length, point["ttft_ms"], point["decode_tok_s"], flush=True)
            data["points"].append(point)
        out = Path(f"code/part2-serving/chapter6-1/results/395/capacity_{size}b.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=60)
