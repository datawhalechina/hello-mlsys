"""Parse the b7782 default non-strided scoring path (tools/perplexity/perplexity.cpp)."""
import json
import re
from pathlib import Path

root = Path("code/part1-modeling/chapter4/results")
for fmt in ("f16", "q8_0", "q4_k_m"):
    log = root / "395" / ("built-ppl-" + fmt)
    text = log.read_text()
    assert "offloaded 37/37 layers to GPU" in text
    chunks, ctx, batch = map(int, re.search(
        r"perplexity over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+)", text).groups())
    ppl, std = map(float, re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", text).groups())
    result = {
        "model": f"models/qwen3-4b-{fmt}.gguf",
        "corpus": "code/part1-modeling/chapter4/eval/wikitext-2-test.txt",
        "source": str(log),
        "engine": "llama.cpp b7782 gfx1151, 37/37 layers on GPU",
        "protocol": {"chunk_tokens": ctx, "batch": batch, "first_logit_index": ctx // 2},
        "ppl": ppl, "std": std, "n_chunks": chunks,
        "n_tokens": chunks * (ctx - ctx // 2 - 1)
    }
    (root / f"ppl_llamacpp_{fmt}_395.json").write_text(json.dumps(result, indent=2))
