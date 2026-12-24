# 第 8 章框架横评：RX 9070 XT（2026-12-24 UTC 凌晨）

与 `../framework/` 的 RX 7900 XTX 结果同脚本、同负载：Qwen3-4B，ISL=256/OSL=128，200 prompts/点，seed=42，temperature=0，ignore_eos；SLO 800/100/15000 ms。

- vLLM 0.29.0 容器，GPU1：C=1/8/32/64。原 `results/framework-9070xt/vllm/summary.json`。
- llama.cpp b7782 UI（08f3f4a8a），F16 GGUF 由 `/mnt/public/models/Qwen3-4B` 转换，64 slots × 512 ctx，`--no-cache-prompt`。原 `results/framework-9070xt/llamacpp/summary.json`。
- 边界：llama.cpp 9070 XT 运行中每 200 条约有 6–8 条被服务端以 stop 提前终止（`ignore_eos` 未完全生效）；输入/output 结算按实际 usage，SLO 判定仍按请求级 TTFT/TPOT/E2E 与完成率计算，另有记录。
