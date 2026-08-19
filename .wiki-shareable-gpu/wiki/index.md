# Wiki Index — DSCP Feasibility Research

Master wiki for the Decentralized Shareable Compute Protocol feasibility study.
**Start here:** [[synthesis/domain-index]] — map of all 10 research domain branches.

Keep summaries tight — one line each.

---

## Synthesis

- [[synthesis/domain-index]] — Map of 10 research domains, branch names, status, key findings
- [[synthesis/feasibility-report]] — Go/no-go verdict for 2-node RTX 3060 TinyLlama MVP
- [[synthesis/architecture-decisions]] — ADRs derived from domain research
- [[synthesis/implementation-roadmap]] — Ordered Phase 1 Core task list

## Concepts

- [[concepts/activation-cache]] — Client-Side Activation Cache *(from research/prior-art)*
- [[concepts/activation-tensor]] — Activation Tensor *(from research/pipeline-parallelism)*
- [[concepts/base64-overhead]] — Base64 Overhead *(from research/tensor-transport)*
- [[concepts/circuit-relay]] — Circuit Relay v2 *(from research/p2p-networking)*
- [[concepts/greedy-routing]] — Greedy Routing *(from research/prior-art)*
- [[concepts/minimum-viable-dashboard]] — Minimum Viable Dashboard *(from research/dashboard-ux)*
- [[concepts/nf4-vram-math]] — NF4 VRAM Math *(from research/quantization)*
- [[concepts/pipeline-bubble]] — Pipeline Bubble *(from research/pipeline-parallelism)*
- [[concepts/proof-of-computation]] — Proof of Computation *(from research/incentive-design)*
- [[concepts/roofline-model]] — Roofline Model *(from research/hardware-benchmarks)*
- [[concepts/run-with-redundancy]] — run_with_redundancy() *(from research/fault-tolerance)*
- [[concepts/sandbox-tiers]] — Sandbox Tiers *(from research/security-model)*

## Entities

- [[entities/dcutr]] — DCUtR *(from research/p2p-networking)*
- [[entities/exo-(apple)]] — Exo (Apple) *(from research/prior-art)*
- [[entities/llama.cpp-distributed---s]] — llama.cpp distributed / server mode *(from research/prior-art)*
- [[entities/petals-(bigscience)]] — Petals (BigScience) *(from research/prior-art)*
- [[entities/vllm-disaggregated-servin]] — vLLM disaggregated serving *(from research/prior-art)*

## Sources

- [[sources/activation-attacks]] — Activation Attacks — arxiv 2503.09022: 88.4% prompt reconstruction from activations (Llama-65B) *(from research/security-model)*
- [[sources/awq-gptq]] — AWQ and GPTQ — AWQ + Marlin kernels: 2.7-3.9x speedup vs FP16 *(from research/quantization)*
- [[sources/bitsandbytes-nf4]] — bitsandbytes NF4 — TinyLlama NF4+dq: ~0.35 GB total, ~0.175 GB per 11-layer shard *(from research/quantization)*
- [[sources/gpipe-pipedream]] — GPipe and PipeDream — Bubble formula: (p-1)/(m+p-1). At p=2,m=1: 50% bubble *(from research/pipeline-parallelism)*
- [[sources/grpc-vs-http]] — gRPC vs HTTP REST — Pre-serialized: gRPC 3.4x faster throughput *(from research/tensor-transport)*
- [[sources/helium-burn-mint]] — Helium Network — Burn HNT → Data Credits (stable utility). Mine HNT for coverage. *(from research/incentive-design)*
- [[sources/hivemind-dht]] — Hivemind DHT — Hivemind DHT is Kademlia-inspired (bucket_size=20 as K, parallel_rpc as alpha) running over lib *(from research/p2p-networking)*
- [[sources/libp2p-nat-traversal]] — libp2p NAT Traversal — Hivemind DHT requires at least one bootstrap peer with a reachable public IP. Peers behind NAT  *(from research/p2p-networking)*
- [[sources/nextjs14-patterns]] — Next.js 14 App Router — Real-time: needs `'use client'` components *(from research/dashboard-ux)*
- [[sources/petals-architecture]] — Petals Architecture — ~6 tok/s for 176B on volunteer GPUs *(from research/pipeline-parallelism)*
- [[sources/petals-fault-model]] — Petals Fault Tolerance — Client caches activations at each boundary *(from research/fault-tolerance)*
- [[sources/rtx3060-benchmarks]] — RTX 3060 Benchmarks — Desktop RTX 3060: 12 GB GDDR6, 360 GB/s bandwidth, 3584 CUDA cores, 13 TFLOPS FP32, 51 TFLOPS F *(from research/hardware-benchmarks)*
- [[sources/safetensors-format]] — safetensors — In-memory: `save(tensors)` / `load(buf)` — sub-ms for 4 KB activation *(from research/tensor-transport)*
- [[sources/sandbox-security]] — Python Sandbox Security — `__subclasses__()` attack bypasses builtins removal (CVE-2024-28397 class) *(from research/security-model)*
- [[sources/swr-vs-websocket]] — SWR vs WebSocket — SWR at 2s: 0.9 MB/hr per client (negligible) *(from research/dashboard-ux)*
