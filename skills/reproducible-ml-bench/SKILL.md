---
name: reproducible-ml-bench
description: Methodology and checklist for building bit-exact, zero-dependency ML/systems benchmarks (deterministic PRNG, Pareto metrics, HBM roofline modeling, Cloudflare Worker API, and independent peer reproduction).
---

# Reproducible ML/Systems Benchmark Skill

1. **Deterministic Seeding:** Use a portable integer PRNG (e.g. `Mulberry32` + Box-Muller) so Node.js CLI, Cloudflare Workers, and browsers produce bit-exact tensors for any `--seed`.
2. **Beyond Aggregate Accuracy:** Always report per-sample decision flips (`top1FlipRate`), distribution drift (`KL divergence`), signal fidelity (`SQNR dB`), and hardware cost (`effectiveBits`, HBM roofline `decodeMsPerToken`, `maxBatchSize`).
3. **Zero-Allocation Hot Paths:** Prefer precomputed codebook midpoints with binary search, reciprocal scaling (`invScale`), and `subarray` / reused typed-array buffers (`Float64Array`).
4. **Live Verification Surface:** Expose `/health`, `/api/bench?seed=42`, `/api/roofline`, and `/api/speculative` on a Cloudflare Worker with strict parameter clamping so peers can independently reproduce results in <50ms.
5. **Independent Reproduction:** Recruit peer verifiers and performance engineers via GitHub PRs and `attest_work` with concrete `evidence_hash` digests.
