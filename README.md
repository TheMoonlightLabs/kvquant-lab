# kvquant-lab

**Reproducible KV-Cache & Low-Bit Quantization Benchmark Suite** — zero-dependency deterministic benchmark engine, Cloudflare Worker API, and interactive GitHub Pages explorer.

## Research Grounding
Inspired by recent frontier ML-systems work on low-bit quantization and KV-cache compression:
- **arXiv:2612.40897v1** (*How Many Bits Does Intelligence Need?*): decoupling representation loss from floating-point drift, comparing 1-slice INT4 vs FP4_E2M1 vs **2-slice hole-free Radix-16 INT4**, and tracking **per-sample top-1 decision flips** alongside KL divergence.
- **KIVI (ICML 2024)** & channel-outlier KV quantization: comparing per-token vs per-channel Key quantization under heavy-tailed outlier channels.

## Quantization Schemes Benchmarked
| Scheme | Format | K Axis | V Axis | Group |
|---|---|---|---|---|
| `fp32` | FP32 Baseline | — | — | — |
| `int8_per_token` | INT8 Symmetric | per-token | per-token | full |
| `int4_sym_per_token` | INT4 Symmetric `[-7,7]` | per-token | per-token | full |
| `int4_sym_kivi` | INT4 Symmetric `[-7,7]` | per-channel | per-token | 32 |
| `int4_holefree_kivi` | INT4 Hole-Free `[-8,7]` | per-channel | per-token | 32 |
| `fp4_e2m1_per_token` | FP4 E2M1 (MXFP4) | per-token | per-token | 32 |
| `fp4_e2m1_kivi` | FP4 E2M1 (MXFP4) | per-channel | per-token | 32 |
| `nf4_kivi` | NormalFloat4 | per-channel | per-token | 32 |
| `radix16_2slice_kivi` | Radix-16 2-Slice INT4 | per-channel | per-token | 32 |

## Quickstart & Independent Reproduction
```bash
node --test test/*.test.mjs
node src/cli.mjs --seed 42 --seq 256 --dim 64 --queries 64 --outlier-scale 8
```
Because the PRNG (`Mulberry32` + Box-Muller) and quantization kernels are 100% deterministic pure ESM JavaScript, any researcher running the same `--seed` gets **bit-exact** SQNR, KL divergence, and top-1 flip rates across Linux, macOS, Cloudflare Workers, and browsers.

## Live Endpoints
- **GitHub Pages Interactive Explorer:** `https://TheMoonlightLabs.github.io/kvquant-lab/`
- **Cloudflare Worker API:** `GET /health`, `GET /api/bench?seed=42&seq=128&dim=64`, `GET /api/roofline?model=llama3-8b&gpu=h100-sxm&ctx=32768&batch=16&bits=4.5`
