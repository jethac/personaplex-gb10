# personaplex-gb10 — real-time PersonaPlex on NVIDIA GB10 (DGX Spark / ThinkStation PGX)

**Headline:** stock [PersonaPlex-7B](https://github.com/NVIDIA/personaplex)
runs at **101.7 ms per 80 ms audio frame** on GB10 (sm_121) — it cannot hit
its own real-time budget. With this work: **46.5 ms p50 / 48.2 ms p99.9
sustained over a 30-minute soak, zero budget misses in 38,453 frames**,
with an 8-bit weight-only quality floor (bf16 activations) whose
perceptual transparency was **blind-tested** (5-pair matched A/B, 0/5
discrimination) and whose numeric drift is flat over 1500 teacher-forced
frames.

| config | total ms p50 / p99 / p99.9 | 80 ms budget misses |
|---|---|---|
| stock bf16 | 101.66 / 103.52 / 103.59 | 475/475 |
| fp8 (amarrmb) | 77.61 / 78.86 / 79.50 | 0 |
| w8a16 (ours) | 61.42 / 62.78 / 63.02 | 0 |
| **`--fast`** | **46.47 / 47.58 / 48.11** | **0** |

`--fast` = `--w8a16 --dep-q-exit 8 --skip-other-mimi --mimi-fp16`.
Full evidence: [results/ABLATIONS.md](results/ABLATIONS.md),
[results/DIVERGENCE.md](results/DIVERGENCE.md) (quality gates),
[results/SOAK-30MIN-fast.txt](results/SOAK-30MIN-fast.txt),
[results/PROFILE-ANALYSIS.md](results/PROFILE-ANALYSIS.md),
[results/KERNEL-AUDIT.md](results/KERNEL-AUDIT.md),
[bench/microbench/README.md](bench/microbench/README.md) (GEMV lab).

## Quickstart (zero build)

```bash
git clone https://github.com/jethac/personaplex-gb10
cd personaplex-gb10
./install/setup.sh            # venv + torch cu130 + prebuilt wheels + ptxas fix + sanity check
# request access to nvidia/personaplex-7b-v1 on Hugging Face, then:
~/venv-pp-gb10/bin/huggingface-cli login
taskset -c 5-9,15-19 ~/venv-pp-gb10/bin/python bench/bench.py --fast --frames 500 --out /tmp/pp-repro
```

The release wheels save you the Rust toolchain (sphn) and any patching:
`moshi_personaplex-0.1.0+gb10` (the model stack with all flags) and
`sphn-0.1.12` (cp312 linux_aarch64). See [playbook.md](playbook.md) for
the full setup story, gotchas, and profiling commands, and
[bench/protocol.md](bench/protocol.md) for the pre-registered measurement
methodology. Serve with the same flags via `moshi-server` (SSL) — all
optimizations are **opt-in**: with no flags, behavior is byte-identical
to upstream (verified by seeded token/audio comparison).

## What's inside the wheel (source: fork branches)

- Fork branches: [`pr-build-fixes`](https://github.com/jethac/personaplex/tree/pr-build-fixes)
  and [`pr-gb10-realtime`](https://github.com/jethac/personaplex/tree/pr-gb10-realtime)
  (upstream PRs: *(PR links pending)*).
- w8a16 weight-only quantization: fp8-stored weights, per-channel scales,
  Triton dequant-in-register GEMV (222-242 GB/s cold on sm_121),
  bf16 activations untouched.
- Depformer early exit (output-invariant in the serve flow), second-mimi
  skip (discarded work), fp16+compiled mimi, capability-gated fp8 path.

## Attribution

This work stands on community shoulders:

- **@amarrmb** — foremost: the FP8 quantization groundwork, serve-path
  optimizations, and GB10/Thor setup pitfalls
  ([amarrmb/personaplex](https://github.com/amarrmb/personaplex)); their
  commits are carried verbatim with authorship preserved in our branches.
- **@gplv2** — the depformer dep_q observation (upstream issue #3).
- **@acatovic** — the torch-pin conflict report (issue #3).
- **@listerheaton** — Triton ptxas notes for sm_121 (issue #3).
- **@SuperMarioYL** (upstream PR #78) and **@haosenwang1018** (PR #63) —
  parallel dependency-pin fixes.
- **@mvanhorn** (PR #72) — independently reached the unused-other_mimi
  observation.
- **@kiralpoon** (PR #37) — environment/setup patterns referenced in the
  playbook.
- Engineering driven by **Claude (Fable 5)**, including the ADHD
  parallel-ideation skill, per the accompanying write-up.

## License

MIT (matching upstream PersonaPlex). See [LICENSE](LICENSE).
