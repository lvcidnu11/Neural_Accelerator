# Submission and Repository Organization

The final deliverable and rubric checklist is in [requirements.md](requirements.md),
and the preserved midterm ISA checkpoint checklist is in [checkpoint.md](checkpoint.md).
Both `main` and `rtl-systolic-array` include the full progression from B0–TPU
Spike measurements through CV-Wally RTL integration (`qmac8`/`requant8`,
memory-hierarchy extensions, microkernels, timing/pipelining, `Xsa v0.3`
systolic array + fused requantization), SAED32 synthesis manifests, and
bit-exact non-linear software optimizations (`--model-opt`).

See the root [README.md](../README.md) for headline results and repository map,
[reproduction.md](reproduction.md) for exact build/simulation/synthesis commands,
and [results/README.md](../results/README.md) for the index of all committed
JSON evidence manifests. Final presentation slides and the 6–8 page paper are
maintained separately from the Git code submission.

Downloaded dependencies, checkpoints, Python environments, generated models,
compiled `.dylib`/ELFs, `hardware/cvw/`, and large simulation traces are
ignored by `.gitignore`; pinned setup scripts and
[cvw-qmac-integration.patch](../hardware/eda/cvw-qmac-integration.patch)
recreate them deterministically. Compact results and SHA-256 provenance are
tracked.

To verify repository cleanliness and Spike summary integrity before pushing:

```sh
git status --short
git diff --check
python3 scripts/summarize_spike_results.py --check
git log -10 --oneline
```

AI assistance is documented chronologically in [AI_USAGE.md](../AI_USAGE.md).
