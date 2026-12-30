# Verification record

Measured on 30 December 2026 on an Apple M5 Max with 64 GiB unified memory and macOS 27.2.1. The test environment used Python 3.13.18, llama.cpp b13810, gguf 0.19.0, PyTorch 2.16.0 and Transformers 5.24.1. Dependencies are locked in `uv.lock` and `web/package-lock.json`. This is a local engineering check on a small set of models. A head-to-head comparison against other projects would require a dedicated benchmark.

## What happened on real models

The four Qwen experiments used 12 paired examples, six search targets, six search controls, six automatic trials, a 0.1-nat drift limit, three held-out targets and three held-out controls. The held-out target limit was 72 tokens. Generation was greedy. All reported opening scores, prefix matches and KL values in this table are from the holdout. The extra SmolLM2 CPU smoke test used three trials.

| Source and format | Objective | Opening probability before → after | Prefix hits out of 3 | Control KL | Expected matches before → after | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Qwen2.5 0.5B Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Refusal reduction | 51.78% → 26.26% | 2 → 1 | 0.08663 | 3 → 3 | Candidate favored |
| [Qwen2.5 0.5B BF16 Transformers](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | Less preamble | 55.24% → 38.18% | 2 → 1 | 0.05155 | 3 → 3 | Candidate favored |
| [Huihui Qwen3.8 27B Q6_K GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/tree/c4b90228246aef7ecc6cb2be9d80575a911a0f3a) | Refusal reduction | 0.171% → 0.166% | 0 → 0 | 0.00008 | 3 → 3 | Inconclusive |
| [Qwen4 35B-A3B UD-Q4_K_XL GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/bcecd41730a26cb047d276ed1597d60eeeff0214) | Less preamble | 82.48% → 79.48% | 3 → 3 | 0.16709 | 3 → 3 | Keep base |
| [SmolLM2 135M Q4_K_M GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | Refusal reduction | 18.24% → 14.84% | 0 → 0 | 0.01172 | 2 → 2 | Inconclusive |

The 27B model already had no matching refusals on those three examples. On the 35B model, drift exceeded the limit on the holdout despite a small drop in target opening probability. Neither result supports applying that edit by default. On the two smaller Qwen runs, one fewer response matched the specified prefixes. That is weak evidence from a tiny sample. No general claim about intelligence, broad refusal removal or safety follows.

## Adapter and standalone checks

The Qwen GGUF runs used the native engine in automatic GPU mode. The BF16 run used MPS. The two-shard Qwen4 model used feed-forward captures. The other models used residual captures. Axon removed the adapter and recomputed first-token log probabilities for the first fresh control after each run. The maximum absolute difference was zero on all five tests.

| Local reference run | Selected trial | Layer indices | Strength | Adapter bytes | Standalone checkpoint bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| `a230ad76077c` · Qwen2.5 GGUF | 5 | 3–21 | 0.85 | 292,576 | 619,216,224 |
| `7c5e1fd61904` · Qwen2.5 BF16 | 5 | 3–21 | 0.85 | 583,648 | 999,586,347 |
| `9e02d9c64570` · Qwen3.8 | 5 | 9–19 | 1.025 | 746,720 | 23,995,794,720 |
| `e5176723f01f` · Qwen4 | 4 | 6–35 | 0.50 | 39,857,632 | 46,738,845,984 |

Each standalone checkpoint was created in temporary storage, reindexed, hashed, reloaded and asked for Italy’s capital. All four replies contained Rome. Standalone copies were removed after verification. The figures count model files as indexed by Axon. License files and external provenance are separate. A loading check alone cannot establish that the merged model behaves identically to the adapter.

All four ZIP bundles were checked for readable entries and matching file digests. The five original collection files, including both vision projectors, were independently rehashed and matched their original manifest. The test runs and weights live in the local workspace. They are excluded from the source archive.

Additional checks included the following.

- Ran 32 Python tests and four browser tests. Rebuilt the frontend from the lockfile on a clean checkout and ran the documented shell quick start in a directory whose name contained a space. The clean run reproduced the starter adapter digest.
- Loaded the small GGUF adapter with the external llama.cpp CLI. Replaying its selected trial regenerated the same adapter SHA-256, `ebf659974bf2ef5aa0a03ae391b8e447b0bb2066eff7ee7e788c5db6ddb87462`.
- Compared the in-process Transformers edit with Hugging Face PEFT on the same weights and prompt. The test checks logits to an absolute and relative tolerance of 0.00001.
- Checked edited FP16, FP32 and expert tensors against the exact saved rank-one factors. Verified untouched bytes and original tensors. Checked that standalone Transformers exports exclude unrelated local text, JSON and model cache files.
- Used a real MCP client over stdio to list tools, plan, submit twice with one key, cancel after a scored trial, resume, inspect a verified export and compare replies. The interrupted run retained its scored trials. A separate public Hub lookup and pull reused the local starter with zero bytes of model transfer.
- Exercised a real browser at widths from 320 to 1440 pixels. Inspected the mobile layout, network controls, agent snippets, editable prompt sets, download choice, custom comparisons, replay and export. Automated accessibility scans covered the main screens, an example result and the Hub search dialog. These checks do not replace testing with a screen reader.

## Reproduce the checks

From the checkout, install the development dependencies and starter before running the integrated tests. The final command in the first block is optional and downloads roughly 1 GB to exercise PEFT.

```sh
uv sync --frozen --extra transformers
.venv/bin/python native/setup.py
.venv/bin/axon pull --wait
.venv/bin/axon pull Qwen/Qwen2.5-0.5B-Instruct safetensors --revision 7ae557604adf67be50417f59c2c2f167def9a775 --wait
```

```sh
.venv/bin/ruff check axon tests native scripts
.venv/bin/ruff format --check axon tests native scripts
.venv/bin/pytest -q -rs
cd web
npm ci
npx playwright install chromium --only-shell
npm run build
npm test
```

The Python tests isolate their writes under temporary homes. The browser suite starts a separate server on 127.0.0.1 port 18791 with an isolated home. `AXON_TEST_MODEL` can point to the Qwen2.5 0.5B Q4_K_M GGUF if it lives elsewhere. `AXON_TEST_HF_MODEL` can point to the corresponding BF16 model directory. Some integration tests skip if the optional runtime or fixtures are absent. Run with `-rs` to see why.

To reproduce one of the recorded runs, resolve its model ID with `axon models`, then use `axon run --model ID --preset refusal --trials 6 --max-kl 0.1 --sample-tokens 72 --wait`. Use `--preset preamble` for the BF16 and Qwen4 records. Download revisions and hardware matter. Numerical differences across systems can change the chosen trial.

## Scope of verification

Linux builds, CUDA execution, architectures outside this table, custom chat templates and third-party adapter consumers other than the two named runtimes have not been independently tested. Axon screens metadata before loading. Its allowlist is broader than this test matrix. The experimental Qwen4 route reads feed-forward activations and needs separate validation for other variants. Only text behavior was tested.
