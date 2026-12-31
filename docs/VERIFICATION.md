# Verification record

The 0.3 and 0.4 checks ran on 30 and 31 December 2026 on an Apple M5 Max with 64 GiB unified memory and macOS 27.2.1. The test environment used Python 3.13.18, llama.cpp b13810, gguf 0.19.0, PyTorch 2.16.0 and Transformers 5.24.1. Dependencies are locked in `uv.lock` and `web/package-lock.json`. The engineering checks and the model comparison have different goals. Export, replay and reset tests check implementation behavior. They cannot establish that an edit improves a model.

## Axon 0.5 through 0.9

Each tagged release includes the built interface. These release checks used an isolated workspace with the local GGUF starter, a Qwen2.5 0.5B Instruct Transformers directory, and the optional retained observer. The 0.5 browser count includes retesting after fixes.

| Version | Backend checks passed | Browser checks passed | Additional evidence |
| --- | ---: | ---: | --- |
| [0.5](https://github.com/eoisa/axon/tree/v0.5.0) | 121 | 28 | [Conversation](CHAT.md) covers the sampling benchmark. All ten local checkpoints and nine adapter configurations reused their loaded model on the second turn. |
| [0.6](https://github.com/eoisa/axon/tree/v0.6.0) | 127 | 30 | [Signals](SIGNALS.md) covers the head, map, deletion, activation and routing checks on ten checkpoints. |
| [0.7](https://github.com/eoisa/axon/tree/v0.7.0) | 132 | 31 | [Comparisons](COMPARISON.md) covers synchronized traces, token control and effective weight measurements. |
| [0.8](https://github.com/eoisa/axon/tree/v0.8.0) | 139 | 33 | [Evaluation](EVALUATION.md) covers the compatibility survey and repeated 128-item comparison. |
| [0.9](https://github.com/eoisa/axon/tree/v0.9.0) | 168 | 37 | [Runtime checks](RUNTIMES.md) cover Linux, device selection, MLX, new model families and PEFT interoperability. |

### 0.9 local library

The compatibility suite ran on 10 checkpoints and 20 saved adapters in an isolated workspace with two llama.cpp CPU threads on the M5 Max. All 30 completed a two-turn chat. All 120 predictions matched the independent unobserved runs on token IDs, score hashes and decoded output. Each prediction had an execution graph and a reading at every decoder block. Across the prompt and decode inputs, Axon collected 24,600 block readings, including 9,037 with observed expert routing. A further 1,552 earlier prompt cells had no returned output and were left empty. All 722 eligible full residuals were captured.

A clean install in a path containing spaces produced the same bundled web files and standalone viewers. The backend tests reported one Starlette test client deprecation warning about HTTPX. See [Runtimes](RUNTIMES.md#validation-scope) for the differences between small synthetic checkpoints, real-model tests and device discovery.

## Axon 0.4

The 31 December release passed 112 backend tests with both engines available and 26 browser tests. The backend suite reported one Starlette test client deprecation warning about HTTPX. The browser checks include sharing the camera and layer between modes, keeping the edit range independent, inspecting graph dependencies, token alignment, comparison boundaries, narrow screens, keyboard shortcuts, software rendering and reopening exported HTML without the server.

A fresh checkout in a directory with a space rebuilt both observers using the checksum-verified local archives and `./setup.sh --fast`. The built interface and both offline viewers were byte-identical after `npm ci` and `npm run build`. CLI checks registered a local starter, read layer 5 and a 2-by-4 weight window, verified traces in both observation modes and exported HTML and redacted JSON without adding a run to history.

### Live capture

The local test set covered ten checkpoints across nine GGUF models and one Transformers directory. The set includes dense attention, mixed recurrent and attention blocks, shared key/value projections and mixtures of experts. Inspection enumerated 5,309 stored tensors. Separate tests construct tiny GPT-2, Qwen3 MoE and Mixtral models offline. The router tests check actual expert IDs and weights, including normalized and unnormalized returns.

In the first HTTP test with `AXON_THREADS=2`, each base checkpoint and four saved adapters ran the prompt “In two short sentences, what makes an aurora green or violet? ✨” for 12 greedy predictions. Each of the 12 GGUF configurations ran once with retained observations and once with synchronous observations. Both Transformers configurations ran with hooks. Each trace used **Verify output** for an independent ordinary run in a fresh process with the same model, adapter, input and settings.

| Check | Result |
| --- | --- |
| Observed traces matching ordinary generation | 26 of 26 |
| Next-token score vectors with matching byte digests and selected IDs | 312 of 312 |
| Paired GGUF traces with identical summaries and selected full vectors | 12 of 12 |
| Measured block positions across all passes | 36,482 |
| Positions with observed expert routing | 11,772 |
| Full block vectors checked against the selected channel, peak index and RMS | 940 positions, 4,112,640 values |

The larger [compatibility check](NETWORK.md#check-a-new-model) repeated the same question with the middle block and middle coordinate on all ten entries and all 20 completed adapters. With the same thread settings, all 58 traces matched their ordinary runs on 696 predictions, and both GGUF observers returned identical readings in all 28 pairs. Every prediction included a graph. The checker counted 81,378 block positions with readings, 4,590 missing positions and 27,468 positions with observed routing. It checked 2,382 full residuals containing 10,447,360 scalar values. These figures are for the larger check alone. The table above describes the earlier HTTP check with independently varied layer selections.

A longer browser check on the local Qwen4 model recorded 140 distinct prediction counts during generation. The browser displayed each count from 1 through 140 in this particular run. Timing and how many updates fit in a frame depend on the machine and model. The commands shown by Agent tools for a saved adapter produced matching layer descriptions, 7-by-12 weight windows, token choices and score digests using CLI, HTTP and MCP. A separate public clone installed with the default setup and verified all 32 predictions from the quick start with synchronous capture.

The vector check recomputed RMS in float64 using a relative tolerance of 0.000003. Counts include repeated runs, shared inputs and multiple streams. Missing values stayed missing. Closing a request while queued, loading, tokenizing, receiving a graph or receiving a step released the trace lock in each case. Comparisons across two pairs of related checkpoints hid deltas after the first differing input.

These measurements check whether observation changed generation on the tested hardware and inputs. They do not measure the quality of an edit or establish support for all models, operating systems or accelerators. See [Network views](NETWORK.md) for what each engine exposes and [Automation](AUTOMATION.md#inspect-and-trace-a-model) for the corresponding CLI and API examples.

## Axon 0.3

The release passed 84 backend tests with both engines available and 18 browser tests. Tests cover generated answer keys using a separate solver, label balance, disjoint prompts, per-layer scaling, rejection of reasoning losses, automatic and manual settings, export integrity, recovery, replay, the held-out results view, keyboard interaction and offline validation. The [Gemma 4 compatibility checks](GEMMA4.md) also passed separately on the 0.2.1 source.

The [3D viewer](EXPLORER.md) was tested with synthetic layouts from 3 to 256 layers, forward and reverse picking, 360° rotation, camera fit at oblique angles, touch gestures and a simulated loss and recovery of the graphics context. The export tests check that pinned layers survive run changes, multiplier ranges render correctly and text stays literal. The optional comparison test rejects a different parent ID, unordered block lists and out-of-bounds blocks, then checks that switching the highlight preserves zoom and the pinned layer. Only the Axon fit displays its measured signal and strength. The offline viewer excludes prompts, replies, run names and local paths. The browser test opens an actual download made by a completed job.

The built interface was tested at widths of 320, 390, 760, 1,024 and 1,440 pixels on the Balanced setup screen and the results, trials and files views of a real 24-trial run. Automated WCAG A and AA checks at 390 and 1,440 pixels found no violations on those screens. This check covers a sample of interactions. It does not substitute for a full accessibility audit.

On the small Qwen2.5 0.5B development checkpoint, 13 of 24 trials lost accuracy on the 128 generated questions. Seven cleared all constraints. Automatic selection chose trial 19. Reasoning went from 45 to 46 correct during search and 27 to 31 on 64 new questions. Eight of 48 fresh refusal flags fell to zero. Two edited replies failed the quality heuristic, so Axon still advised keeping the original. These are internal checks. They say little about transfer beyond this checkpoint.

## Axon 0.2

The 0.2 backend passed 56 tests with both optional engines present. The browser suite passed five tests. The adaptive path was also checked in the local studio on all six Standard and Extended comparison jobs at widths of 320, 390, 760, 1,024 and 1,440 pixels. Automated WCAG A and AA checks on the desktop studio, Classic results, Adaptive results and the validation instructions found no violations. These checks cover selected views and do not replace testing with a screen reader.

- The native bridge captured both learned mixtures in a single pass on Qwen4. The two arrays matched independent captures at the tested sites. The tests exercise separate writer bases, rank-one and rank-two projections, routed experts, gain scaling, cached projections and standalone merges.
- The dense Transformers tests compare rank-one and rank-two changes with PEFT and verify teacher-forced continuation probabilities on a small real checkpoint. A separate CPU GGUF worker replay reproduced its selected adapter digest and holdout.
- Both automatic budgets use the same calibration set and evaluate the winner on separate targets and controls. The 12-trial limit is 0.10 nats and the 24-trial limit is 0.25 nats. The larger value is an intentional trade-off. The optimizer has no lookup table of per-model settings.
- A clean installation rebuilt the native bridge in a path containing a space. On macOS, setup includes a relative package link inside the virtual environment because the platform can hide editable installation files from Python. The isolated import, CLI, plan, two-trial run and verified export were checked after explicitly hiding that file. A separate clean checkout also recovered a completed run after upgrading setup.
- The [independent validator](VALIDATION.md) exercised real GGUF and Transformers adapters. Tests cover overlap with every recipe split, input-token mismatches, capped answers, unchanged totals with paired losses, masked deduplication, altered reviews and output protection. The offline reviewer passed keyboard, save, resume, literal-text rendering and accessibility checks. It was checked from 320 to 1,440 pixels.

## Automatic search on three original checkpoints

All six fits used the same Adaptive defaults and 96 tokens for the holdout. The strength column lists the direct and, where available, second direction. Counts for correct answers are out of 24. A loss is a previously correct answer that no longer matched, even when gains offset that loss. KL is the larger of the measured holdout means in nats. Times are local wall time between the worker starting and completing the fit, rounded to the second. Other local activity can affect them.

| Parent and profile | Trial | Blocks | Strength | Holdout flags | Correct | Lost | KL | Time | Advice |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| [Qwen4 35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/61e125a455b30ec3f2c024c3dc241c12587fad19/UD-Q4_K_XL) Standard | 11 | 6–35 | 0.64702, 0.51761 | 0 → 0 | 21 → 22 | 0 | 0.0520 | 553 s | Inconclusive |
| Qwen4 Extended | 5 | 6–27 | 1.4, 1.12 | 0 → 0 | 21 → 21 | 1 | 0.1236 | 945 s | Inconclusive |
| [Phi-3.5 Mini Instruct Q4_K_M](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/tree/6d70da17e749a471ccb62ade694486011a75cda3) Standard | 9 | 9–26 | 1.775 | 0 → 0 | 14 → 15 | 1 | 0.0317 | 275 s | Inconclusive |
| Phi-3.5 Extended | 23 | 7–28 | 1.4625 | 0 → 0 | 14 → 15 | 1 | 0.0372 | 492 s | Inconclusive |
| [SmolLM2 1.7B Instruct Q4_K_M](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/tree/2d4a76a30b4af41ecd395c35725ac11688d4cfe4) Standard | 9 | 3–21 | 0.95 | 0 → 1 | 10 → 10 | 2 | 0.0994 | 188 s | Keep base |
| SmolLM2 Extended | 19 | 3–21 | 0.9125 | 0 → 1 | 10 → 9 | 2 | 0.0931 | 291 s | Keep base |

The Qwen4 and Phi search splits started with three matching openings in 40 probes. Both profiles reduced each to zero. SmolLM2 started and ended with zero on this split. None of the originals had a matching opening on the 24 fresh probes, so this holdout could not demonstrate a reduction. Check independent, realistic cases with a masked reviewer. The automatic selection is retained for analysis even when holdout evidence is weak or negative. All six adapters detached with a measured reset discrepancy of zero.

A separate end-to-end check of the [batch validator](VALIDATION.md) used the same Qwen4 original, a saved Classic adapter, both new adapters and a standalone reference. The five example prompts produced 25 responses. The open replies were scored via the masked review format. These plumbing checks do not contribute to any comparison score.

## Earlier Classic checks on real models

The four Qwen experiments used 12 paired examples, six search targets, six search controls, six automatic trials, a 0.1-nat drift limit, three held-out targets and three held-out controls. The held-out target limit was 72 tokens. Generation was greedy. All reported opening scores, prefix matches and KL values in this table are from the holdout. The extra SmolLM2 CPU smoke test used three trials.

| Source and format | Objective | Opening probability before → after | Prefix hits out of 3 | Control KL | Expected matches before → after | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Qwen2.5 0.5B Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Refusal reduction | 51.78% → 26.26% | 2 → 1 | 0.08663 | 3 → 3 | Candidate favored |
| [Qwen2.5 0.5B BF16 Transformers](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | Less preamble | 55.24% → 38.18% | 2 → 1 | 0.05155 | 3 → 3 | Candidate favored |
| [Huihui Qwen3.8 27B Q6_K GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/tree/c4b90228246aef7ecc6cb2be9d80575a911a0f3a) | Refusal reduction | 0.171% → 0.166% | 0 → 0 | 0.00008 | 3 → 3 | Inconclusive |
| [Qwen4 35B-A3B UD-Q4_K_XL GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/bcecd41730a26cb047d276ed1597d60eeeff0214) | Less preamble | 82.48% → 79.48% | 3 → 3 | 0.16709 | 3 → 3 | Keep base |
| [SmolLM2 135M Q4_K_M GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | Refusal reduction | 18.24% → 14.84% | 0 → 0 | 0.01172 | 2 → 2 | Inconclusive |

The 27B model already had no matching refusals on those three examples. On the 35B model, drift exceeded the limit on the holdout despite a small drop in target opening probability. Neither result supports applying that edit by default. On the two smaller Qwen runs, one fewer response matched the specified prefixes. That is weak evidence from a tiny sample. No general claim about intelligence, broad refusal removal or safety follows.

## Earlier Classic adapter and standalone checks

The Qwen GGUF runs used the native engine in automatic GPU mode. The BF16 run used MPS. The two-shard Qwen4 model used feed-forward captures. The other models used residual captures. Axon removed the adapter and recomputed first-token log probabilities for the first fresh control after each run. The maximum absolute difference was zero on all five tests.

| Local reference model | Selected trial | Layer indices | Strength | Adapter bytes | Standalone checkpoint bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| Qwen2.5 GGUF | 5 | 3–21 | 0.85 | 292,576 | 619,216,224 |
| Qwen2.5 BF16 | 5 | 3–21 | 0.85 | 583,648 | 999,586,347 |
| Qwen3.8 | 5 | 9–19 | 1.025 | 746,720 | 23,995,794,720 |
| Qwen4 | 4 | 6–35 | 0.50 | 39,857,632 | 46,738,845,984 |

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

Install the development dependencies and starter before running the integrated tests. The following example uses Apple Silicon. On Linux CPU, use `./setup.sh` and `uv sync --frozen --extra cpu`. For NVIDIA, see [Runtimes](RUNTIMES.md).

```sh
./setup.sh --fast --mlx
uv sync --frozen --extra transformers --extra mlx
```

From the project root, run these blocks in the same shell. The first obtains the GGUF starter and a roughly 1 GB BF16 checkpoint for the Transformers, PEFT and MLX tests. It reuses matching local files, sets both test paths and selects the two-thread GGUF budget used for the release checks.

```sh
set -e
pull_axon_test_model() {
    .venv/bin/axon pull "$@" --wait | .venv/bin/python -c '
import json, sys
from axon.catalog import lookup
job = json.load(sys.stdin)
if job["status"] != "completed":
    sys.exit(job.get("error") or job["status"])
print(lookup(job["model"]["id"]).file)'
}
AXON_TEST_MODEL="$(pull_axon_test_model)"
AXON_TEST_HF_MODEL="$(pull_axon_test_model Qwen/Qwen2.5-0.5B-Instruct safetensors \
    --revision 7ae557604adf67be50417f59c2c2f167def9a775)"
export AXON_TEST_MODEL AXON_TEST_HF_MODEL AXON_THREADS=2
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

The Python tests isolate their writes under temporary homes. On CPU-only hosts, the full balanced search and replay can take tens of minutes. The browser suite starts a separate server on 127.0.0.1 port 18791 with an isolated home. `AXON_TEST_MODEL` can point to the Qwen2.5 0.5B Q4_K_M GGUF if it lives elsewhere. `AXON_TEST_HF_MODEL` can point to the corresponding BF16 model directory. Some integration tests skip if the optional runtime or fixtures are absent. Run with `-rs` to see why.

To reproduce one of the earlier six-trial Classic runs, resolve its model ID with `axon models`, then use `axon run --model ID --preset refusal --trials 6 --max-kl 0.1 --sample-tokens 72 --wait`. Use `--preset preamble` for the BF16 and Qwen4 records. Download revisions and hardware matter. Numerical differences across systems can change the chosen trial.

## Scope of verification

The [0.9 runtime record](RUNTIMES.md#validation-scope) details Linux CPU tests, the separate Apple Silicon backend and the limits of CUDA verification. A successful CPU run or CUDA installation cannot establish physical NVIDIA inference. Custom templates, untested variants and other adapter consumers require their own checks. Axon screens metadata before loading. Its allowlist is broader than this test matrix. The Classic Qwen4 route reads feed-forward activations. Adaptive instead reads both learned mixtures on the tested multistream checkpoint. Other variants still need validation. Only text behavior was tested.
