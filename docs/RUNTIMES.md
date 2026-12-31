# Runtimes and device checks

Choose the model first. **Auto** uses llama.cpp for GGUF and PyTorch for Transformers directories. It can use CPU when acceleration is unavailable. Select **CPU**, **CUDA** or **MLX** to request a specific path. Axon reports the device on the trace, chat turn, evaluation or experiment. Changing the device reloads the chat model on the next send. The conversation remains in your client.

## Install from a checkout

Use a POSIX system with Python 3.12 or 3.13, uv, curl and a C++17 compiler. Install compiler tools first. On Ubuntu the packages include `build-essential`, `curl`, `ca-certificates` and `libgomp1`. Run setup with Studio and workers stopped. Setup synchronizes the environment to the options in this invocation. Include the optional flags again when upgrading.

| Target | Command | What it installs |
| --- | --- | --- |
| Apple Silicon | `./setup.sh` | llama.cpp with Metal, synchronous observer and PyTorch with MPS |
| Apple Silicon with MLX | `./setup.sh --mlx --fast` | Also installs MLX and MLX-LM, builds the optional retained observer for GGUF |
| Linux x86-64 or ARM64, CPU | `./setup.sh` | Dynamically selected llama.cpp CPU backend and CPU-only PyTorch |
| Linux x86-64 or ARM64, NVIDIA | `./setup.sh --cuda 13.5` | CUDA llama.cpp plugin and libraries, plus the default Linux PyTorch build |
| Linux x86-64, alternate GGUF bundle | `./setup.sh --cuda 12.8 --gguf-only` | CUDA 12.8 llama.cpp with GGUF support only |
| GGUF only | `./setup.sh --gguf-only` | Studio, CLI, MCP and the pinned native engine |
| Transformers only | `AXON_SKIP_NATIVE=1 ./setup.sh` | Default Python environment, skipping the native build |

The CUDA version flag selects the **llama.cpp bundle**. PyTorch uses the separate libraries in its locked wheel dependencies. The Linux GPU wheel tested here reported CUDA 13.2. Do not assume a machine that runs the 12.8 GGUF plugin will run that PyTorch build. Use `--gguf-only` for a smaller installation, or check each engine independently. The operating system supplies the NVIDIA driver and device access. In a container, make the GPU and driver libraries visible inside the container.

The native installer checks SHA-256 digests for the release archive, headers and optional CUDA libraries before extracting them. It builds in a temporary directory, checks CPU backend loading and required observer symbols, then replaces the runtime. Switching to a CPU installation removes the old CUDA plugin. The cached archives are kept in `.runtime`. Use the same options on a repeat installation to reuse the downloads.

## Verify the device

In **Workspace details and help → Runtime health**, choose **Check devices**. A check runs a small matrix multiplication directly on the selected backend in a separate process. It releases an idle chat. When a job owns compute, retry after that job finishes. These checks do not read model weights or create experiment records.

![Runtime health with five successful matrix checks on Apple Silicon](devices.png)

```sh
AXON=.venv/bin/axon
"$AXON" doctor
"$AXON" doctor --probe
"$AXON" doctor --require cpu
```

`doctor` alone reports installed components, native device discovery and paths. `--probe` adds a `probe.checks` array with IDs, versions, status and a short reason. The statuses are `passed`, `failed` and `unavailable`. The last two can coexist with a passing device. `--require` also runs the probes and exits 3 when the requested device has no passing check. Without a requirement, at least one check must pass for `--probe` to succeed.

| Requirement | Accepted passing check |
| --- | --- |
| `cpu` | `gguf-cpu` or `torch-cpu` |
| `metal` | `gguf-metal`, `torch-mps` or `mlx` |
| `cuda` | `gguf-cuda` or `torch-cuda` |
| A specific check ID | Only that check |

Agents can call `runtime_check(require="mlx")` over MCP and inspect `satisfied`. Local HTTP clients can request all checks with `POST /api/v1/runtimes/check`, header `X-Axon: 1` and an empty JSON object. The HTTP response is the probe object. `GET /api/v1/info` includes `system.mlx`, `system.mlx_families`, `system.gguf_cpu`, `system.gguf_cuda` and `system.torch_cuda` for discovery. Studio checks CUDA support separately for GGUF and Transformers. When you select several sources, each must support the requested device. Restart Studio after changing drivers, installed backends or visible GPUs.

## Check a checkpoint

Choose **Evaluate → Compatibility**, add the model and any adapter, select the device, then start the evaluation. The [compatibility suite](EVALUATION.md) checks model loading, observed block outputs, the execution graph, a full residual sample, a reference forward and two chat turns. It saves results in the local workspace. The same device setting works in **Trace settings**, **Chat settings** and the editor’s advanced settings.

For a Linux GPU host with a local GGUF, set `MODEL` to the ID reported by `axon models`. This check stops on a missing GPU or a failing model. For a Transformers directory, replace `gguf-cuda` with `torch-cuda`. To test MLX on Apple Silicon, use `mlx` in both places.

```sh
set -e
AXON=.venv/bin/axon
"$AXON" doctor --require gguf-cuda
"$AXON" evaluate --source "$MODEL" --device cuda --suite compatibility --check
"$AXON" trace --model "$MODEL" --device cuda --tokens 8 --heads --focus-layer 1 \
  --verify --prompt "Name one city by the sea."
```

An explicit CUDA request requires a visible NVIDIA backend. llama.cpp receives only CUDA devices for offload and requests all layers. Individual operations can still execute on the CPU. PyTorch requires a CUDA build and an available device. An unsupported request fails explicitly. **Auto** remains the portable choice. GPU memory, model architecture, checkpoint precision and context length still affect whether the model fits.

## MLX on Apple Silicon

Use a local unquantized Transformers directory with the original tokenizer and model safetensors. MLX-LM loads local tensors, and the same Transformers tokenizer supplies the prompt IDs. Axon keeps remote model code disabled. Converted MLX quantizations, custom implementations, mixtures of experts and multimodal inputs are outside this path. GGUF continues to use llama.cpp.

The dense decoder families exercised here are `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3_text`, `phi3`, `granite`, `olmo2` and `smollm3`. Gemma 3 Text needs a regular schedule of local and full attention blocks. A compatible stack, model configuration and chat template are still necessary for editing. Quantized or nested configurations can be available for inspection only.

MLX supports chat, traces, [signals](SIGNALS.md), [controlled comparisons](COMPARISON.md), evaluation and editing. The execution view records actual decoder block returns and direct tensor identity edges. Fused kernel internals remain opaque. The attention map comes from a second prefix replay with explicit softmax in the selected block. **Verify output** checks the original trace against ordinary inference in the same backend. Compare across devices with a pinned token path when possible.

MLX writes Axon’s PEFT adapter format, with scale included in the exported factors. It applies the factors at the selected output projections in memory. Detaching restores the original modules. Building a standalone model creates a separate copy and tests it after reloading. Original weights remain read-only.

## Validation scope

On an Apple M5 Max, the hardware probes passed for llama.cpp CPU and Metal, PyTorch CPU and MPS, and MLX Metal. A clean checkout in a path containing a space installed both observers and MLX. Qwen2.5 0.5B Instruct ran through a three-candidate MLX edit, PEFT export and standalone merge. All nine combinations of the base, adapter and merged checkpoint with MLX, MPS and CPU passed compatibility checks. A chat with over 7,000 input tokens in an 8,192-token context returned identical token IDs and score hashes in all three sampling modes.

The 11 MLX family tests use small randomly initialized models. They check observer agreement, causal attention alignment, activation capture, two-direction adapter application, removal and interchange with PyTorch. The four newly editable Transformers families also ran on CPU. Metal and CPU kernels can round differently. For the tiny fixtures, the first-token choice matched and the relative L2 distance of the score vectors stayed below 1% before and after the edit. These tests cover the specified configurations and prompts.

Linux tests used Ubuntu 24.04 on ARM64 in a VM and x86-64 through Rosetta for Linux. Both ran the GGUF starter and a local Transformers Qwen2.5 checkpoint on CPU. The 12.8 x86-64 and 13.5 x86-64 and ARM64 native bundles installed with matching CUDA libraries. The driverless environments correctly reported unavailable CUDA, rejected explicit CUDA inference and passed automatic CPU fallback. **Physical NVIDIA GPU inference remains unverified.** Run the device and checkpoint checks above on the target hardware before relying on GPU execution.

### Moving a GGUF adapter between systems

A balanced search on Linux ARM64 produced a 292,576-byte GGUF adapter for the Qwen2.5 0.5B Instruct Q4_K_M starter. The same checkpoint and adapter files were verified by digest on Linux ARM64, translated Linux x86-64, macOS CPU and macOS with Metal. The test applied the exported file directly through Axon’s llama.cpp engine. It did not transfer run history.

The prompt was “What color do maple leaves turn in autumn?” Each engine scored the first eight tokens of “Maple leaves often turn red, orange or yellow in autumn.” at matched prefixes. Applying the adapter changed every score vector. Removing it exactly restored the baseline on each device, and reapplying it exactly reproduced that device’s edited vectors. All four paths agreed on the top choice at all eight positions both before and after the edit. The score vectors differed between devices, with relative L2 distances of 1.77% to 3.95% against the Mac CPU result. This checks interchange on one example.

### Checks on additional pretrained models

Three public safetensors checkpoints were downloaded with Axon, pinned to the linked revisions and tested without custom model code. PyTorch on MPS generated a six-step reference for the prompt “A red maple turns orange in the fall. What color was it before?” MLX followed those input tokens. Agreement counts the natural first choice at each matched input, before applying the reference token.

| Checkpoint | Decoder blocks | Attention heads at block 3 | Readings per engine | Top choices agreed |
| --- | ---: | ---: | ---: | ---: |
| [OLMo 2 0425 1B Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e) | 16 | 16 | 496 | 6 / 6 |
| [Granite 3.3 2B Instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0) | 40 | 32 | 3,200 | 6 / 6 |
| [SmolLM3 3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/fcdab600285a1a9288ed2b08a38e2499bb9cca79) | 36 | 16 | 3,168 | 6 / 6 |

Each engine matched its own ordinary run on every token ID and full score digest. Each returned an execution graph, head outputs, a full residual at block 3 and three deletion measurements. Both engines also passed the two-turn chat check. The separate attention replays returned normalized causal maps. All six replays agreed on the final token with their corresponding traces, while their score hashes differed. See [Signals](SIGNALS.md) for how to interpret these measurements.

A separate adapter check used the same two residual directions in the output projections of block 3. MLX wrote the adapter. MLX, PyTorch MPS and PyTorch CPU each applied it, produced changed scores and restored the exact original scores after removal. Across the three models, the first-token score vectors on MLX differed from the PyTorch versions by 0.67% to 2.62% in relative L2 distance before or after this edit. The winning token matched in all 12 comparisons. This is a portability check on a single prompt.

Finally, Axon ran a two-candidate adaptive search per checkpoint on MLX with two examples per category and a 12-token sample budget. Each export passed its manifest checks and the source fingerprints stayed unchanged. The resulting adapters passed all six compatibility checks across MLX and PyTorch MPS, including two chat turns and four independently verified predictions per combination. The reduced search checks export and runtime compatibility. It is too small to measure edit quality.

To repeat a base check, choose a linked revision, set `REPO` to the owner and repository, and set `REVISION` to the full 40-character commit. The first command downloads the model. Use the resulting local model ID for `MODEL`.

```sh
.venv/bin/axon pull "$REPO" safetensors --revision "$REVISION" --wait
.venv/bin/axon models
PROMPT='A red maple turns orange in the fall. What color was it before?'
.venv/bin/axon trace --model "$MODEL" --device auto --tokens 6 --heads \
  --focus-layer 3 --attention-layer 3 --attribute 3 --verify \
  --prompt "$PROMPT" \
  --save reference.json
.venv/bin/axon trace --model "$MODEL" --device mlx --follow reference.json \
  --prompt "$PROMPT" --heads --focus-layer 3 --attention-layer 3 --attribute 3 --verify
```

The local replay includes decodable token IDs. Keep it private if your input is sensitive.
