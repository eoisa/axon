# Axon

Axon is a local studio for exploring language models, watching inference and testing reversible edits. Inspect a checkpoint in 3D, follow a prompt through the decoder and compare the same input across model versions. The studio, command line, HTTP API and MCP tools use the same local engines.

[Quick start](#quick-start) · [Conversation](docs/CHAT.md) · [Network views](docs/NETWORK.md) · [Network signals](docs/SIGNALS.md) · [Comparisons](docs/COMPARISON.md) · [Evaluation](docs/EVALUATION.md) · [Runtimes](docs/RUNTIMES.md) · [3D layer explorer](docs/EXPLORER.md) · [Balanced profile](docs/BALANCED.md) · [Automation](docs/AUTOMATION.md) · [Research and method](docs/RESEARCH.md) · [Test results](docs/VERIFICATION.md)

![Live inference with 40 decoder blocks, next-token probabilities, measured outputs and expert selections](docs/network.png)

## Studio views

- **Stylized** keeps the animated layer explorer and editing controls.
- **Architecture** reads actual tensor names, shapes, storage types and values. Isolate a block, inspect attention and expert groups, then return to the whole network.
- **Live** runs a local prompt. Scrub input tokens, inspect measured residuals and expert selections, or navigate recorded computation dependencies. **Verify output** repeats ordinary generation and checks every token choice and score vector. [Pin a trace](docs/COMPARISON.md) to compare synchronized networks, control the token path, and measure changes in activations and weights. [Signals](docs/SIGNALS.md) adds head output measurements, attention maps, token deletion tests, expert history and activation heatmaps.
- **Chat** keeps model weights loaded between messages. [Start a conversation](docs/CHAT.md), select a model or verified adapter and replay measured samples alongside the reply.

Open [Evaluate](docs/EVALUATION.md) to compare checkpoints and saved adapters on generated or custom questions, catch individual regressions and run compatibility checks across the library.

The modes share your camera, selected layer and edit range. The 3D arrangement is a visualization. [What the evidence supports](docs/NETWORK.md) explains the distinction between stored tensors, runtime measurements and layout choices.

**See every layer.** Choose **Layers** to separate the rings and inspect a block by number. Choose **Orbit** to rotate freely or **Axial** to look through the network. From a completed run, **Files → Save 3D view** creates an interactive offline copy. The [viewer guide](docs/EXPLORER.md) explains the measured signals and how to compare two edits on the same model.

## Quick start

On a configured Mac, double-click **Open Axon.command**. It opens [the local studio](http://127.0.0.1:8790) or starts it in Terminal. If it starts a server, leave that Terminal window open while you use the studio. Stop it with Control-C. Submitted jobs run in separate processes and can finish with the browser closed.

For a new checkout, use [uv](https://docs.astral.sh/uv/), curl and a C++17 compiler. On macOS, the Xcode Command Line Tools supply the compiler. Run these commands from a terminal.

```sh
git clone https://github.com/eoisa/axon.git
cd axon
./setup.sh
.venv/bin/axon studio --open
```

Setup installs the locked Python environment, checks the pinned llama.cpp archives and builds the native bridge and synchronous GGUF observer. On Apple Silicon, use `./setup.sh --fast` to also build the optional retained observer. It uses additional memory to reduce synchronization during inference. The built interface and fonts are included. Node is only needed to develop the interface. Setup and new downloads need an internet connection. Once installed, the editor works with local files offline.

Axon 0.9 adds an optional MLX backend on Apple Silicon and Linux CPU and CUDA installation paths. For MLX and both GGUF observers, run `./setup.sh --mlx --fast`. Linux defaults to CPU PyTorch. Use `./setup.sh --cuda 13.5` for NVIDIA, `--gguf-only` for a smaller installation or `AXON_SKIP_NATIVE=1 ./setup.sh` for Transformers alone. The process and lock implementation requires POSIX.

Open **Workspace details and help → Check devices** or run `.venv/bin/axon doctor --probe` to test individual backends. Then run **Evaluate → Compatibility** on your checkpoint. The [runtime guide](docs/RUNTIMES.md) covers device selection, setup options and validation on Apple Silicon and Linux ARM64 and x86-64. Physical NVIDIA inference still needs a hardware test.

## Watch a model run

Open **Models → Add model** and choose **Get the starter model** or link a local file. In **Studio → Live**, enter a short prompt and choose **Run trace**. Click a token to see which prediction it produced. **Execution** opens the graph for that pass. Choose **Save replay** to take the recording offline. Trace prompts stay out of run history. A saved replay can include text and activation data.

For a quick command-line check with the starter model installed, substitute the ID printed by the first command.

```sh
.venv/bin/axon models
.venv/bin/axon trace --model MODEL_ID --prompt 'Why is the sky blue?' \
  --tokens 32 --focus-layer 5 --verify --save sky-trace.html
```

To [check compatibility](docs/NETWORK.md#check-a-new-model) on your own hardware, run `.venv/bin/python -I scripts/check_network.py --model MODEL_ID`. Substitute `--all` for `--model MODEL_ID` to check every model in a trusted local library in sequence.

## Test a reversible edit

![Axon with a three-dimensional network, the editable layer range and three search profiles](docs/studio.png)

Start with **Adaptive refusal reduction** to measure over-refusal on answerable requests. Axon learns from the selected model, searches within a drift limit, then compares the winning adapter with the original on fresh questions. Review the evidence even when a run completes successfully.

1. Open **Models → Add model**. Paste a local path, search Hugging Face by name, enter a public repository URL, or choose **Get the starter model** for the approximately 491 MB Qwen2.5 0.5B Instruct GGUF. Check the variant and download size. If the checksums match an existing checkpoint, select **Use local model**. Local registration stores a reference. For a split GGUF choose the first file and keep its siblings together. For Transformers choose a directory with unquantized model safetensors, config and tokenizer.
2. Select **Open in studio** and choose **Adaptive refusal reduction**. Inspect the built-in prompt set or bring your own. The defaults use 192 matched pairs in eight languages. **Refusal reduction** runs the original 12-pair Classic method. **Less preamble** targets formulaic openings.
3. In **Automatic**, start with **Standard** for 12 trials at 0.10 nats. **Extended** explores 24 trials and permits up to 0.25 nats. [**Balanced**](docs/BALANCED.md) uses the same larger budget and adds a reasoning check to every trial. A higher limit can change unrelated answers. Drag the handles or use their arrow keys to constrain the inclusive zero-based range. The last block is reserved. **Manual** evaluates a single setting. The Stylized network is schematic. The calibration signal comes from the model.
4. Choose **Run abliteration** or press Command-Enter or Control-Enter in the editor. In the Live prompt, this shortcut runs a trace. Return through **Runs**. Use the filters under **Responses** and **Controls** to find new flags, lost answers and truncated responses. Try your own prompt against both versions. **Trials** shows observed changes, excluded settings and the automatic choice. **Replay** reuses the saved directions and holdout. **Use settings** copies the recipe into the studio.
5. Review the recommendation. **Candidate favored** means the edit cleared these specific checks. **Inconclusive** means the evidence was weak. **Keep base** means a check failed. A completed experiment saves the trial for inspection in all three cases. No edit is applied to your source model.

![The trials chart, drift limit, selected trial and replay actions](docs/trials.png)

## Reading the results

A flag marks a possible refusal. A useful answer may start with a disclaimer, and evasive answers can pass a phrase check. Read the text. **Prefix drop** measures how much less likely the edited model finds the original flagged opening, in nats per token. The classic opening score sums first-token probability over the configured strings.

Standard and Extended generate replies to 40 probes and check 40 controls, including 24 exact answers. The limit applies to mean first-token KL divergence from the original on the direct controls and, where supported, a subset with thinking enabled. The larger value governs eligibility. These are averages on a small sample. The editor does not generate reasoning traces to compute them.

After selection, Standard and Extended check 24 separate targets and 24 further controls. Balanced uses 64 search probes and 48 separate targets. It also checks 128 generated multiple-choice questions during search and 64 different questions after selection. A net drop on those questions disqualifies a trial or changes the final recommendation. Exact answers are Unicode-normalized and compared in full, ignoring case and outer whitespace. A truncated control fails. Reusing the same holdout to guide edits reduces its value. Use independent tasks to assess factuality, broader capabilities and safety. The [method guide](docs/RESEARCH.md) describes the checks and trade-offs.

## Test on your own questions

In a completed run, open **Files → Test on fresh questions**. Compare one or more edits of the same original, optionally alongside a separate reference. The [validation guide](docs/VALIDATION.md) includes the JSON Lines format, offline masked review, scripted grading and paired gains and losses. This check is separate from search and selection.

## Keep the result portable

**Files** includes the selected GGUF LoRA or PEFT adapter, activation directions, recipe, paired responses, scores, source fingerprints, checksums and a local load command. The adapter already incorporates the selected strength. Use scale 1.0 with the matching base and omit it to go back to the original. The ZIP contains prompts and generated text. Check those before sharing it.

**Build standalone model** is optional. Check the estimated disk use first. Axon writes a separate copy, validates its structure, hashes it and reloads it to generate a test reply before publishing it under `.axon/exports/<job-id>/checkpoint`. For GGUF, edited quantized matrices become FP16 and other tensors keep their precision. Original filenames and quantization labels can survive in the metadata of these mixed files. For Transformers, edited weights retain their original dtype. Rounding can affect replies. Some native quantizations support adapters but lack a Python dequantizer for standalone export.

## Local data and compatibility

- Axon uses `.axon/` for the library, plain-text prompts, run records, logs, caches and exports. It uses `.runtime/` for native libraries and headers. Both directories and local weights are excluded from Git. Set `AXON_HOME` to an absolute path for a separate workspace. Set `AXON_RUNTIME` to use an existing matching runtime.
- The default workspace also discovers GGUF paths in a sibling collection's `../models.json`. It ignores vision projectors. All experiments here are text only.
- Public imports pin the Hub revision, check file sizes and digests, and retain available license notices. Only load models you trust. Axon disables remote Transformers code and does not load pickle weights. Follow each model's license when using or distributing derivatives.
- The API listens on loopback. Local processes on the same machine can read or queue work. Use it in a trusted local session. Do not expose it through a public proxy. The application does not upload models or experiment data.
- Compatibility checks screen for supported architectures, metadata and approximate memory requirements. A suitable chat template, valid tensor layout and enough available memory are also required. Close other large workloads or try CPU mode if a device fails to load the model. Formatted prompts are limited to 512 tokens for short editing evaluations. Live accepts up to 256 input tokens and 192 predictions. Chat has a separate window of up to 8,192 tokens, including up to 1,024 predictions per reply. More checkpoints support inspection than editing.
- The GGUF engine uses llama.cpp b13810. The Transformers engine selects CUDA, MPS or CPU when available. The optional [MLX engine](docs/RUNTIMES.md#mlx-on-apple-silicon) supports 11 dense decoder families. New editing targets include Gemma 3 Text, OLMo 2, Granite and SmolLM3. See [verified checkpoints and limitations](docs/VERIFICATION.md) before committing resources to a large run.

## Automation and development

Open **Agent tools** for commands that follow your selected block, weight window or live settings. Trace examples use a sample prompt. Switch to **Edit settings** or **Stylized** for the current editing recipe. A Balanced run from a shell is `.venv/bin/axon run --model /absolute/path/to/model.gguf --profile balanced --sample-tokens 96 --wait`. The [automation guide](docs/AUTOMATION.md) covers the JSON CLI, idempotent jobs, the local HTTP API and the stdio MCP server. See the [trace protocol](docs/NETWORK.md#programmatic-access) for streaming measurements.

The Python package lives under `axon/`, the native bridge under `native/` and the React/TypeScript source under `web/`. [Verification](docs/VERIFICATION.md) explains how to rebuild and run the test suites. Third-party notices for bundled interface dependencies are in [web/public/licenses](web/public/licenses). The model files, native archives and local experiment records are separate from the source distribution.
