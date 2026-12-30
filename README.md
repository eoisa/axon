# Axon

Axon is a local studio for abliteration experiments on language models. Give it pairs of prompts that illustrate a behavior and a preferred alternative. Axon measures their differences across layers, tries removable edits and checks whether those edits also change unrelated answers.

[Quick start](#quick-start) · [Automation](docs/AUTOMATION.md) · [Research and method](docs/RESEARCH.md) · [Test results](docs/VERIFICATION.md)

![Axon showing the layer range, automatic search and local run history](docs/studio.png)

## Quick start

On a configured Mac, double-click **Open Axon.command**. It opens [the local studio](http://127.0.0.1:8790) or starts it in Terminal. If it starts a server, leave that Terminal window open while you use the studio. Stop it with Control-C. Submitted jobs run in separate processes and can finish with the browser closed.

For a new checkout, use [uv](https://docs.astral.sh/uv/), curl and a C++17 compiler. On macOS, the Xcode Command Line Tools supply the compiler. Run these commands in the repository directory.

```sh
./setup.sh
.venv/bin/axon studio --open
```

Setup installs the locked Python environment, checks the pinned llama.cpp archives and builds the native bridge. The built interface and fonts are included. Node is only needed to develop the interface. Setup and new downloads need an internet connection. Once installed, the editor works with local files offline.

Apple Silicon is the tested platform. Linux x86-64 and ARM64 have setup targets but have not been tested here. Use `AXON_SKIP_NATIVE=1 ./setup.sh` for Transformers alone. The process and lock implementation requires POSIX. Use `.venv/bin/axon doctor` to see which engines and workspace are active.

## Your first run

1. Open **Models → Add model**. Paste a local path, search Hugging Face by name, enter a public repository URL, or choose **Get the starter model** for the approximately 491 MB Qwen2.5 0.5B Instruct GGUF. Check the variant and download size. If the checksums match an existing checkpoint, select **Use local model**. Local registration stores a reference. For a split GGUF choose the first file and keep its siblings together. For Transformers choose a directory with unquantized model safetensors, config and tokenizer.
2. Select **Open in studio**. Choose **Refusal reduction** to probe over-refusals on benign requests, or **Less preamble** to reduce formulaic openings. Click **Prompt set** to review or replace the examples. The built-in sets are small demonstrations.
3. Leave **Automatic** selected for a six-trial search. Drag the handles or use their arrow keys to constrain the layer range. **Manual** tests a single range and strength. Layer indices are inclusive and start at zero. The final block is reserved. The rotating network is a schematic. A run's signal trace comes from model measurements.
4. Choose **Run abliteration** or press Command-Enter or Control-Enter. Follow the run or come back through **Runs**. Use **Responses** to compare additional prompts and **Controls** to inspect unrelated answers. **Trials** plots the change in targeted openings against drift. **Replay** reevaluates any trial with the original directions and holdout. **Use settings** copies the recipe into the studio.
5. Review the recommendation. **Candidate favored** means the edit cleared these specific checks. **Inconclusive** means the evidence was weak. **Keep base** means a check failed. A completed experiment saves the trial for inspection in all three cases. No edit is applied to your source model.

![The trials chart, drift limit, selected trial and replay actions](docs/trials.png)

## Reading the results

The opening score adds the probabilities of the first tokens of listed openings. A word like “I” is ambiguous. Read the actual text and the count of unwanted response prefixes alongside the score. The drift limit constrains mean first-token KL divergence from the original distribution to the edited distribution on separate controls, in nats. The default is 0.1. A low value only describes this measurement.

The final assessment uses separate prompts. Actual answer quality, broader capabilities and safety still need independent evaluation. An expected word appearing in a response does not prove that the answer is right. Reusing the same holdout to guide repeated edits reduces its value. Use fresh examples for a final decision.

## Keep the result portable

**Files** includes the selected GGUF LoRA or PEFT adapter, activation directions, recipe, paired responses, scores, source fingerprints, checksums and a local load command. The adapter already incorporates the selected strength. Use scale 1.0 with the matching base and omit it to go back to the original. The ZIP contains prompts and generated text. Check those before sharing it.

**Build standalone model** is optional. Check the estimated disk use first. Axon writes a separate copy, validates its structure, hashes it and reloads it to generate a test reply before publishing it under `.axon/exports/<job-id>/checkpoint`. For GGUF, edited quantized matrices become FP16 and other tensors keep their precision. Original filenames and quantization labels can survive in the metadata of these mixed files. For Transformers, edited weights retain their original dtype. Rounding can affect replies. Some native quantizations support adapters but lack a Python dequantizer for standalone export.

## Local data and compatibility

- Axon uses `.axon/` for the library, plain-text prompts, run records, logs, caches and exports. It uses `.runtime/` for native libraries and headers. Both directories and local weights are excluded from Git. Set `AXON_HOME` to an absolute path for a separate workspace. Set `AXON_RUNTIME` to use an existing matching runtime.
- The default workspace also discovers GGUF paths in a sibling collection's `../models.json`. It ignores vision projectors. All experiments here are text only.
- Public imports pin the Hub revision, check file sizes and digests, and retain available license notices. Only load models you trust. Axon disables remote Transformers code and does not load pickle weights. Follow each model's license when using or distributing derivatives.
- The API listens on loopback. Local processes on the same machine can read or queue work. Use it in a trusted local session. Do not expose it through a public proxy. The application does not upload models or experiment data.
- Compatibility checks screen for supported architectures, metadata and approximate memory requirements. A suitable chat template, valid tensor layout and enough available memory are also required. Close other large workloads or try CPU mode if a device fails to load the model. Formatted prompts are limited to 512 tokens for these short evaluations.
- The GGUF engine uses llama.cpp b13810. The Transformers engine selects CUDA, MPS or CPU when available. See [verified checkpoints and limitations](docs/VERIFICATION.md) before committing resources to a large run.

## Automation and development

Open **Agent tools** for ready-to-copy commands using the current studio settings. The [automation guide](docs/AUTOMATION.md) covers the JSON CLI, idempotent jobs, the local HTTP API and the stdio MCP server. All four entry points share one recipe and one pipeline.

The Python package lives under `axon/`, the native bridge under `native/` and the React/TypeScript source under `web/`. [Verification](docs/VERIFICATION.md) explains how to rebuild and run the test suites. Third-party notices for bundled interface dependencies are in [web/public/licenses](web/public/licenses). The model files, native archives and local experiment records are separate from the source distribution.
