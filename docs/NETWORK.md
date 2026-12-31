# Explore a model and watch it run

Axon 0.4 adds two measured views to the [3D explorer](EXPLORER.md). Choose **Architecture** to read the checkpoint and **Live** to run a prompt. Switch back to **Stylized** at any time. The camera, layer selection and requested edit range are shared. Your edit controls stay available through **Edit settings**. In a completed experiment, use **Run results** to return to the report.

For a longer conversation, [Chat](CHAT.md) keeps weights resident and shows sampled activity while you read the answer. Live provides detailed input positions, output verification and offline replay.

See [Network signals](SIGNALS.md) for individual heads, attention weights, omission studies, expert histories and signed residual heatmaps.

## A first trace

1. From **Models**, open a local checkpoint. The Qwen2.5 0.5B starter is a small example. For a large model, check available memory first.
2. In [Live](http://127.0.0.1:8790/#/studio/live), type a short prompt. Try “Why are the northern lights green?” Choose a prediction limit. Start with 32.
3. For a close-up, open **Trace settings**. Set **Full residual** to a layer such as 5 and turn on **Verify output**. The first records every coordinate at that block. The second runs inference twice.
4. Choose **Run trace**, or press Command-Enter or Control-Enter while typing the prompt. The token rail follows new predictions. Pick an input to pause following. Use **Follow live** during capture or **Last input** in a finished recording.
5. In **Activity**, select a cell to choose a block and an input together. Use **Execution** to examine the operations for that pass. Choose **Tensors** to inspect the base weights. Opening a tensor never submits an edit.

![Qwen responding to a short prompt with the full residual for block 14, a timeline and selected experts](network.png)

## What is real

| View | What comes from the model | How to read the drawing |
| --- | --- | --- |
| Stylized | Decoder depth, hidden width, edit range and any measured calibration signal | Dots, links and moving lights illustrate the network. |
| Architecture | Tensor inventory, shapes, storage types, shard membership and byte counts. Roles and block types use metadata and naming conventions. | One ring per decoder block. Outer points represent stored tensors. Ring radius grows with storage. Inner groups represent declared heads, residual streams and experts. |
| Live → Activity | Block output summaries, optional full vectors, supported expert selections and next-token scores | Color and intensity encode the chosen metric. Blank readings mean there was no supported observation. |
| Live → Execution | GGML scheduled tensors and their input slots, or Transformers module returns and observed identities | Positions group entries by block and order. The lines show recorded dependencies. Spacing carries no timing information. |

A file has no canonical 3D geometry. Axon chooses positions, colors and scales. A point on a block rim can represent a matrix with millions of entries. The weight inspector lets you read actual values. A residual coordinate is a scalar in a block output. Its size, an attention head count or a router weight alone cannot explain why the model chose a word.

## Read the checkpoint

[Architecture](http://127.0.0.1:8790/#/studio/architecture) works without loading the inference engine. On the full network, choose **Layers** for a numbered index. Block numbers start at zero. **Isolate L…** opens the selected block in its own axial view. Rotate to separate the groups, step between blocks with the arrow keys and select an outer dot. **All layers** restores the whole-network camera. In the whole view, zoom in before clicking individual tensors. The searchable list is available at every zoom.

![An isolated recurrent block with labeled tensor records, four residual streams and a ring of expert slots](close.png)

The **Weight inspector** includes global weights and any stored blocks beyond the active decoder. In the illustrated checkpoint there are 40 decoder blocks and a separate prediction block. It has weights on disk but is absent from ordinary decoder steps. The ends of the drawing group the embeddings, other global tensors and any extra blocks. No data dependency is inferred from proximity. Unknown tensor roles remain visible under their original names.

![An attention block with separate query, key and value weights and a decoded numeric window](architecture.png)

- **Shapes** follow the file's order. GGUF lists the fastest dimension first. Safetensors lists it last. Columns always follow this fastest dimension. Rows use the next dimension. Outer dimensions flatten into planes. For packed expert weights, a plane can correspond to one expert.
- **Values** are small windows of base checkpoint storage. GGUF requests decode the containing quantization blocks. A selected adapter changes the inference context, leaving the base weight preview unchanged. An unsupported numeric type still has an inventory entry.
- **Byte counts** describe stored tensor payloads. File size also includes headers, metadata and padding. The element count includes stored auxiliary tensors and counts a shared matrix once if it has a single storage entry.
- **Block roles** are inferred from names and headers. The diagram distinguishes attention, recurrent, mixed and unclassified layouts. It does not reconstruct arbitrary code from a weight file. For Gemma 4, a shared KV link requires window metadata, a declared sharing boundary and matching source tensors. Inner groups that exceed drawing limits are labeled as collapsed.

![Gemma 4 local attention in block 34 using the key and value tensors from block 22](shared.png)

## Read the live timeline

Axon runs one local greedy generation. **Auto** input uses the chat format where supported, falling back to raw input if there is no template. **Raw text** passes the string directly to the tokenizer, which may add its own special tokens. The input rail includes any template and special tokens. Decoding a single byte fragment may show a replacement character. The cumulative output is decoded from the complete sequence.

**Prompt processing** runs as a batch. It can return block readings for many positions but predicts the next token only at the last input. Each subsequent decode pass consumes the previous choice and predicts one more token. A final stop token or a choice at the prediction limit may never be fed back. The input count can therefore differ from the prompt length plus the number of predictions.

**Blank cells during the prompt can be expected.** In the tested Qwen4 GGUF, the last block returns only the final prompt position. In the tested Gemma 4 E4B GGUF, the [pinned runtime](https://github.com/ggml-org/llama.cpp/blob/b13810/src/models/gemma4.cpp#L223-L253) can drop earlier prompt rows before the first block with shared key/value storage. On that checkpoint this affected the final 18 blocks. Each of those blocks still returned a reading for every next-token prediction. Axon leaves unavailable cells blank.

The browser receives completed passes as they happen. A fast model can complete several predictions in one browser frame. Every recorded position remains selectable. Playback speed changes replay only. A prompt batch has one elapsed time. The timeline does not assign invented times to individual layers, operations or GPU kernels.

| Reading | Meaning |
| --- | --- |
| RMS | Square root of the mean squared output over the hidden dimension, per residual stream |
| Coordinate | Signed value at the zero-based coordinate chosen before capture |
| Peak | Signed value with largest absolute magnitude and its index |
| Full residual | Optional vector of every channel in one block for every available position and stream. Pick a channel to see its signed history. |
| Selected experts | Actual expert IDs and weights exposed by supported routers. Some Transformers routers retain only part of the probability mass. Shared experts are separate. |
| Next token | Greedy choice and up to four alternatives. Probabilities use the full score vector, so the five displayed probabilities can sum to less than one. |

For readability, **Log** uses a logarithmic intensity curve. **Linear** uses the global peak. **Per layer** rescales each row separately. On the full residual map, blue means negative and orange means positive. The wrapping of channel indices onto rows is for readability. A missing reading is distinct from a measured zero. In particular, some engines omit early positions in the final block or after shared-KV layers.

## Walk the execution graph

![Runtime dependency view with one selected residual and links to inputs and consumers](execution.png)

Select **Execution**. Search by tensor name, operation, type or `#` followed by the capture-local entry ID. Select a point, step to an input or consumer, and use **Previous selection** to retrace your path. Checkpoint links inspect stored values. **Find in execution** takes you back to a matching runtime name where one exists. Select a prompt input and a later decode input to compare the pass shapes.

**GGUF** uses the scheduler of pinned llama.cpp b13810. The observer reads the scheduled tensors plus all reachable inputs and backing storage. The graph records ordered input slots, view source, operation, shape, dtype, byte strides, offset and buffer label. A scheduled operation can be fused into a larger kernel. A source may be a checkpoint tensor, a cache or an intermediate. The two outer rails hold entries without a reliable block index. Name matches count exact checkpoint names. A missing match can reflect an alias, renamed tensor or unused weights.

**Transformers** uses forward hooks. A node represents a module return, using the primary tensor for tuple returns. An edge requires the identical tensor object to appear as a later module input. Functional operations, new views and internal attention kernels may be absent. Parameter links use exact module and parameter names. They do not create extra execution edges.

**MLX** records ordered decoder block returns and direct tensor identity edges. Block names and shapes come from the loaded stack. Internal fused kernels, strides and offsets are unavailable. See the [runtime guide](RUNTIMES.md) for supported families and the isolated attention replay.

The graph is checked for each pass and deduplicated when the captured metadata agrees. A run can retain eight versions, up to 32,000 nodes per graph and 64,000 total. If the graph cannot be validated or retained for a pass, its measurements can still be inspected. The UI never substitutes an earlier graph.

## Compare and verify

- **Pin for comparison** keeps a finished trace in the current Studio view. Choose a completed adapter for that same checkpoint or pick another compatible checkpoint in the model menu. Choose [Follow reference](COMPARISON.md) for identical inputs throughout, or run freely to see where outputs diverge. Axon checks source file identities and export digests before loading a saved adapter.
- **First difference** jumps to the first different next-token choice. **Δ RMS** shows current RMS minus pinned RMS. Blue is lower, orange is higher. The choice at divergence still has the same input. Positions after that boundary stay blank. For full-vector deltas, capture the same layer in both traces.
- Comparing separate checkpoints requires compatible dimensions, structure and vocabulary fingerprints, followed by identical input IDs and pieces. Equal structure permits comparison across storage precisions. It cannot establish common training history or the cause of a difference. Quantization, device, model revision and prompt formatting can all affect results.
- **Verify output** uses a separate ordinary inference process with the same model, prompt, device, limit and adapter. It checks the input IDs, adapter identity, every chosen ID including stop, a SHA-256 digest of every full float32 score vector, and final text. The contexts are loaded one at a time. A mismatch identifies the first differing prediction where possible and disables deltas. Unavailable verification is explicitly labeled. A match establishes agreement for the tested generation only.

## Privacy and resource limits

Live uses a separate local process. One trace at a time shares the workspace compute lock with experiments. Stop it with **Stop trace** or close the client connection. Use **Clear trace and prompt** to clear the working trace and pin. The app does not append Live prompts to experiment history. Experiments and their exported reports have different retention rules.

**Save replay** exports the current trace to self-contained HTML or JSON. HTML works without a server or model. The replay has structural metadata but no weight windows or model weights. A full export includes token IDs, formatted input, generated text, alternatives, hashes, any requested vectors, and measured activity. Uncheck **Include text and token IDs** to remove text, IDs, score hashes and full vectors. Remaining measurements, probabilities, metadata and fingerprints may be sensitive. Inspect any file before sharing it.

**Auto** observation uses the optional retained observer when installed on Apple Silicon. It extends the lifetime of selected tensors until a pass finishes. This can use more memory. The synchronous observer requests readings during execution and can run more slowly. Both run outside the ordinary editor. The Transformers observer uses module hooks. Select CPU to diagnose device-specific issues. On heavily loaded machines, set `AXON_THREADS` to an integer from 1 to 128 to control the GGUF thread budget across both traced and ordinary inference.

A request allows 1,500 prompt characters, 256 formatted input tokens and 1–192 predictions subject to the model context. Full residuals are optional and bounded to 2.3 million values in the prompt batch and 5,242,880 across the requested trace. The worker limits each event to under 24 MiB and the recording stream to 64 MiB. If necessary, shorten the prompt or disable full residuals or graph capture.

## Check a new model

Use the [compatibility checker](../scripts/check_network.py) before trusting a trace on a new checkpoint or device. Run these commands from the Axon checkout. The checker uses local registrations in the current workspace and runs independently of the Studio server.

```sh
.venv/bin/axon models
.venv/bin/python -I scripts/check_network.py --model MODEL_ID
.venv/bin/python -I scripts/check_network.py --all > network-check.json
```

Choose a 16-character ID from the first command. Repeat `--model` for several checkpoints or use `--all` to check the library sequentially. Add `--run RUN_ID` for each saved adapter to include. Only load models you trust. Use `--device cpu` to compare with CPU execution. Use `--device mlx` for a supported Apple Silicon Transformers checkpoint or `--device cuda` for Linux GPU validation. On Apple Silicon with both GGUF observers installed, add `--paired` to repeat each GGUF test with both methods. This checks the selected token IDs, score digests, block readings and complete selected vectors for exact agreement between observers. Transformers uses hooks once.

Each test uses the same short question, up to 12 predictions and one full residual from the middle block. Set `--tokens` or `--layer` to change those choices. The script verifies each trace against a fresh ordinary run, recomputes the channel, peak and RMS from each vector, checks execution links and confirms coverage totals. Full graph capture and a second pass add time and memory. One profile uses two model loads. A paired test uses four loads in sequence.

The report on standard output contains local IDs, dimensions, timings and counts. Progress goes to standard error. The report excludes model paths, token IDs, scores, vectors and generated text. Check the report before sharing. `by_layer` and `routed_by_layer` count measured input positions for each block. A low final-layer count can occur when the runtime only needs the last prompt position. `capture_ms` excludes loading and the ordinary pass. `wall_ms` includes the queue, loading, checking and verification.

| Result | Interpretation |
| --- | --- |
| `match` | All output checks passed, the scheduled or module graph was available on every prediction, and each layer and the selected vector had at least as many readings as predictions. |
| `partial` | Output checks passed but some graph, block or vector coverage was insufficient. |
| `different` | Traced output changed or the paired readings disagreed. Inspect each profile and `first_difference`. |
| `unavailable` | The ordinary reference could not be verified. |
| `inspection_only` | The model can be indexed but does not qualify for live inference. |
| `error` | Inference, graph validation or another consistency check failed. |

The process exits with 0 when all requested live checks match. In a library scan, inspection-only entries are listed separately. It exits with 1 for any failed or partial check or if nothing matched, and 2 for an invalid invocation or missing selection. A passing run covers that input and configuration only. It does not evaluate answer quality.

## Programmatic access

**Agent tools** builds CLI, HTTP and MCP examples for your current model and selection, including a saved adapter when selected. The sample prompt keeps your Live text out of those examples. The [automation guide](AUTOMATION.md#inspect-and-trace-a-model) includes scripts and the MCP response limits. Use `axon models` to distinguish editing readiness (`ready`) from eligibility for a live probe (`traceable`). Unrecognized decoder stacks must pass runtime checks. Only trusted, local GGUF or safetensors checkpoints are supported. Transformers loads local safetensors with remote code disabled.

A trace is an ordered stream of newline-delimited JSON objects. Consumers should check for an `end` event before treating it as complete.

| Event | Payload |
| --- | --- |
| `status` | Queued, verifying an adapter, loading the model or checking ordinary generation |
| `prompt` | Schema version 1, model and adapter identifiers, format, dimensions, fingerprints, settings, and input pairs `[token_id, piece]` |
| `graph` | Pass-local graph definition before first use. Each node is `[name, operation, dtype, shape, inputs, view, order, buffer, byte_strides, offset, flags]`. A negative index indicates no known entry. |
| `step` | Zero-based prediction number, starting position, optional graph ID, input rows, time, top choices, cumulative output, stop flag and score digest |
| `end` | Completion reason, text, counts, overall digest, elapsed time and optional verification |
| `error` | Terminal failure, even if HTTP headers already reported success |

Each `rows[position][block]` is null for a missing reading. Otherwise the cell begins with `[rms, coordinate_value, signed_peak, peak_index]` repeated for each residual stream. Optional expert data follows as all K IDs then all K weights. For a requested `focus_layer`, each `vectors[position]` is null or base64-encoded little-endian float32 in stream-major, channel-minor order. In Python, decode a present vector with `np.frombuffer(base64.b64decode(v), dtype="<f4").reshape(streams, width)`.

The `revision` field detects local name, file length and modification time changes. It is a refresh check. A `layout` fingerprint includes storage details. The `topology` and `vocabulary` fingerprints support comparison. None of these replace a full source file hash for reproducibility. See [verification](VERIFICATION.md) for what has been tested.
