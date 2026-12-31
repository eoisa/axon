# Matched comparisons

Use **Studio → Live** to see how an edit or a second local checkpoint affects the same input. A is the pinned run. All signed differences are **B minus A**.

1. Choose a checkpoint, enter a prompt and run a trace. For a numerical check, enable **Verify output** in trace settings. Set **Full residual** to save one block’s complete vectors if you want to measure distances.
2. Choose **Pin for comparison**. The second viewport waits for a new trace. Select another **Source** for an adapter or open the model menu for a different compatible checkpoint. The original trace stays in memory in this tab.
3. Choose **Follow reference** for a controlled test, or **Run trace** for a fresh continuation. The first reuses A’s prompt, input format and token path. The second uses the current editor contents. A controlled output displays the reference continuation. Use **Predictions** to see B’s own top choices and probabilities.
4. Scrub or play the shared timeline. Orbit, zoom or select a block on either network. The cameras move together. Both networks use the same residual RMS scale. On narrow screens they stack. Switch back to **Activity**, **Signals**, **Execution** or **Tensors** to inspect B alone. Unpin when finished.

![Two compatible 40-block Qwen networks aligned at the same prediction and sharing a camera](paired.png)

## What the comparison measures

- **Predictions** includes the prediction at the first divergence. After that, a free-running model has seen different inputs, so numerical comparisons stop. The input at position 0 is the first formatted prompt token. Only the last prompt position predicts the first output token.
- **Activation changes** shows the signed difference in block output RMS for each matched input and decoder block. Select a cell to inspect both numbers. RMS alone cannot detect a change that preserves vector length. If the same layer’s full residual was captured in both traces, the panel also computes Euclidean distance and cosine similarity between those vectors for the selected stream. Zero vectors have undefined cosine similarity. Missing measurements stay blank.
- **Weight changes** reads the actual storage at a chosen tensor, plane, row and column. The default 8 × 16 window clips at an edge. Axon decodes the base values, adds any verified Axon low-rank update at scale one in float64, then subtracts. It never writes to the model. Effective weights can differ slightly from rounded, merged or re-quantized exports. The relative L2 value divides the window difference norm by A’s window norm.
- **Survey all layers** on one checkpoint computes the full decoder weight difference from the saved low-rank factors. For each matrix and expert, concatenate the signed output factors and stack the input factors. The squared Frobenius norm is the sum of elementwise products of the two small Gram matrices. Divide by the total number of weights in the block and take the square root for RMS. This includes unchanged weights in the denominator. Embeddings, global output tensors and auxiliary prediction blocks are excluded. Global weights can be inspected separately.
- Across two checkpoints the survey is a **sample**. It compares aligned center windows on the middle plane of up to eight matrices per layer, ordered by role and name. The display gives the coverage for that block. Unsupported numerical formats are omitted. An unchanged sample cannot establish equality. Click a layer to open its largest measured change, then choose a tensor or move the window.

The topology check requires matching stored names, shapes, order and network structure. Across checkpoints, comparing input histories also requires matching tokenization fingerprints and identical formatted prompt IDs. An incompatible control, a prematurely ended reference, or a stale source is rejected. A failed verification blocks activation comparisons. Equal topology does not imply shared training history. Precision, runtime, device and chat template can all affect results.

## Agents and scripts

Replace the three placeholders below with IDs from `axon models` and `axon runs`. Each saved replay must have a new filename.

```sh
AXON=.venv/bin/axon
base=MODEL_ID
other=MODEL_ID
edit=RUN_ID
prompt='Write a short poem about a rainbow and a river.'
"$AXON" trace --model "$base" --prompt "$prompt" --tokens 24 --verify --save a.json
"$AXON" trace --model "$base" --run "$edit" --prompt "$prompt" --verify --follow a.json --save b.json
"$AXON" diff --a "$base" --b "$base" --run-b "$edit" --layer 3 --row 0 --column 0
"$AXON" diff --a "$base" --b "$other" --survey
```

The HTTP route `POST /api/v1/weights/compare` takes `a` and `b`, each with `model_id`, optional `run_id` and optional revision and adapter digests. Pass `survey: true` or choose `layer`, `name`, `row`, `column`, `plane`, `rows` and `columns`. Layer −1 selects global tensors. Windows are limited to 32 rows by 64 columns. The MCP tool is `weight_diff`.

The MCP `trace` result includes `reference_path`. Pass it back as `control` with the original prompt to follow that path. The HTTP trace body accepts the same object with the original model ID, revision, topology, vocabulary, formatted input IDs in `inputs` and prediction IDs in `targets`. Set `tokens` to the number of targets. The CLI and MCP set this automatically. A controlled step preserves the natural top candidates in `next` and adds `forced`, `forced_logp` and `agreed`. Verification repeats the same prefix sequence through the engine without observation and checks each raw score vector and natural top choice.

A reference path contains decodable input and output tokens. Treat it as sensitive. The CLI accepts complete, unredacted Axon JSON recordings for `--follow`. Anonymous exports require a matching vocabulary fingerprint. Browser pins live only in the open Studio workspace. Offline exports contain one run. Redaction drops forced IDs and text along with ordinary token IDs and text.

## Engineering check

On one 24-step Qwen4 35B-A3B reference path, the local Axon adapter agreed with the original top choice at 20 steps and the separate SC117 checkpoint at 19. Both controlled runs matched their own independent unobserved score vectors at all 24 steps. The same test on Qwen2.5 0.5B produced 21 agreements for one GGUF adapter and 24 for a Transformers adapter. These single-prompt results check alignment and replay. They say nothing conclusive about refusal rate or retained capability.
