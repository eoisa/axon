# Network signals

Open [Studio → Live](http://127.0.0.1:8790/#/studio/live), expand **Trace settings** and choose measurements. Try **Head outputs**, **Attention map** at layer 3, **Token attribution** for eight positions and **Full residual** at layer 3. Start with a short question and 12 predictions. Use an attention block offered in the menu if layer 3 is recurrent. Enable **Verify output** for an independent score check.

Choose **Signals** below the network. The timeline, layer selector and 3D diagram share a cursor. Click a matrix cell, hover for its exact value or focus the matrix and use the arrow keys. Home and End select the first or last column. Choose **Log** to see lower magnitudes or **Linear** for proportional color intensity. Matrices use different units and ranges.

![An MLX replay at layer 3 with causal attention weights, top keys and the result of the prediction check](attention-replay.png)

## What was measured?

| Panel | Horizontal axis | Vertical axis | Reading |
| --- | --- | --- | --- |
| Head outputs | Input position | Query head | RMS of the head output vector before output projection |
| Attention map | Key position | Query position | Attention weight from a separate replay for the selected block and head |
| Attribution | Change in target log probability | Omitted input | Full prefix log probability minus the log probability after one deletion |
| Experts | Input position | Ranked expert | Selected routing weight. Measured nonselections have zero weight |
| Activations | Input position | Residual channel | Signed output coordinate of the selected layer and stream |

### Head outputs and attention weights

For example, this trace uses a 14-head query layout. Each attention row shows a query’s distribution over earlier keys and itself.

![Attention matrix with the query, key, exact value and strongest keys](attention.png)

GGUF head outputs are taken at `kqv_out` or `attn_pregate`. For supported Transformers and MLX blocks Axon measures the input to the attention output projection. That can include a gate the GGUF boundary has not yet applied. These measurements tell you how large a vector was at a particular point in the computation. They do not measure feature importance.

The **Attention map** is an additional forward pass over the exact observed token IDs. It uses a fresh context and the same verified adapter. The GGUF worker requests unfused attention and reads the selected block’s actual `kq_soft_max`. The Transformers worker reads a supported module’s returned attention weights under eager execution. For MLX, the worker replays the selected block with explicit softmax, using the block’s projected queries and keys after rotary encoding, its scale and its mask. The recorded probabilities also drive the value product in that pass. Gemma 2 exposes the output of its existing softmax after logit softcapping. MLX replay limits the expanded score matrix to 16 million entries. A causal row must contain finite values with no significant future mass and sum to one within 0.01. Attention sinks, unsupported layouts and kernels that hide the weights can leave the map unavailable.

The replay may choose a different kernel or batch shape. The panel separately reports agreement on the final token and full score vector. **Verify output** checks every prediction of the original observed run against ordinary decoding. It does not certify the auxiliary replay. A shared-KV decoder can expose only the final query in some blocks. The axes and row count show exactly what was retained. Axon caps matrices at 2.5 million float values, keeping the latest full queries first. Masked future entries and missing data stay blank.

### Token attribution

Select a prediction in the timeline. Under **Attribution**, choose how many positions to examine (up to 32) and where to start. **Rerun for prediction** uses the recorded prompt and settings, then rescores that prediction. The default examines the last positions in the prefix. Positions start at zero and include template tokens. Prediction numbers in Studio start at one.

For a fixed target token, Axon evaluates the original prefix, removes one token ID, resets the cache and evaluates the remaining IDs in order. All prior generated tokens other than the omitted token stay fixed. A positive change means including that token increased the target's log probability. A negative change means the opposite. Deleting a token changes positions and can disrupt template syntax. The result is a sensitivity test for this prompt. It does not reveal the model’s reasoning. Each deletion adds a forward pass.

### Expert routes and activation heatmaps

![Measured expert selections across input positions, with visits and weights for one expert](experts.png)

**Experts** appears on models with known expert counts. The chart uses measured top-k selections and weights when the observer can identify them. Choose **Visits**, **Weight sum** or **Expert ID** to change row order. Page through groups of 32. The detail panel averages weight over positions where the expert was selected, excluding unobserved positions. An expert appearing often in one trace is insufficient evidence of specialization.

**Activations** requires a full residual at one layer. Select a coordinate from the largest magnitudes or move the slider through pages of 64 channels. The symmetric color range is local to the displayed page. Choose a residual stream on multi-stream models. [Live](NETWORK.md) also has a block-by-position overview.

## CLI, HTTP and MCP

```sh
.venv/bin/axon trace --model "$id" --prompt 'Write a haiku about autumn.' \
  --tokens 12 --heads --attention-layer 3 --attribute 8 --target-step 0 \
  --focus-layer 3 --verify --save autumn.html
```

Use `--stream` for all NDJSON events. POST `/api/v1/trace` accepts fields `heads`, `attention_layer`, `attribute`, `attribute_from` and `target_step`. The same optional arguments are accepted by the MCP `trace` tool. All API indices start at zero. MCP accepts `attention_head` to summarize up to eight strongest keys at the last query. Use the HTTP stream or CLI replay for full arrays.

- Each `step.heads` is indexed by position within the pass, block and query head. `head_sites` gives the measured width per head and observation boundary for each block. A null value means unavailable.
- The optional `attribution` event contains `step`, prefix length, baseline log probability, baseline top-token agreement and rows of `[input_index, log_probability_difference, log_probability_after_deletion, target_is_top_after_deletion]`.
- The optional `attention` event stores base64 little-endian float32 weights with shape `[keys - first, heads, keys]`. The retained query indices start at `first`. Read `available` before using either auxiliary event. Errors can include a message in place of measurements.
- The ordinary event order and [recording limits](NETWORK.md) still apply. Auxiliary progress arrives as status events. The map and attribution report separate elapsed times. Use short prompts or omit the execution graph for larger studies.
- Saved HTML works offline. Redacted copies omit token text, IDs, score hashes, full residuals and the full attention matrix. Head magnitudes, routing, deletion scores and other summary statistics remain potentially sensitive.

## Local validation

On Apple Silicon, short primary traces with head capture matched ordinary token IDs, score hashes and decoded text on all ten installed checkpoints. Cases covered Qwen2.5 GGUF and Transformers, SmolLM2, Phi, Mistral, two Gemma 4 models, Qwen3.5 and two Qwen4 variants. The separate attention replay sometimes preserved the top choice while changing the score vector. Gemma shared-KV examples at layers 32 and 41 exposed only the final query. Coverage varies with checkpoint, prompt, device and backend.
