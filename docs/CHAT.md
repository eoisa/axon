# Conversations with a live network

Open [Studio → Chat](http://127.0.0.1:8790/#/studio/chat). Choose a model, type a message and press **Send** or Command-Enter / Control-Enter. Select a layer to see its root mean square (RMS) activation. For a multi-stream decoder select the residual stream too.

![Two Qwen replies in Chat with the same loaded model and the corresponding layer readings](chat.png)

- **Overview** measures the final input to prediction 1 and every 16th prediction after that. The network holds the last measured sample until a new one arrives. The slider indexes those samples. The label shows the prediction number and the token it produced.
- **Every token** records each prediction, including a final stop if present. The prompt and history are processed in batches. Only their final position is displayed. Use [Live](NETWORK.md) for all available prompt positions, scores, verification or a saved replay.
- **Text only** skips observation. This is useful on slower hardware or if the observer cannot identify the model’s residuals.

Select the sample count on an earlier reply to revisit it. **Latest** follows the current reply. Chat settings include a verified adapter, input template, device, context (2,048 / 4,096 / 8,192) and reply limit (1–1,024). The actual context also respects the reported model limit. The limit reserves room for the reply. If needed, the oldest complete turns are dropped from the model input and counted. A latest message that still cannot fit produces a clear error.

**New chat** clears the local conversation. **Unload chat model** releases idle weights. **Stop** interrupts the current answer and leaves the prompt available to edit. Partial replies stay out of subsequent inputs. The browser may discard older activation arrays as it reaches the in-memory sample budget. This leaves the conversation text available.

## Privacy and reuse

The server keeps one set of model weights warm for up to three idle minutes. A different checkpoint, adapter, context, backend or text-only mode causes a reload. Each turn rebuilds the token cache from the messages the caller sends. Independent callers can reuse the weights without inheriting another caller’s prompts. An idle chat yields to an experiment, trace or other chat using the workspace. Disconnecting during generation releases that worker.

Switching between Studio views preserves the conversation. Changing model, leaving Studio or refreshing the tab clears it. Axon does not write chats to run history. The download button explicitly saves a JSON array of complete message pairs. Treat this file, generated text and measurement streams as private data. Generated answers can be incorrect.

## From a terminal or agent

Replace the example ID with one from `.venv/bin/axon models`.

```sh
id=0123456789abcdef
.venv/bin/axon chat --model "$id" --interactive --context 8192
printf '%s' 'Name a planet.' | .venv/bin/axon chat --model "$id" --tokens 24 --stream
```

In interactive mode, enter one message per line. Use `/new` to clear history and `/quit` to exit. Pipe a JSON array to `--messages -` or read one with `--messages file.json`. Append a user message to a downloaded transcript first. Messages alternate between user and assistant, starting and ending with user. A request accepts up to 129 messages, 32,768 characters per message and 512 KiB of serialized input. Use `--run` for a completed adapter. The MCP tool `chat` takes the same messages and returns text and timing summaries. Use `unload_chat` to release its worker.

```sh
curl -fsSN http://127.0.0.1:8790/api/v1/chat \
  -H 'Content-Type: application/json' -H 'X-Axon: 1' \
  -d '{"model_id":"0123456789abcdef","messages":[{"role":"user","content":"Name a planet."},{"role":"assistant","content":"Mars."},{"role":"user","content":"How many moons does it have?"}],"tokens":64,"sampling":"overview"}'
```

GET `/api/v1/chat` reports residency and activity without messages. POST `/api/v1/chat/unload` releases an idle worker. POST `/api/v1/chat` streams NDJSON. Handle non-2xx validation errors first. Then read to `end` or `error`. A successful warm turn may begin directly with `ready`.

| Event | Meaning |
| --- | --- |
| status | Queued or loading |
| ready | Actual context size, input count, dropped pairs, device, format, observer, sample interval and weight reuse |
| prefill | Positions processed before the final batch |
| token | Zero-based prediction step, ID, cumulative decoded text, stop flag and optional per-layer cells |
| end | Completion reason, token and sample counts, milliseconds to first prediction, generation time and predictions per second after the first |
| error | The turn did not complete |

Cells use the [Live layout](NETWORK.md#programmatic-access), with residual coordinate zero. A null sample indicates that no observation was made for this prediction. A null block indicates unavailable data. The optional rate excludes model loading and prompt processing.

## Measuring overhead

Run `AXON_THREADS=2 .venv/bin/python scripts/bench_chat.py --model "$id" --tokens 160 --rounds 2 --repeats 7`. This compares ordinary and observed greedy generation with event serialization. Each round warms each mode, checks a SHA-256 digest of every full score vector separately from timing, and then times seven repeats. The order reverses in the second round. The command exits with an error on inconsistent outputs. An idle machine gives the most useful comparison.

To benchmark a saved adapter, add `--run "$RUN"` with its exact base model. The script accepts the same [device choices](RUNTIMES.md) as Studio. Use `--device mlx` for a supported Transformers directory on Apple Silicon or `--device cuda` on a Linux NVIDIA host. Each mode reports the actual engine device and the effective context. The top-level device and context describe the request.

On an Apple M5 Max, 64 GB, automatic device, 4,096 context, 14 timed runs per mode, the 0.5 build returned the same 160 token IDs and all 160 score digests on each checkpoint. The following medians cover the warm engine and serialization. They exclude loading, HTTP and browser rendering.

| Checkpoint and observer | Text only, predictions/s | Overview, predictions/s | Median total ms, text / overview |
| --- | ---: | ---: | ---: |
| Qwen2.5 0.5B Q4_K_M, retained | 390.02 | 420.51 | 421 / 390 |
| Qwen2.5 0.5B BF16, module hooks | 98.29 | 100.21 | 1,632 / 1,602 |
| Qwen4 35B A3B, retained | 66.89 | 67.07 | 2,512 / 2,498 |

The target is under 10% median loss of warm decode throughput. These measurements met that target. The modest gains in this run fall within timing variability. A shorter initial five-repeat run on the small GGUF measured 9.6% loss. Timing depends on hardware, thermal state, observer and model. Measure the synchronous observer and long prefill separately on the machine that will run them.

### MLX on Apple Silicon in 0.9

The MLX observer combines the final position from each layer in one GPU reduction. In seven paired 160-prediction runs on Qwen2.5 0.5B BF16, this produced the same 1,120 token choices and 1,680 recorded block readings as reducing each layer separately. At the 63 sampled decode steps, the median ratio of step time to the median of the five preceding and five following steps fell from 1.34 to 1.08. This measures a sampled step. Overview only takes one sample every 16 predictions.

The two full-turn checks below used the same M5 Max, 4,096 context and 160 prediction limit as above, with `--device mlx`. Each timed run returned the same IDs. The independent score checks matched at every prediction.

| Rounds × timed repeats per mode | Text only, predictions/s | Overview, predictions/s | Median total ms, text / overview |
| --- | ---: | ---: | ---: |
| 2 × 7 | 102.20 | 106.81 | 1,573 / 1,497 |
| 10 × 2 | 73.72 | 74.80 | 2,175 / 2,147 |

Both full-turn comparisons met the throughput target. Individual runs in the second comparison ranged from 53 to 197 predictions/s. An earlier build with separate reductions measured a 28.9% median loss during concurrent GPU tests. The change in background load prevents attributing the full difference to the new reduction. The small apparent gains in the table are within the observed noise.
