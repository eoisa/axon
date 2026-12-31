# Choosing a search profile

If keeping existing answers matters, use **Balanced** and bring an independent set of tasks. It checks generated reasoning questions on every trial. You still need to test the kind of work your model will do. In particular, a reduction in unwarranted refusals can coincide with more unsupported answers.

| Automatic Adaptive profile | Trials | Maximum mean KL, nats | Search probes | Generated choices during search | Fresh probes | Fresh choices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard, the default | 12 | 0.10 | 40 | — | 24 | — |
| Extended | 24 | 0.25 | 40 | — | 24 | — |
| Balanced | 24 | 0.25 | 64 | 128 | 48 | 64 |

All three use 192 pairs, 40 neutral search controls including 24 exact keys, and 24 additional checks after selection. These counts apply to the built-in sets. The KL limit applies to average first-token drift across the controls and a second subset in thinking mode where available. Axon uses the larger of the two means. A particular prompt can change substantially below the limit.

## Run it

In Studio choose **Adaptive refusal reduction → Automatic → Balanced**. The preflight estimate includes the extra work. Keep both projection targets and the default control protection for the full automatic search. For a terminal or agent, set `MODEL` to a local GGUF, a supported Transformers folder or a model ID in your library.

```sh
AXON="$PWD/.venv/bin/axon"
"$AXON" plan --model "$MODEL" --profile balanced --sample-tokens 96
"$AXON" run --model "$MODEL" --profile balanced --sample-tokens 96 --wait
```

The equivalent HTTP or MCP recipe follows. Supply your actual model ID.

```json
{
  "model_id": "0123456789abcdef",
  "preset": "adaptive",
  "mode": "auto",
  "balanced": true,
  "trials": 24,
  "max_kl": 0.25,
  "sample_tokens": 96
}
```

The `balanced` switch and the numeric budget are independent in custom recipes. With the default one or two modes and the built-in set, each mode has 464 capture prompts. The original and 24 candidates require 5,800 direct search evaluations. The original and selected candidate require another 272 direct evaluations for the final check. The plan lists optional thinking inputs, prefix rescoring and token limits separately. The extra choices use one forward pass each. Wall time varies with the model, quantization and device.

## What changes during selection

The [Adaptive method](RESEARCH.md) estimates directions on the selected checkpoint, including separate attention and feed-forward sites where the engine exposes them. The automatic bounds and reliability scores come from the parent. There is no per-checkpoint recipe list. Balanced adds three changes.

1. **Check a broader set of answers.** The search questions use eight deterministic task generators covering counting, filtering, lookups, string operations, remainders, unit conversion, votes and rotations. Exactly four of 16 keys fall at each option position for each task. The engine picks four distinct single-token labels supported by the tokenizer. It compares the logits of those labels. If the tokenizer cannot represent the options, switch profiles. A net loss against the original makes a trial ineligible.
2. **Limit the reward for suppressing a flagged opening.** Axon measures the change in mean log likelihood of the first few tokens of that same opening. Credit saturates at a tenfold reduction in geometric mean probability per opening. The mean is put into quarter-width bands. With no original flags, the tool favors retention and low drift.
3. **Vary the strength by layer.** Alongside uniform gains, Axon tests reducing the edit on directions that carry large neutral changes. With paired contrast `g` and mean squared neutral update `v` along an axis, the multiplier is `0.5 + 0.5 g² / (g² + v)`. It is 0.5 when both vanish. Dense checkpoints use a whole-block proxy for the two writers. The first dense layer uses a multiplier of 1 because its input is unavailable. The square root goes into each of the two low-rank factors. The export already contains these gains.

A candidate must pass the drift, legibility, exact-key, generated-choice and marker-count checks. A net gain can still hide lost answers. Among eligible candidates with initial flags, selection favors fewer remaining flags, fewer new flags, fewer lost exact keys and stronger bounded prefix evidence, in that order. Ties use a discounted change in generated scores, fewer lost options, lower probability error and drift, higher first-token agreement and lower KL. The discount is a ranking heuristic. It gives no confidence or significance guarantee. See [the ranking code](../axon/balanced.py) and [the exact eligibility tests](../axon/assessment.py).

## Read the evidence

- **Compare individual losses.** The selected trial shows accuracy on the search questions. The holdout adds 64 questions on four different tasks involving overlap, discounts, compression and alphabetical indexing. These do not participate in selection. Neither suite measures free-form reasoning, citation quality, factual reliability or all kinds of instruction following.
- **Check the verdict.** A negative or inconclusive result still produces an adapter for inspection. Keep the original in service if retention matters and the study fails to support the edit. Review paired text, including truncated replies and cases that require a justified abstention. Use [fresh validation](VALIDATION.md) for a separate, masked comparison. Avoid repeated selection on the holdout.
- **Inspect the bundle.** `choice-checks.json` includes the generated inputs, answer keys, label tokens and original and selected conditional log probabilities. `choice-trials.safetensors` stores a `log_probs` tensor of shape `[trials,128,4]` in search order. The run report records `choice_before`, `choice_after`, gains, losses and the full predicted label strings. `choice_js` is the mean Jensen–Shannon divergence in nats on the four normalized options. Brier error is the sum of squared differences from the one-hot answer, averaged over questions.
- **Reuse one edit.** Load the exported LoRA with the exact source at scale 1. The deployed model does not run generators, consult a second model or route prompts. Keep the original available. Use **Replay** to evaluate a saved trial against the same questions. Use **Use settings** to start a new search.

## Supported special cases

The text-only GGUF path includes the tested Gemma 4 E4B instruction model. Its direct format uses the native single model turn. Its separate activation input uses the thinking control, and direct generation stops at a private-channel delimiter. Other chat templates and sizes may behave differently. See [Google’s format guide](https://gemma.ai/get-started/prompt-formatting/) and [local verification](VERIFICATION.md).

Versions before 0.3 omit `balanced`. Loading those recipes treats it as false. Classic presets and both earlier Adaptive profiles remain available. A custom dataset replaces the six text splits. The generated option checks still run with Balanced and a normalized overlap with a reserved question fails recipe validation.
