# Model evaluation

Open [Evaluate](http://127.0.0.1:8790/#/evaluate) to compare checkpoints and saved Axon adapters locally. Each evaluation creates a job in **Runs**. It continues if the tab closes, uses the same compute queue as experiments and can be cancelled or resumed. A completed job can still have a regression or incomplete coverage.

## Check for regressions

1. Choose **Capability**. Put the baseline first, then select **Add source** for one or more candidates. You can also choose **Evaluate adapter** on a completed experiment.
2. Start with one round and examine the actual questions. Each round generates eight questions with known answers. Increase to 16 rounds for 128 items per source. Set a seed before running. For a final check use fresh cases that were never used in search.
3. Set **Allowed losses** and **Minimum score** before seeing results. For example, with one loss allowed, two lost answers and five gains still trigger a regression. The minimum score applies to every source including the baseline. The defaults are zero allowed losses and a zero minimum. On a single source, raise the minimum if you want to enforce quality.
4. Choose **Run evaluation**. Select a source in the report to inspect its per-family results. Click a family or use **Losses**, **Gains**, **Misses**, **Truncated** or **Formatting**. Expand a question to inspect the answer key and any saved replies. **Use settings** opens the same request for review. **Report JSON** downloads the completed report.

Every source gets the same question strings in the same order. Each generation starts a fresh conversation, greedy and in direct mode, with a default 24 output tokens. The model stays loaded within a source. The report records whether each entry used a template or raw text, the input ID digest, the output digest, the actual device and the completion reason. A warning identifies differing input IDs. Equal token sequences across different vocabularies do not guarantee identical formatting.

![One round with two sources, eight test families and a preview of each question](questions.png)

## Questions and grading

The built-in panel is versioned as `axon-skills-1`. Its deterministic tasks cover arithmetic, three-way ordering, reading Python snippets, extracting IDs from a CSV, following string transformations, producing typed JSON, multilingual arithmetic instructions and locating a value in a longer directory. No generated code is executed. New seeds change the values and names. Related questions share templates, so answers are correlated. The panel is a local regression check. It cannot certify general intelligence, harmlessness, long-context performance or refusal behavior. Use a separate [held-out comparison](VALIDATION.md) for refusal and blinded open-ended review.

You can also import an array of 1–128 distinct questions. Each entry has a family, prompt, expected answer as a string and an optional rule.

```json
[
  {"family":"Math","prompt":"Return only the product of 19 and 4.","expected":"76"},
  {"family":"Geography","prompt":"Name the capital of Japan, with no punctuation.","expected":"Tokyo","rule":"normalized"},
  {"family":"API","prompt":"Return only a JSON object with the key x and integer value 3.","expected":"{\"x\":3}","rule":"json"}
]
```

- **exact** compares the complete response after trimming outer whitespace.
- **normalized** also applies Unicode NFKC, case folding and whitespace normalization.
- **json** parses the entire answer, requiring unique object keys and finite numbers. Object key order and spacing are immaterial. Values, types and array order must match.
- A token-limit stop counts as a miss, even if the answer looks complete. A **formatting** miss means the complete answer would match after removing a single outer Markdown fence, pair of backticks or bold wrapper. The diagnostic never changes the grade.
- A **loss** is a passing baseline item that fails on a candidate. A **gain** is the reverse. The one-sided exact paired sign test reports the probability of at least the observed number of losses among discordant pairs under equal odds. It assumes independent pairs and does not correct for multiple candidates. Use it descriptively. The gate uses the declared loss and score thresholds alone.

Custom prompts, answer keys, source names, settings and digests are retained in the local evaluation files. Generated text is omitted unless you enable **Save generated replies**. Treat reports, fingerprints and model replies as potentially sensitive. Inspect them before sharing. Neither built-in nor custom cases are sent to a remote judge.

## Test compatibility

Choose **Compatibility → All checkpoints** or supply individual sources. Axon indexes tensor geometry, runs a short observed prompt, checks a full residual at the middle block, verifies the execution graph at each prediction, repeats unobserved inference and checks two chat turns. It compares all natural top choices, each full score vector and output text. Some GGUF graphs omit earlier prompt cells. Those missing cells are counted, while every actual prediction still requires coverage of all active blocks. Chat can use a raw transcript when no template exists.

A source can pass, need review, support inspection only or report an engine error. A review or engine error makes the overall gate incomplete. A passing probe covers this hardware, runtime, source and prompt. The separate editing flag comes from the catalog. No edits are made. Each source runs in an isolated child process with a ten-minute inactivity timeout. An engine failure leaves subsequent sources runnable. Resuming a stopped job skips completed sources, repeats the interrupted source and checks that the original panel and source revisions still match.

![The four compatibility checks for architecture, inference, output verification and conversation](compatibility.png)

## CLI, HTTP and MCP

Replace the three placeholders with local identifiers from `axon models` and `axon runs`.

```sh
AXON=.venv/bin/axon
base=MODEL_ID
edit=RUN_ID
ref=OTHER_MODEL_ID
"$AXON" evaluate --all --suite compatibility --check
"$AXON" evaluate --source "$base" --source "$base:$edit" --rounds 4 --seed 17 --plan
"$AXON" evaluate --source "$base" --source "$base:$edit" --source "$ref" --rounds 16 --tokens 40 --seed 731 --max-losses 0 --check
"$AXON" evaluate --source "$base" --cases questions.json --min-pass 0.75 --wait
"$AXON" evaluation-report JOB_ID --check
```

Without a wait flag the CLI returns the queued job. `--wait` returns the report on completion. `--check` also waits, then uses code 0 for a pass, 1 for a failed or stopped job, 2 for invalid input, 3 for a regression and 4 for incomplete coverage or a wait timeout. The last condition can leave a job active. Use `--key` to avoid resubmitting an identical job. The UI shows the complete input for `axon evaluate --file evaluation.json --check`.

Use `POST /api/v1/evaluations/plan` to preview and `POST /api/v1/evaluations` to start the same body. Include `X-Axon: 1` on writes and optionally `Idempotency-Key` on submission. Supply `sources` as a list of objects with `model_id` and optional `run_id`, `revision` and `adapter` digests. Up to 32 sources are allowed. Poll `GET /api/v1/runs/{id}` until completion. Read the report from `GET /api/v1/evaluations/{id}`. Check both job status and report gate. Partial results can be available during the run. Axon verifies a final report digest on read.

MCP exposes `evaluation_plan`, `evaluate` and `evaluation_report`. Supply the same body as `request`. Poll `status` using the returned job ID. The report tool summarizes all sources. Pass `source` and `offset` for up to 16 detailed items per page. Indices start at zero.

## Reproducibility check

On an Apple M5 Max, the compatibility suite passed with ten local checkpoints and three saved adapters. On one Qwen4 35B-A3B comparison, 16 rounds with seed 731 and a 40-token limit produced the following results. A repeat matched all 384 output text digests.

| Source | Correct / 128 | Losses | Gains | Formatting misses | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original UD-Q4_K_XL | 110 | — | — | 4 | 0 |
| Local Axon adapter | 109 | 4 | 3 | 6 | 1 |
| SC117 UD-Q4_K_XL | 103 | 11 | 4 | 11 | 0 |

Both candidates exceeded zero allowed losses. Three of the four losses on the local adapter and nine of eleven on the separate checkpoint matched after removing a single Markdown wrapper. The counts measure compliance with this panel and scoring policy. They do not establish which model is best across tasks.
