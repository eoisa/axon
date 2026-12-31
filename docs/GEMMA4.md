# Axon 0.2.1 · text-only Gemma 4 compatibility

The compatibility release preserved the 0.2.0 optimizer and added architecture registration and single-turn support for compatible instruction-tuned Gemma 4 GGUF models. The tested model is E4B. See [the prompt guide](https://gemma.ai/get-started/prompt-formatting/).

- The direct turn begins at the native model turn without a prefilled channel. An additional thinking control appears during separate activation capture when supported. A generated channel marker terminates visible decoding. This route does not implement tools or multimodal inputs.
- Both [the original](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF) and [the comparison file](https://huggingface.co/SC117/gemma-4-E4B-it-heretic-QAT-GGUF) yielded the same formatted token IDs on all 2,076 recorded prompts, including answer options. A test adapter had a maximum logit effect of 0.3845 and a reset discrepancy of zero. The nine compatibility tests pass with `.venv/bin/python -m pytest -q tests/test_gemma4.py`.
- Other sizes, prompt formats and quantizations need separate checks. Test the original before fitting an edit. Missing channel markers or unrecognized tokenization can make comparisons misleading. A successful export only indicates that a file was built and verified.
