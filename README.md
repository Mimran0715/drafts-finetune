# Creative Writing Fine-Tune

This workspace contains a Colab-ready notebook for fine-tuning a small Hugging Face chat model for creative writing with LoRA.

Open `creative_writing_finetune_colab.ipynb` in Google Colab, switch the runtime to a GPU, and run the cells from top to bottom.

The notebook uses:

- `Qwen/Qwen2.5-0.5B-Instruct` as the default free-tier-friendly base model.
- Hugging Face `transformers`, `datasets`, `peft`, and `trl`.
- LoRA adapters so you do not need to train or save a full model.
- A small starter dataset plus an optional `creative_examples.jsonl` upload path for your own examples.

For better results, replace the starter examples with 50-300 examples that you wrote or have permission to use. Each JSONL row should look like this:

```json
{"prompt": "Write a scene about a winter market at closing time.", "completion": "Your ideal answer in the target voice..."}
```

