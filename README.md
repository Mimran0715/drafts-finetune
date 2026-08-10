<h1 align="center">Creative Writing Fine-Tune: Llama3.0 </h1>

This project contains a Colab-oriented notebook for fine-tuning Llama 3 8B to produce grounded, physically plausible creative writing. It uses [Unsloth](https://unsloth.ai/) and LoRA to train on the synthetic [Creative-Writing-High-Quality-1300x](https://huggingface.co/datasets/Crownelius/Creative-Writing-High-Quality-1300x) dataset. The model is available on HuggingFace: https://huggingface.co/mimran8971/llama-3-crownelius-writing.

The training data applies a “Think Before You Write” approach: examples can include a stage-blocking plan before the narrative so the model learns to reason about scene constraints, physical action, and psychological consistency instead of relying primarily on decorative prose. 

## Notebook

Open [`drafts_finetune_updated.ipynb`](drafts_finetune_updated.ipynb) in Google Colab, select a GPU runtime, and run the cells from top to bottom.

The notebook:

- Installs pinned versions of Unsloth, Transformers, TRL, and related dependencies.
- Loads `unsloth/llama-3-8b-Instruct-bnb-4bit` with a 2,048-token context window and 4-bit quantization.
- Adds rank-16 LoRA adapters to the attention and MLP projection layers.
- Enriches each dataset instruction with its schema, constraints, scene modifier, and expected output format.
- Applies prompt dropout so training mixes full framework examples, simplified constraint-focused examples, and narrative-only outputs.
- Formats examples with the Llama 3 chat template and a hybrid system-message strategy: approximately 85% use the production writing-companion prompt and 15% use the dataset-provided system prompt.
- Runs a chat-template sanity check before training.
- Fine-tunes for 60 steps by default with an effective batch size of 8, an `adamw_8bit` optimizer, and a `2e-4` learning rate.
- Saves the LoRA adapter and tokenizer locally and exports Q4_K_M and Q8_0 GGUF variants for Ollama or another compatible runtime.

## Requirements

- A CUDA-capable GPU runtime; Google Colab is the intended environment.
- Enough storage for the base model, training artifacts, and optional GGUF exports. The Q8 export is substantially larger than Q4_K_M (the notebook notes roughly 8–9 GB).
- Internet access to install dependencies and download the model and dataset.

The base model and dataset are downloaded from Hugging Face. Authentication may be required if their access policies change.

## Training configuration

The default run is intentionally short and is useful for validating the pipeline:

| Setting | Value |
| --- | --- |
| Base model | `unsloth/llama-3-8b-Instruct-bnb-4bit` |
| Maximum sequence length | 2,048 |
| LoRA rank / alpha | 16 / 16 |
| Batch size | 2 per device |
| Gradient accumulation | 4 steps |
| Training steps | 60 |
| Learning rate | `2e-4` |
| Optimizer | `adamw_8bit` |
| Output directory | `outputs` |

For a longer training run, replace `max_steps = 60` with an appropriate epoch-based configuration such as the commented `num_train_epochs` setting. Review GPU memory, training time, and output quality before increasing the run length.

## Outputs

Running the save and export cells creates:

- `llama3.1_writing/` — LoRA adapter and tokenizer files, followed by a Q4_K_M GGUF when the export cell is run.
- `llama3.1_writing_q8/` — the Q8_0 GGUF export.
- `outputs/` — trainer checkpoints and training artifacts.

Before running the Colab download cells, inspect the directory listings printed by the notebook. Unsloth commonly writes the GGUF files as `unsloth.Q4_K_M.gguf` and `unsloth.Q8_0.gguf`, but the generated filenames should be verified before download.

## Inference

The notebook includes commented inference examples built around a Drafts-style writing request containing folder context, the current document, and cursor context. Uncomment and adapt those cells to test the trained adapter. Keep the inference system prompt and tokenizer chat template aligned with the formatting used during training.

## Credits

The workflow is based in part on Unsloth’s [Llama 3 Ollama notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3_(8B)-Ollama.ipynb) and [fine-tuning tutorial](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/tutorial-how-to-finetune-llama-3-and-use-in-ollama).
