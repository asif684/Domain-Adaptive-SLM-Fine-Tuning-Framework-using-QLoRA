# SLMForge

**A plug-and-play, config-driven toolkit for fine-tuning any Small Language Model (SLM) with LoRA, powered by Unsloth.**

SLMForge wraps the full fine-tuning workflow (model loading, LoRA setup, dataset formatting, training, and saving) into one clean, object-oriented pipeline. Swap the model name and dataset name in a single config, and run the whole thing on a free Google Colab GPU.

---

## Features

- **Any SLM, one config**: works with Unsloth-supported models such as Phi-3, Gemma 3, Llama, Qwen and Mistral
- **4-bit QLoRA training**: fits on a free Colab T4 GPU
- **Auto dataset formatting**: detects and converts common dataset schemas into a single training format
- **Custom domain datasets**: includes a flexible formatter for instruction/QA datasets (for example, pharma)
- **Clean OOP design**: `FineTuneConfig` dataclass plus `UnslothFineTuner` pipeline class
- **Flexible saving**: LoRA adapters by default, optional merged FP16 model
- **Reproducible**: fixed seeds and pinned library versions

---

## Supported Dataset Formats

| Format | Example dataset | Detected by |
|---|---|---|
| Alpaca | `tatsu-lab/alpaca` | Dataset name / `instruction` + `output` columns |
| Dolly | `databricks/databricks-dolly-15k` | Dataset name |
| ShareGPT / Chat | `anon8231489123/ShareGPT_Vicuna_unfiltered` | `conversations` or `messages` column |
| OpenAssistant | `OpenAssistant/oasst1` | Dataset name (`text` or chat) |
| Pharma / custom QA | `sunny199/pharma-instruction-data` | `instruction/output`, `question/answer`, `prompt/completion`, or `input/output` |
| Plain text | any dataset with a `text` column | Fallback |

If the dataset name is unknown, the formatter falls back to inspecting the column names automatically.

---

## Project Structure

```
SLMForge/
├── finetune_any_SLM.ipynb   # Main notebook (install, pipeline classes, run)
└── README.md
```

Inside the notebook:

| Section | Purpose |
|---|---|
| Install | Installs PyTorch (CUDA 12.8), Unsloth, Transformers, Datasets, TRL |
| `FineTuneConfig` | Dataclass holding all model, dataset, training, and LoRA settings |
| `UnslothFineTuner` | Pipeline class: `load_model()`, `load_dataset()`, `format_dataset()`, `train()`, `save()`, `run()` |
| Run | Example config and one-line execution |

---

## Getting Started

### 1. Open in Google Colab
Upload `finetune_any_SLM.ipynb` to [Google Colab](https://colab.research.google.com) and enable a GPU:
**Runtime → Change runtime type → GPU**

### 2. Install dependencies
Run the first cell. It installs:

```bash
pip install -U torch torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu128
pip install -U unsloth
pip install -U transformers==4.56.2 datasets==4.3.0
pip install -U --no-deps trl==0.22.2
```

### 3. Configure and run

```python
cfg = FineTuneConfig(
    model_name="unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    dataset_name="sunny199/pharma-instruction-data",
    split="train",
    lora_save_path="phi3_pharma_lora",
    output_dir="phi3_outputs",
    epochs=1,
    per_device_bs=2,
    grad_acc_steps=4,
    lr=2e-5,
    max_seq_length=4096,
    save_merged=False,
)

trainer = UnslothFineTuner(cfg)
trainer.run()
```

### Try a different model or dataset

```python
cfg = FineTuneConfig(
    model_name="unsloth/gemma-3-1b-it-bnb-4bit",
    dataset_name="tatsu-lab/alpaca",
)
UnslothFineTuner(cfg).run()
```

---

## Configuration Reference

| Group | Parameter | Default | Description |
|---|---|---|---|
| Model | `model_name` | required | Hugging Face / Unsloth model ID |
| | `load_in_4bit` | `True` | 4-bit quantized loading (QLoRA) |
| | `max_seq_length` | `4096` | Maximum context length |
| | `dtype` | `None` | Auto-detect precision |
| Dataset | `dataset_name` | `tatsu-lab/alpaca` | HF dataset ID or local path |
| | `split` | `train` | Dataset split |
| | `seed` | `3407` | Random seed |
| Training | `per_device_bs` | `2` | Batch size per device |
| | `grad_acc_steps` | `4` | Gradient accumulation steps |
| | `epochs` | `1` | Number of epochs |
| | `lr` | `2e-5` | Learning rate |
| | `warmup_ratio` | `0.1` | Warmup fraction |
| | `packing` | `True` | Pack short samples for efficiency |
| LoRA | `lora_r` | `32` | LoRA rank |
| | `lora_alpha` | `32` | LoRA scaling factor |
| | `lora_dropout` | `0.0` | LoRA dropout |
| | `target_modules` | q, k, v, o, gate, up, down proj | Layers to adapt |
| | `use_gc` | `False` | Gradient checkpointing |
| Saving | `lora_save_path` | `lora_adapters` | Where adapters are saved |
| | `save_merged` | `False` | Also save merged FP16 model |
| | `merged_save_path` | `merged_fp16_model` | Merged model output path |

---

## How It Works

```
Config → Load 4-bit model → Attach LoRA adapters → Load dataset
      → Auto-format to text → SFT training (8-bit AdamW) → Save adapters (+ optional merged model)
```

1. **Load model**: Unsloth's `FastLanguageModel` loads the base model in 4-bit.
2. **Attach LoRA**: trainable low-rank adapters are added to the attention and MLP projection layers.
3. **Load and format data**: the dataset is shuffled and converted into a single `text` column with an EOS token.
4. **Train**: TRL's `SFTTrainer` with packing and the 8-bit AdamW optimizer.
5. **Save**: LoRA adapters and tokenizer are saved, with an optional merged FP16 model.

---

## Output

After training you get:

- `<lora_save_path>/`: LoRA adapter weights and tokenizer (lightweight, a few hundred MB at most)
- `<merged_save_path>/`: full merged FP16 model (only if `save_merged=True`)
- `<output_dir>/`: training checkpoints and logs

---

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (a free Colab T4 works for 1B to 4B models)
- Libraries: `torch`, `unsloth`, `transformers==4.56.2`, `datasets==4.3.0`, `trl==0.22.2`, `peft`

---

## Roadmap

- [ ] Add inference and evaluation cell for testing the fine-tuned model
- [ ] Export to GGUF for local use (Ollama / llama.cpp)
- [ ] Push adapters to the Hugging Face Hub
- [ ] Add support for chat-template based formatting
- [ ] Add training-loss plots and metrics

---

## Acknowledgements

- [Unsloth](https://github.com/unslothai/unsloth) for fast, memory-efficient fine-tuning
- [Hugging Face](https://huggingface.co) for Transformers, Datasets, PEFT, and TRL

---

## License

Released under the MIT License. Check the license of each base model and dataset you use.