# Training — ALIF-100M-MoE (23 runs)

Colab notebooks that train 23 small Mixture-of-Experts language models from scratch, one per data split. All runs share the same code, architecture and initialization seed; only the run name, data folder and token target differ.

Results are on Hugging Face: [Mateenkhan1122](https://huggingface.co/Mateenkhan1122) · [tokenizer](https://huggingface.co/Mateenkhan1122/alif-tokenizer)

## The 23 runs

| Run | Notebook | Model on Hugging Face | Token target |
|---|---|---|---|
| R01 | [urdu_01](urdu/ALIF_R01_urdu_01_100M.ipynb) | [alif-urdu-01-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-01-100m) | 625M |
| R02 | [urdu_02](urdu/ALIF_R02_urdu_02_100M.ipynb) | [alif-urdu-02-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-02-100m) | 625M |
| R03 | [urdu_03](urdu/ALIF_R03_urdu_03_100M.ipynb) | [alif-urdu-03-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-03-100m) | 625M |
| R04 | [urdu_04](urdu/ALIF_R04_urdu_04_100M.ipynb) | [alif-urdu-04-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-04-100m) | 625M |
| R05 | [urdu_05](urdu/ALIF_R05_urdu_05_100M.ipynb) | [alif-urdu-05-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-05-100m) | 625M |
| R06 | [urdu_06](urdu/ALIF_R06_urdu_06_100M.ipynb) | [alif-urdu-06-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-06-100m) | 625M |
| R07 | [urdu_07](urdu/ALIF_R07_urdu_07_100M.ipynb) | [alif-urdu-07-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-07-100m) | 625M |
| R08 | [urdu_08](urdu/ALIF_R08_urdu_08_100M.ipynb) | [alif-urdu-08-100m](https://huggingface.co/Mateenkhan1122/alif-urdu-08-100m) | 625M |
| R09 | [arabic_01](arabic/ALIF_R09_arabic_01_100M.ipynb) † | [alif-arabic-01-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-01-100m) | 625M |
| R10 | [arabic_02](arabic/ALIF_R10_arabic_02_100M.ipynb) | [alif-arabic-02-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-02-100m) | 625M |
| R11 | [arabic_03](arabic/ALIF_R11_arabic_03_100M.ipynb) | [alif-arabic-03-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-03-100m) | 625M |
| R12 | [arabic_04](arabic/ALIF_R12_arabic_04_100M.ipynb) | [alif-arabic-04-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-04-100m) | 625M |
| R13 | [arabic_05](arabic/ALIF_R13_arabic_05_100M.ipynb) | [alif-arabic-05-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-05-100m) | 625M |
| R14 | [arabic_06](arabic/ALIF_R14_arabic_06_100M.ipynb) | [alif-arabic-06-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-06-100m) | 625M |
| R15 | [arabic_07](arabic/ALIF_R15_arabic_07_100M.ipynb) | [alif-arabic-07-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-07-100m) | 625M |
| R16 | [arabic_08](arabic/ALIF_R16_arabic_08_100M.ipynb) | [alif-arabic-08-100m](https://huggingface.co/Mateenkhan1122/alif-arabic-08-100m) | 625M |
| R17 | [english_01](english/ALIF_R17_english_01_100M.ipynb) † | [alif-english-01-100m](https://huggingface.co/Mateenkhan1122/alif-english-01-100m) | 500M |
| R18 | [code_01](code/ALIF_R18_code_01_100M.ipynb) | [alif-code-01-100m](https://huggingface.co/Mateenkhan1122/alif-code-01-100m) | 500M |
| R19 | [code_02](code/ALIF_R19_code_02_100M.ipynb) | [alif-code-02-100m](https://huggingface.co/Mateenkhan1122/alif-code-02-100m) | 500M |
| R20 | [math_01](math/ALIF_R20_math_01_100M.ipynb) | [alif-math-01-100m](https://huggingface.co/Mateenkhan1122/alif-math-01-100m) | 500M |
| R21 | [math_02](math/ALIF_R21_math_02_100M.ipynb) | [alif-math-02-100m](https://huggingface.co/Mateenkhan1122/alif-math-02-100m) | 500M |
| R22 | [reasoning_01](reasoning/ALIF_R22_reasoning_01_100M.ipynb) | [alif-reasoning-01-100m](https://huggingface.co/Mateenkhan1122/alif-reasoning-01-100m) | 500M |
| R23 | [cyber_01](cybersecurity/ALIF_R23_cyber_01_100M.ipynb) | [alif-cyber-01-100m](https://huggingface.co/Mateenkhan1122/alif-cyber-01-100m) | 100M |

† Recreated from the shared training template; the original notebook file for this run is not included.

## Architecture

| Item | Value |
|---|---|
| Parameters | 98,550,272 (about 61M active per token) |
| Layers / hidden size | 12 / 512 |
| Attention | 8 query heads, 2 key-value heads, RoPE (theta 500,000) |
| Global layers | 3, 7, 11 (0-based); the others use a 4096-token sliding window |
| Experts per layer | 1 shared (always on) + 6 routed, top 2 chosen per token |
| Expert type | SwiGLU, intermediate size 512 |
| Vocabulary | 48,000, input and output embeddings tied |
| Norm | RMSNorm |

| Component | Parameters |
|---|---|
| Experts | 66,060,288 |
| Token embedding | 24,576,000 |
| Attention | 7,864,320 |
| Routers | 36,864 |
| Normalization | 12,800 |

Training sequences are 2048 tokens, shorter than the 4096 window, so the sliding window never limits attention during training.

## Training settings

| Setting | Value |
|---|---|
| Sequence length | 2048 |
| Tokens per optimizer step | 131,072 (micro-batch chosen from GPU memory) |
| Steps | about 4,769 (625M), 3,815 (500M), 763 (100M) |
| Optimizer | AdamW, betas 0.9 / 0.95, weight decay 0.1 |
| Learning rate | 6e-4 peak, 200 warm-up steps, cosine down to 10% |
| Gradient clipping | 1.0 |
| Precision | bf16 where supported, otherwise fp16 with loss scaling |
| Loss | cross-entropy + 0.01 × router load-balancing loss |
| Seed | 1234 in every run, so all models start from the same weights |

## Data

Each run reads one Google Drive folder (subfolders included), in file-name order.

- Formats: `.jsonl`, `.json`, `.parquet`, `.csv`, `.txt` (also gzipped), pre-tokenized `.npy` / `.bin`, and the `MKB1` `.bin.gz` shards from the [data pipelines](../README.md#shards-checkpoints-and-resume).
- A `text`-like field is used if present. Otherwise fields such as instruction and answer are joined with newlines.
- Every document is tokenized with [alif-tokenizer](https://huggingface.co/Mateenkhan1122/alif-tokenizer), ended with `</s>`, and packed into fixed-length sequences.

The published [datasets](../README.md#datasets) can be used as input. How they were split across runs is not part of these notebooks, so give each run its own folder.

## How to run

1. In Google Drive, create three folders: one for the **tokenizer** (put `tokenizer.json` from [alif-tokenizer](https://huggingface.co/Mateenkhan1122/alif-tokenizer) in it), one for **model output**, and one for this run's **data**.
2. Open the notebook in Colab and choose a GPU runtime (A100 or L4 recommended).
3. Paste the folder IDs into `SOURCES`, `TOKENIZER_FOLDER_ID` and `MODEL_ROOT_FOLDER_ID`. A folder ID is the last part of its Drive URL.
4. **Run all**, and allow Drive access. You need edit access to the output folder.
5. If Colab disconnects, **Run all** again. Training resumes from the last checkpoint.

## Checkpoints and resume

- About every 10M tokens, the model (bf16, about 197 MB) and a `<run>_carry.json` file are uploaded in the background.
- The carry file stores the step, token count, data position and unused tokens.
- Older model checkpoints of the same run are **permanently deleted** after the new one is uploaded.
- Optimizer state is not saved. After a restart there is a 50-step re-warm-up.
- When training finishes, `<run>_final_fp16.safetensors` is written.

## Use a trained model

```bash
pip install -r training/requirements.txt
python scripts/generate.py --repo Mateenkhan1122/alif-urdu-01-100m --prompt "پاکستان"
```

[`model.py`](model.py) contains the `ALIF` class.

## Limitations

- Token targets are goals. **A run also ends, and saves a final model, if its data runs out.** Check the `DONE: …M tokens` line of each run for the real number.
- These are small base models with no instruction tuning or safety alignment. They can produce false, repetitive or offensive text.
- Each model is trained for one category.
- No benchmark results are included.

## License

Code: MIT. The model repositories are released under CC BY 4.0; the terms of the training data sources also need to be considered ([data licenses](../README.md#licenses)).
