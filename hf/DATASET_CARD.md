---
language:
- ur
tags:
- pretraining
- text
---
<!-- Copy into the dataset's README.md on Hugging Face. Set `language` (ur / ar / en) and edit the CAPITAL placeholders. -->

# DATASET_NAME

Cleaned, deduplicated text built with the [MK Enterprise AI data pipelines](https://github.com/mateenkhan989/mk-data-pipelines).

- **Pipeline notebook:** NOTEBOOK_PATH
- **Sources:** SOURCE_DATASETS (their licenses and terms apply)
- **Format:** JSONL

## Load

```python
from datasets import load_dataset

ds = load_dataset("Mateenkhan1122/DATASET_NAME", split="train", streaming=True)
print(next(iter(ds)))
```
