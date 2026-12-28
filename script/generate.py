"""Generate text with a published ALIF model.

Usage: python scripts/generate.py --repo Mateenkhan1122/alif-urdu-01-100m --prompt "..."
"""
import argparse
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from model import ALIF, Cfg  # noqa: E402

TOKENIZER_REPO = "Mateenkhan1122/alif-tokenizer"


def find_weights(repo):
    files = [f for f in list_repo_files(repo) if f.endswith(".safetensors")]
    if not files:
        sys.exit(f"No .safetensors file in {repo}; see its model card.")
    for wanted in ("model.safetensors", "final_fp16.safetensors"):
        for f in files:
            if f.endswith(wanted):
                return f
    return sorted(files)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(hf_hub_download(TOKENIZER_REPO, "tokenizer.json"))
    eos = tok.token_to_id("</s>")
    weights = load_file(hf_hub_download(a.repo, find_weights(a.repo)))
    model = ALIF(Cfg())
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in weights.items()}, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    model.to(device).eval()

    ids = torch.tensor([tok.encode(a.prompt, add_special_tokens=False).ids], device=device)
    with torch.no_grad():
        for _ in range(a.max_new_tokens):
            logits = model(ids[:, -2048:])[0, -1]  # trained on 2048-token sequences
            probs = torch.softmax(logits / max(a.temperature, 1e-5), dim=-1)
            nxt = torch.multinomial(probs, 1)
            if nxt.item() == eos:
                break
            ids = torch.cat([ids, nxt[None]], dim=1)
    print(tok.decode(ids[0].tolist()))


if __name__ == "__main__":
    main()
