"""Read MKB1 shards (.bin.gz): MKB1 | u32 n_docs | n x (u32 len | utf-8 text), gzipped.

Usage: python scripts/read_shard.py path/to/English_main_000001.bin.gz [--jsonl out.jsonl]
"""
import argparse
import gzip
import json
import struct


def read_shard(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"MKB1":
        raise ValueError("not an MKB1 shard")
    n, pos, docs = struct.unpack_from("<I", raw, 4)[0], 8, []
    for _ in range(n):
        size = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        docs.append(raw[pos:pos + size].decode("utf-8"))
        pos += size
    return docs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("--jsonl", help="export all documents to this JSONL file")
    a = ap.parse_args()
    docs = read_shard(a.shard)
    print(f"{len(docs):,} documents")
    if a.jsonl:
        with open(a.jsonl, "w", encoding="utf-8") as out:
            for d in docs:
                out.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
        print("written:", a.jsonl)
    elif docs:
        print(docs[0][:500])
