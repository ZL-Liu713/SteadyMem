#!/usr/bin/env python3
"""Tokenize FineWeb-Edu parquet shards with the Llama-2 tokenizer (the KDA/CKDA 1.3B
models' tokenizer): ids of each document, then EOS=2, no BOS. One uint16 .bin per shard.

The last shard taken is the validation shard (first VALID_TOKENS tokens of it are used).
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / 'models/KDA-Sigmoid-1.3B-100B'
HELLO, EOS, VOCAB = [15043, 3186, 29889], 2, 32000


def load_tok():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    got = tok(['Hello world.'], add_special_tokens=False)['input_ids'][0]
    assert len(tok) == VOCAB and list(got) == HELLO and tok.eos_token_id == EOS, (len(tok), got, tok.eos_token_id)
    return tok


def one(args):
    src, dst = args
    if Path(dst).exists() and Path(dst + '.json').exists():
        return json.loads(Path(dst + '.json').read_text())
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import pyarrow.parquet as pq
    tok = load_tok()
    pf = pq.ParquetFile(src)
    docs = tokens = 0
    with open(dst + '.tmp', 'wb') as f:
        for batch in pf.iter_batches(batch_size=2048, columns=['text']):
            texts = batch.column('text').to_pylist()
            ids = tok(texts, add_special_tokens=False)['input_ids']
            buf = np.fromiter((t for d in ids for t in (*d, EOS)), dtype=np.uint16)
            f.write(buf.tobytes()); docs += len(texts); tokens += len(buf)
    os.replace(dst + '.tmp', dst)
    meta = {'src': src, 'docs': docs, 'tokens': tokens}
    Path(dst + '.json').write_text(json.dumps(meta))
    print(json.dumps(meta), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    load_tok()
    taken = json.loads((Path(a.raw) / 'manifest.json').read_text())['taken']
    jobs = [(str(Path(a.raw) / f), str(out / (Path(f).stem + '.bin'))) for f in taken]
    with Pool(a.workers) as p:
        metas = p.map(one, jobs, chunksize=1)
    (out / 'manifest.json').write_text(json.dumps({'tokenizer': str(TOKENIZER), 'eos': EOS, 'bos': None, 'dtype': 'uint16',
                                                   'shards': metas, 'train_shards': [m['src'] for m in metas[:-1]],
                                                   'valid_shard': metas[-1]['src'],
                                                   'total_tokens': sum(m['tokens'] for m in metas)}, indent=1))
    print('total', sum(m['tokens'] for m in metas))


if __name__ == '__main__':
    main()
