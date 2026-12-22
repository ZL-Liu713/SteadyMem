#!/usr/bin/env python3
"""E3 data: generate the RULER subset (<= 4k) with RULER's own generators and task settings.

Tasks follow third_party/RULER/scripts/synthetic.yaml verbatim:
  niah_multikey_1  niah, essay haystack, 4 keys / 1 value / 1 query
  niah_multivalue  niah, essay haystack, 1 key / 4 values / 1 query
  vt               variable_tracking, noise haystack, 1 chain / 4 hops
Variable tracking is the one that matches this project's question directly: it asks which
variables hold a value after a chain of reassignments.

Tokenizer is this study's own (hf, 32k Llama-2 vocab), so the 4096-token budget is measured
in the same units every arm was pretrained on.

    python scripts/fair/make_ruler.py --num-samples 200 --out runs/fair/ruler
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / 'third_party/RULER/scripts/data/synthetic'
TOKENIZER = ROOT / 'models/KDA-Sigmoid-1.3B-100B'

# (name, generator script, extra args) exactly as synthetic.yaml defines them
TASKS = {
    'niah_multikey_1': ('niah.py', ['--type_haystack', 'essay', '--type_needle_k', 'words',
                                    '--type_needle_v', 'numbers', '--num_needle_k', '4',
                                    '--num_needle_v', '1', '--num_needle_q', '1']),
    'niah_multivalue': ('niah.py', ['--type_haystack', 'essay', '--type_needle_k', 'words',
                                    '--type_needle_v', 'numbers', '--num_needle_k', '1',
                                    '--num_needle_v', '4', '--num_needle_q', '1']),
    'vt':              ('variable_tracking.py', ['--type_haystack', 'noise',
                                                 '--num_chains', '1', '--num_hops', '4']),
}
TOKENS_TO_GENERATE = {'niah_multikey_1': 128, 'niah_multivalue': 128, 'vt': 30}
GEN_TASK = {'niah_multikey_1': 'niah', 'niah_multivalue': 'niah', 'vt': 'variable_tracking'}


def task_template(gen_task):
    """RULER's prepare.py builds --template as task_template + answer_prefix for a base model
    (Templates['base'] is the identity). The generators require it: --template defaults to an
    empty string, which silently yields empty prompts and a divide-by-zero in the length search."""
    import importlib.util
    p = SYN / 'constants.py'
    spec = importlib.util.spec_from_file_location('ruler_data_constants', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = m.TASKS[gen_task]
    return cfg['template'] + cfg.get('answer_prefix', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-samples', type=int, default=200)
    ap.add_argument('--max-seq-length', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=2026113001)
    ap.add_argument('--out', default=str(ROOT / 'runs/fair/ruler'))
    ap.add_argument('--tasks', nargs='*', default=list(TASKS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.tasks:
        script, extra = TASKS[name]
        if (out / name / 'validation.jsonl').exists():
            print('exists', name)
            continue
        cmd = [sys.executable, script,
               '--save_dir', str(out.resolve()),   # the generators run from their own dir
               '--save_name', name,
               '--tokenizer_path', str(TOKENIZER), '--tokenizer_type', 'hf',
               '--max_seq_length', str(a.max_seq_length),
               '--tokens_to_generate', str(TOKENS_TO_GENERATE[name]),
               '--num_samples', str(a.num_samples), '--random_seed', str(a.seed),
               '--template', task_template(GEN_TASK[name]),
               '--remove_newline_tab', *extra]
        print('>>', name, flush=True)
        # the generators import sibling modules by bare name, so they must run from their own dir
        r = subprocess.run(cmd, cwd=str(SYN))
        if r.returncode != 0:
            raise SystemExit(f'{name} failed with {r.returncode}')
    for name in a.tasks:
        p = out / name / 'validation.jsonl'      # the generators write save_dir/<name>/<subset>.jsonl
        print(name, sum(1 for _ in p.open()) if p.exists() else 0, 'samples')


if __name__ == '__main__':
    main()
