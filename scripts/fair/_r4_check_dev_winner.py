import json, sys, time
from pathlib import Path

arm_prefix = sys.argv[1]  # "kda-hybrid-2B" or "steadyslot-kda"
base_dev = Path(sys.argv[2])  # existing 1.5e-4 summary.json path
diag_dir = Path("runs/fair/eval/B13-dev-diag")

paths = {
    "7.5e-5": diag_dir / f"{arm_prefix}-lr7.5e-5-s384/summary.json",
    "1.5e-4": base_dev,
    "3e-4": diag_dir / f"{arm_prefix}-lr3e-4-s384/summary.json",
    "6e-4": diag_dir / f"{arm_prefix}-lr6e-4-s384/summary.json",
}

# Wait briefly if a sibling Wave-1 job is still finishing
deadline = time.time() + 1800
while time.time() < deadline:
    if all(p.exists() for p in paths.values()):
        break
    time.sleep(15)

def score_13k(p: Path) -> float:
    d = json.loads(p.read_text())["headline"]["by_load_gap"]
    return sum(d[f"K{K}_gap{g}"]["joint_update_t2"] for K in (2, 4, 6, 8) for g in (1024, 2048, 3072)) / 12.0

scores = {k: score_13k(p) for k, p in paths.items() if p.exists()}
best_lr = max(scores, key=lambda k: scores[k])
print(f"[DEV-GATE] {arm_prefix} B13-dev 1-3k Joint: {scores} -> dev_winner={best_lr}", flush=True)
sys.exit(0 if best_lr == "6e-4" else 1)
