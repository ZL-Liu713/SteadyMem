"""Phase-2 controlled comparison (docs/PLAN_FAIR_COMPARISON_20261126.md).

Importing this package puts the ComplexKDA fla fork ahead of any other fla, as
steadymem.dev does: the KDA-family layers and every baseline come from one tree.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLA_FORK = ROOT / 'third_party/ComplexKDA-improvement'
if str(FLA_FORK) not in sys.path:
    sys.path.insert(0, str(FLA_FORK))
