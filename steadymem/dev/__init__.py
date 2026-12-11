"""Development-track probes (unblinded train/D splits only). Not frozen-protocol scoring.

Importing this package puts the ComplexKDA fla fork (the kernels the KDA
checkpoints were trained with) ahead of the upstream editable fla install.
"""
import sys
from pathlib import Path

FLA_FORK = Path(__file__).resolve().parents[2] / 'third_party/ComplexKDA-improvement'
if str(FLA_FORK) not in sys.path:
    sys.path.insert(0, str(FLA_FORK))
