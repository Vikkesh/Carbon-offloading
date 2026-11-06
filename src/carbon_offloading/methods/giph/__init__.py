"""GiPH (Hu et al., MLSys 2023) with our changes (docs/SCOPE.md 6.2), around its unmodified learning code
(third_party/giph, uidmice/placement-rl@427cace). Runs in GiPH's Python 3.8 environment (.venv-giph)."""
import os

os.environ.setdefault("DGLBACKEND", "pytorch")  # otherwise DGL writes ~/.dgl/config.json on first import
