"""Adds every sibling pipeline folder under blueprint_generation/, plus
scripts/lean/ (for dependency_overlap_metrics.py, still used by a few
pipelines here), to sys.path -- so scripts in different subfolders can keep
bare-importing each other exactly as when they all lived in one flat
directory."""
import sys
from pathlib import Path

_BG_ROOT = Path(__file__).resolve().parent
for _sub in sorted(_BG_ROOT.iterdir()):
    if _sub.is_dir() and not _sub.name.startswith("_"):
        p = str(_sub)
        if p not in sys.path:
            sys.path.insert(0, p)
_legacy = str(_BG_ROOT.parent / "lean")
if _legacy not in sys.path:
    sys.path.insert(0, _legacy)
