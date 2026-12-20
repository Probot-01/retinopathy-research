"""The only script allowed to read test splits.

Every call is appended to results/final_eval_log.txt with a timestamp, so the
paper can state exactly how many times the test sets were looked at.
The evaluation logic is added in Phase 2 (Days 4-7); this file only provides
the gate and the log.
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["NETRASETU_FINAL_EVAL"] = "1"

from netra.guard import load_split  # noqa: E402


def log_access(note: str) -> None:
    log = ROOT / "results" / "final_eval_log.txt"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()}  {note}\n")


def main() -> None:
    note = " ".join(sys.argv[1:]) or "no note given"
    log_access(note)
    test = load_split("test")
    print(f"test rows available: {len(test)} across {test['domain'].nunique()} datasets")


if __name__ == "__main__":
    main()
