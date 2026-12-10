#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Dict, Tuple

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

PHASE3_STAGES: Dict[str, Tuple[str, str]] = {
    "law_figure": (
        "scry.frozen_study.experiments.phase3.exp_p3_law_figure",
        "4-size Read-vs-Write law: D2, E1, C2 2-shot/forced-choice, E3 fixed, A2 forced thinking dose",
    ),
    "second_read": (
        "scry.frozen_study.experiments.phase3.exp_p3_second_read_pushed",
        "B2 depth-20, BGE-M3 & context-stuffing controls, small models + GDN, G2b external query readout",
    ),
    "eviction_router": (
        "scry.frozen_study.experiments.phase3.exp_p3_eviction_and_router",
        "k=20 eviction vs lexical overlap control + live 4-passage D2 sufficiency router",
    ),
    "cpu_reruns": (
        "scry.frozen_study.experiments.phase3.exp_p3_cpu_reruns",
        "CPU reruns: G1 standard-400 ListNet (4 sizes) & E2 last-k-lines BM25 control",
    ),
    "solo_timing": (
        "scry.frozen_study.experiments.phase3.exp_p3_solo_timing",
        "Idle-GPU solo median/mean/p90 latency benchmark (B2 d10/d20, D2, E2, BGE-M3)",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Experiment Suite Dispatcher")
    ap.add_argument("--list", action="store_true", help="List available Phase 3 stages and exit")
    ap.add_argument("--stage", choices=list(PHASE3_STAGES.keys()), help="Stage to execute")
    ap.add_argument("stage_args", nargs=argparse.REMAINDER, help="Arguments forwarded after `--` to the stage runner")
    args = ap.parse_args()

    if args.list or not args.stage:
        print("Available Phase 3 stages:")
        for k, (mod, desc) in PHASE3_STAGES.items():
            print(f"  {k:18s} -> {desc} ({mod})")
        return

    mod_name, _ = PHASE3_STAGES[args.stage]
    mod = importlib.import_module(mod_name)
    fwd = list(args.stage_args)
    if fwd and fwd[0] == "--":
        fwd = fwd[1:]
    sys.argv = [mod_name] + fwd
    mod.main()


if __name__ == "__main__":
    main()
