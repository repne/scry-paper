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

PHASE2_STAGES: Dict[str, Tuple[str, str]] = {
    "pass0_a1_a2": (
        "scry.frozen_study.experiments.phase2.exp_batch1_pass0_a1_a2",
        "Pass-0 cache extraction + A1 Read/Write size ladder + A2 baseline",
    ),
    "a4_b0_b1_f2_b2": (
        "scry.frozen_study.experiments.phase2.exp_batch1_a4_b0_b1_f2_b2",
        "A4 decay dial, B0 distractor tax, B1 KV eviction, F2 state-only GDN, B2 second read",
    ),
    "d2_e1_e4": (
        "scry.frozen_study.experiments.phase2.exp_batch2_d2_e1_e4",
        "D2 sufficiency detection, E1 SWE-bench issue->symbol, E4 answer-support read",
    ),
    "f1_f3_f4_b3": (
        "scry.frozen_study.experiments.phase2.exp_batch2_f1_f3_f4_b3",
        "F1 thinking in a branch, F3 state composition, F4 attention notes, B3 logit bias",
    ),
    "c2_e3_f5_e2": (
        "scry.frozen_study.experiments.phase2.exp_batch3_generators_c2_e3_f5_e2",
        "C2 spec vs draft, E3 trajectory pointer, F5 write gate, E2 RepoBench-R",
    ),
    "train_g2_g3": (
        "scry.frozen_study.experiments.phase2.exp_batch4_train_g2_g3",
        "G1 10K feature dump, G2 branch-only LoRA, G3 splice tax + adapter",
    ),
    "cpu_suite": (
        "scry.frozen_study.experiments.phase2.exp_cpu_suite",
        "CPU evaluations: A3 GDN adjoint read, C1 question-side, D1 cascade, F6 bridge cache, G1 curve",
    ),
    "h_controller": (
        "scry.frozen_study.experiments.phase2.exp_final_h_controller",
        "H combined controller comparison (CPU)",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Experiment Suite Dispatcher")
    ap.add_argument("--list", action="store_true", help="List available Phase 2 stages and exit")
    ap.add_argument("--stage", choices=list(PHASE2_STAGES.keys()), help="Stage to execute")
    ap.add_argument("stage_args", nargs=argparse.REMAINDER, help="Arguments forwarded after `--` to the stage runner")
    args = ap.parse_args()

    if args.list or not args.stage:
        print("Available Phase 2 stages:")
        for k, (mod, desc) in PHASE2_STAGES.items():
            print(f"  {k:18s} -> {desc} ({mod})")
        return

    mod_name, _ = PHASE2_STAGES[args.stage]
    mod = importlib.import_module(mod_name)
    fwd = list(args.stage_args)
    if fwd and fwd[0] == "--":
        fwd = fwd[1:]
    sys.argv = [mod_name] + fwd
    mod.main()


if __name__ == "__main__":
    main()
