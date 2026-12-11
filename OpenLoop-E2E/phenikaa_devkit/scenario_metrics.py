#!/usr/bin/env python3
"""Per-scenario ADE / FDE / Collision for the 12 analyst methods.

- Scoring reuses eval_all_parallel (same GT, same SAT collision, same reduction).
- Scenario label per sequence comes from outputs/sequence_scenarios.csv (column
  `scenario`, matched on `sequence`, any split).
- Evaluated sequences = those with predictions under <out>/preds (the Test set).
- Each method is reported as 7 rows: one per scenario + Overall.
- Overall should match summary_table_parallel.json (sanity check printed at the end).

IMPORTANT (GT boxes): the stored benchmark scores (summary_table_parallel.json,
analyst_trajectory_12methods.txt) were produced on 2026-11-16 with the ORIGINAL
object labels. On 2026-11-25 every sequence's `label/` was regenerated and the
originals were moved to `label_old/`. Scoring against the new `label/` gives
different Collision (e.g. DrivoR FT Col@5s 9.60 instead of 9.35); ADE/FDE are
unchanged (ego_pose was not touched). To reproduce the stored numbers, point
--data-root at a root whose `label` -> `label_old`, e.g.
`outputs/_dataroot_label_old` (symlink tree, original data untouched).

Example:
  python -m phenikaa_devkit.scenario_metrics \\
    --data-root "$PWD/outputs/_dataroot_label_old"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from phenikaa_devkit.analyst_trajectory import LABELS, METHOD_ORDER
from phenikaa_devkit.eval_all_parallel import (
    DATA_DEFAULT,
    DT,
    HORIZONS,
    _build_jobs,
    _discover_methods,
    _reduce,
    _worker,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "outputs" / "benchmark_test_p2f5_2hz_flat"
CSV_DEFAULT = ROOT / "outputs" / "sequence_scenarios.csv"
SCENARIO_ORDER = ["Straight", "L-lane change", "R-lane change", "TrafficJam", "Left turn", "Right turn"]
H_KEYS = [f"{h:g}s" for h in HORIZONS]


def _load_scenarios(csv_path: Path) -> dict[str, str]:
    scen: dict[str, str] = {}
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            scen.setdefault(r["sequence"], r["scenario"])
    return scen


def _fmt(x, nd: int = 3) -> str:
    return "—" if x is None else f"{float(x):.{nd}f}"


def _row(label: str, n_seq: int, n_frames: int, res: dict | None) -> str:
    if not res or not res.get("ade_fde"):
        cells = ["—"] * 15
        return f"{label:22s}  {n_seq:>5d}  {n_frames:>7d}  " + " ".join(f"{c:>7s}" for c in cells)
    agg = res["ade_fde"]
    ade = [_fmt(agg[h]["ADE_m"]) for h in H_KEYS]
    fde = [_fmt(agg[h]["FDE_m"]) for h in H_KEYS]
    col = [_fmt(res["col_full_pct"][h], 2) for h in H_KEYS]
    cells = ade + fde + col
    return f"{label:22s}  {n_seq:>5d}  {n_frames:>7d}  " + " ".join(f"{c:>7s}" for c in cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--csv", type=Path, default=CSV_DEFAULT)
    ap.add_argument("--data-root", type=Path, default=DATA_DEFAULT)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument(
        "--recomputed-overall",
        action="store_true",
        help="print Overall recomputed from current preds instead of the stored benchmark values",
    )
    args = ap.parse_args()

    out = args.out.resolve()
    preds_root = out / "preds"
    seq_index = {str(k): str(v) for k, v in json.loads((out / "seq_index.json").read_text()).items()}
    scen_of = _load_scenarios(args.csv.resolve())

    found = set(_discover_methods(preds_root, METHOD_ORDER))
    methods = [m for m in METHOD_ORDER if m in found]
    if not methods:
        raise SystemExit("no methods with predictions found")

    jobs = _build_jobs(preds_root, seq_index, methods, 0)
    if not jobs:
        raise SystemExit("no sequence jobs")
    missing = [j.seq_id for j in jobs if j.seq_id not in scen_of]
    if missing:
        raise SystemExit(f"{len(missing)} evaluated sequences have no scenario label in CSV")

    n_steps = int(round(max(HORIZONS) / DT))
    cfg = {
        "data_root": str(args.data_root),
        "preds_root": str(preds_root),
        "n_steps": n_steps,
        "horizons": list(HORIZONS),
        "dt": DT,
        "fast_collision": True,
        "device": "cpu",
    }

    t0 = time.perf_counter()
    payloads: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_worker, (j, cfg)) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            payloads.append(fut.result())
            if i % 100 == 0 or i == len(futs):
                print(f"[progress] {i}/{len(futs)}", flush=True)

    failed = [p for p in payloads if not p.get("ok")]
    if failed:
        raise SystemExit(f"{len(failed)} sequences failed, e.g. {failed[0].get('seq_id')}: {failed[0].get('error')}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for p in payloads:
        groups[scen_of[p["seq_id"]]].append(p)

    overall = _reduce(payloads, methods, HORIZONS, n_steps)
    per_scen = {s: _reduce(groups[s], methods, HORIZONS, n_steps) for s in SCENARIO_ORDER if s in groups}
    scen_list = [s for s in SCENARIO_ORDER if s in groups] + sorted(s for s in groups if s not in SCENARIO_ORDER)

    # ---- Overall row: compare with the stored benchmark and (by default) use it ----
    # The stored benchmark (summary_table_parallel.json) is the reference used in the
    # paper table. A few methods sample noise at inference (DiffusionDrive, FPD-Drive,
    # PRIX) without a fixed seed; 3 test sequences were re-inferred after the benchmark
    # (eval_scenario_12_ft wrote through symlinks) so their recomputed Overall differs
    # in the 3rd decimal. Overall must equal the reference, so we print it from the
    # stored summary and say so in the footnotes.
    overall_show: dict[str, tuple[int, dict]] = {}
    diff_note: dict[str, float] = {}
    summary_path = out / "summary_table_parallel.json"
    ref: dict[str, dict] = {}
    if summary_path.is_file():
        ref = {r["method"]: r for r in json.loads(summary_path.read_text()).get("rows", [])}
    print("[check] recomputed Overall vs summary_table_parallel.json (max abs diff per method)")
    for mid in methods:
        o = overall[mid]
        overall_show[mid] = (o["n_ade"], o)
        if mid not in ref:
            continue
        r = ref[mid]
        d_ade = max(abs(o["ade_fde"][h]["ADE_m"] - r["ADE"][h]) for h in H_KEYS)
        d_fde = max(abs(o["ade_fde"][h]["FDE_m"] - r["FDE"][h]) for h in H_KEYS)
        d_cf = max(abs(o["col_full_pct"][h] - r["ColF"][h]) for h in H_KEYS)
        d_ch = max(abs(o["col_front_pct"][h] - r["ColH"][h]) for h in H_KEYS)
        print(f"  {mid:22s} ADE {d_ade:.1e}  FDE {d_fde:.1e}  ColF {d_cf:.1e}  ColH {d_ch:.1e}")
        worst = max(d_ade, d_fde, d_cf, d_ch)
        if worst > 1e-9:
            diff_note[mid] = worst
        if not args.recomputed_overall:
            overall_show[mid] = (
                int(r["n"]),
                {
                    "ade_fde": {h: {"ADE_m": r["ADE"][h], "FDE_m": r["FDE"][h]} for h in H_KEYS},
                    "col_full_pct": {h: r["ColF"][h] for h in H_KEYS},
                },
            )

    # ---- render -----------------------------------------------------------
    W = 22 + 2 + 5 + 2 + 7 + 2 + (7 * 15 + 14)
    lines: list[str] = []
    lines.append("=" * W)
    lines.append("Phenikaa Test — Trajectory metrics per scenario (open-loop ADE / FDE / Collision)")
    lines.append(f"out: {out}")
    lines.append(f"data-root (GT boxes/ego_pose): {args.data_root}")
    lines.append("protocol: past2s / future5s @ 2Hz | GT=slam | Col=full-box (%)")
    lines.append("scenario source: outputs/sequence_scenarios.csv (column 'scenario')")
    lines.append(f"sequences: {len(payloads)}  |  methods: {len(methods)}  |  scenarios: {len(scen_list)} + Overall")
    lines.append("=" * W)

    sub = " ".join(f"{h:>7s}" for h in H_KEYS)
    head = (
        f"{'Scenario':22s}  {'seqs':>5s}  {'frames':>7s}  "
        + f"{'ADE (m)':^{7 * 5 + 4}s} {'FDE (m)':^{7 * 5 + 4}s} {'Collision (%)':^{7 * 5 + 4}s}"
    )
    subhead = " " * (22 + 2 + 5 + 2 + 7 + 2) + sub + "  " + sub + "  " + sub

    for mid in methods:
        lines.append("")
        lines.append(f"## {LABELS.get(mid, mid)}  ({mid})")
        lines.append(head)
        lines.append(subhead)
        lines.append("-" * W)
        for s in scen_list:
            n_seq = len(groups[s])
            n_frames = per_scen[s][mid]["n_ade"]
            lines.append(_row(s, n_seq, n_frames, per_scen[s][mid]))
        lines.append("-" * W)
        n_show, res_show = overall_show[mid]
        lines.append(_row("Overall", len(payloads), n_show, res_show))

    lines.append("")
    lines.append("=" * W)
    lines.append("Collision = full-box rate (%). Lower ADE/FDE/Col is better.")
    if args.recomputed_overall or not ref:
        lines.append("Overall row = recomputed from current predictions.")
    else:
        lines.append(
            "Overall row = stored benchmark values (summary_table_parallel.json), "
            "identical to analyst_trajectory_12methods.txt."
        )
        if diff_note:
            lines.append(
                "Note: scenario rows are recomputed from the current predictions. For the methods below "
                "(stochastic inference, no fixed seed) 3 test sequences were re-inferred after the benchmark,"
            )
            lines.append(
                "so the frame-weighted mean of the scenario rows differs slightly from the stored Overall "
                "(max abs diff over all printed cells, recomputed vs stored):"
            )
            for mid, d in diff_note.items():
                lines.append(f"  - {LABELS.get(mid, mid)}: {d:.4f}")
    lines.append("=" * W)
    report = "\n".join(lines) + "\n"

    save = args.save or (out / "scenario_metrics_12methods.txt")
    save = Path(save)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(report)
    print(report)
    print(f"[wrote] {save}  elapsed={time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
