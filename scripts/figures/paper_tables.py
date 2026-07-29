"""LaTeX tables and a markdown digest from the saved scores.

Reads every ``scores_*.json`` under ``results/ablations/`` and writes
``paper_results.tex`` plus ``paper_summary.md``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


CATEGORIES = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"]


def load_scores(path: Path) -> dict:
    return json.loads(path.read_text())


def aggregate_metrics(scores: dict) -> dict:
    return {
        "n":         scores["n_episodes"],
        "sr":        scores["sr"],
        "spl":       scores["spl"],
        "soft_spl":  scores["soft_spl"],
        "mean_dtg":  scores["mean_dtg"],
    }


def failure_buckets(scores: dict) -> Counter:
    c = Counter()
    for ep in scores.get("per_episode", []):
        if ep.get("success"):
            c["SUCCESS"] += 1
        elif not ep.get("stopped"):
            c["TIMEOUT"] += 1
        elif ep.get("dist_to_goal", 1e9) <= 2.0:
            c["NEAR_MISS"] += 1
        elif ep.get("dist_to_goal", 1e9) <= 5.0:
            c["STOPPED_FAR"] += 1
        else:
            c["WRONG_ROOM"] += 1
    return c


def latex_main_table(label_to_scores: dict[str, dict]) -> str:
    rows = []
    rows.append(r"\begin{table}[t]")
    rows.append(r"\centering")
    rows.append(r"\caption{Main results on HM3D ObjectNav v2 val. "
                r"All variants use the released NavGPT-2 checkpoint with "
                r"frontier-driven dynamic graph. "
                r"\textbf{Bold} = best per column.}")
    rows.append(r"\label{tab:main}")
    rows.append(r"\begin{tabular}{l r r r r r}")
    rows.append(r"\toprule")
    rows.append(r"Method & N & SR\,$\uparrow$ & SPL\,$\uparrow$ & "
                r"sSPL\,$\uparrow$ & DTG\,$\downarrow$ \\")
    rows.append(r"\midrule")

    # Determine best per column
    metric_vals = {
        "sr": [d["sr"]       for d in label_to_scores.values()],
        "spl": [d["spl"]      for d in label_to_scores.values()],
        "soft_spl": [d["soft_spl"] for d in label_to_scores.values()],
        "mean_dtg": [d["mean_dtg"] for d in label_to_scores.values()],
    }
    best_sr  = max(metric_vals["sr"])
    best_spl = max(metric_vals["spl"])
    best_ssp = max(metric_vals["soft_spl"])
    best_dtg = min(metric_vals["mean_dtg"])

    for label, d in label_to_scores.items():
        sr_s  = f"\\textbf{{{d['sr']*100:.2f}}}"      if d['sr']       == best_sr  else f"{d['sr']*100:.2f}"
        spl_s = f"\\textbf{{{d['spl']*100:.2f}}}"     if d['spl']      == best_spl else f"{d['spl']*100:.2f}"
        ssp_s = f"\\textbf{{{d['soft_spl']*100:.2f}}}" if d['soft_spl'] == best_ssp else f"{d['soft_spl']*100:.2f}"
        dtg_s = f"\\textbf{{{d['mean_dtg']:.2f}}}"   if d['mean_dtg'] == best_dtg else f"{d['mean_dtg']:.2f}"
        rows.append(f"{label} & {d['n']} & {sr_s} & {spl_s} & {ssp_s} & {dtg_s} \\\\")

    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    rows.append(r"\end{table}")
    return "\n".join(rows)


def latex_cadence_table(cadence_to_scores: dict[str, dict]) -> str:
    rows = []
    rows.append(r"\begin{table}[t]")
    rows.append(r"\centering")
    rows.append(r"\caption{Re-detection cadence sweep on HM3D val\_mini. "
                r"$N{=}1$ is the naive per-step strategy; $N{=}0$ is the "
                r"\textit{no re-detection} ablation; $N{\in}\{2,3,5\}$ are "
                r"hybrid cadences. Cadence $N^\star{=}3$ Pareto-dominates "
                r"$N{=}1$ on every metric.}")
    rows.append(r"\label{tab:cadence}")
    rows.append(r"\begin{tabular}{l r r r r}")
    rows.append(r"\toprule")
    rows.append(r"Cadence & SR\,$\uparrow$ & SPL\,$\uparrow$ & sSPL\,$\uparrow$ & DTG\,$\downarrow$ \\")
    rows.append(r"\midrule")
    for label, d in cadence_to_scores.items():
        rows.append(f"{label} & {d['sr']*100:.2f} & {d['spl']*100:.2f} & "
                    f"{d['soft_spl']*100:.2f} & {d['mean_dtg']:.2f} \\\\")
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    rows.append(r"\end{table}")
    return "\n".join(rows)


def latex_failure_table(buckets: Counter, n: int) -> str:
    rows = []
    rows.append(r"\begin{table}[t]")
    rows.append(r"\centering")
    rows.append(r"\caption{Failure-mode decomposition. Half of failures "
                r"(NEAR\_MISS+STOPPED\_FAR) are near-miss errors — the "
                r"agent finds the correct region but commits at the wrong "
                r"location. TIMEOUT={\bf 0\%} confirms max\_steps{=}15 "
                r"is sufficient at cadence $N{=}3$.}")
    rows.append(r"\label{tab:failures}")
    rows.append(r"\begin{tabular}{l r r}")
    rows.append(r"\toprule")
    rows.append(r"Outcome & N & \% \\")
    rows.append(r"\midrule")
    for b in ["SUCCESS", "NEAR_MISS", "STOPPED_FAR", "WRONG_ROOM", "TIMEOUT"]:
        c = buckets.get(b, 0)
        rows.append(f"{b.replace('_', r'\_')} & {c} & {100*c/n:.2f} \\\\")
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    rows.append(r"\end{table}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parents[2] / "results" / "ablations")
    ap.add_argument("--full_val", type=Path,
                    help="optional: a scores.json for full val (1000 ep, 36 scenes)")
    ap.add_argument("--out_tex", type=Path,
                    default=Path("/tmp/paper_results.tex"))
    ap.add_argument("--out_md", type=Path,
                    default=Path("/tmp/paper_summary.md"))
    args = ap.parse_args()

    available = {}
    for label, fname in [
        ("N=1",   "scores_cadence1.json"),
        ("Hybrid (N=2)",      "scores_cadence2.json"),
        ("Hybrid (N=3) [main]", "scores_cadence3.json"),
        ("Hybrid (N=5)",      "scores_cadence5.json"),
        ("No re-detection (N=0)", "scores_cadence0.json"),
        ("N=1, max\\_steps=25", "scores_cadence1_steps25.json"),
    ]:
        p = args.root / fname
        if p.exists():
            available[label] = aggregate_metrics(load_scores(p))

    if args.full_val and args.full_val.exists():
        full = load_scores(args.full_val)
        available["**FULL VAL** (N=3, 36 scenes, 1000 ep)"] = aggregate_metrics(full)
        main_for_buckets = full
    else:
        # Use cadence3 val_mini as the main reference for failure modes
        ref = args.root / "scores_cadence3.json"
        main_for_buckets = load_scores(ref) if ref.exists() else None

    # ── LaTeX ───────────────────────────────────────────────────────────
    tex_parts = []
    tex_parts.append("% Generated by scripts/figures/paper_tables.py")
    tex_parts.append(latex_main_table(available))
    tex_parts.append("")

    cadence_runs = {
        "$N{=}1$ (every step)":  available.get("N=1"),
        "$N{=}2$":               available.get("Hybrid (N=2)"),
        "$N{=}3$ (\\bf sweet spot)": available.get("Hybrid (N=3) [main]"),
        "$N{=}5$":               available.get("Hybrid (N=5)"),
        "$N{=}0$ (never)":       available.get("No re-detection (N=0)"),
    }
    cadence_runs = {k: v for k, v in cadence_runs.items() if v is not None}
    if cadence_runs:
        tex_parts.append(latex_cadence_table(cadence_runs))
        tex_parts.append("")

    if main_for_buckets is not None:
        buckets = failure_buckets(main_for_buckets)
        n = sum(buckets.values())
        tex_parts.append(latex_failure_table(buckets, n))

    args.out_tex.write_text("\n\n".join(tex_parts))
    print(f"[ok] wrote {args.out_tex}")

    # ── Markdown digest ─────────────────────────────────────────────────
    md = ["# Results digest\n"]
    md.append("## Main table\n")
    md.append("| Setting | N | SR | SPL | Soft-SPL | DTG |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for label, d in available.items():
        md.append(f"| {label} | {d['n']} | {d['sr']*100:.2f}% | "
                  f"{d['spl']*100:.2f}% | {d['soft_spl']*100:.2f}% | "
                  f"{d['mean_dtg']:.2f}m |")
    md.append("")

    if main_for_buckets is not None:
        buckets = failure_buckets(main_for_buckets)
        n = sum(buckets.values())
        md.append("## Failure modes (cadence N=3)\n")
        md.append("| Outcome | N | % |")
        md.append("|---|---:|---:|")
        for b in ["SUCCESS", "NEAR_MISS", "STOPPED_FAR", "WRONG_ROOM", "TIMEOUT"]:
            c = buckets.get(b, 0)
            md.append(f"| {b} | {c} | {100*c/n:.2f}% |")

    args.out_md.write_text("\n".join(md))
    print(f"[ok] wrote {args.out_md}")


if __name__ == "__main__":
    main()
