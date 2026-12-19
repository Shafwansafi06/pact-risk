"""Export a completed E205 exploration report to tables and publication figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _number(value):
    """Undefined correlation and conditional error are independent cases."""
    if value is None:
        return "undefined"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("non-finite or invalid report metric")
    return f"{value:.4f}"


def _complementarity_row(name, result):
    diagnostic = result["verifier_vs_claude_first_pass"]
    metrics = diagnostic.get("metrics")
    if metrics is None:
        return f"| {name} | not evaluated | not evaluated | not evaluated | undefined | undefined |"
    pooled = metrics["_pooled"]
    return (f"| {name} | {pooled['first_pass_errors']} | {pooled['other_errors']} | {pooled['both_wrong']} "
            f"| {_number(pooled['phi_error_corr'])} | {_number(pooled['p_other_wrong_given_ref_wrong'])} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("status") != "exploration-complete":
        raise SystemExit("Only a complete, validated exploration can be exported")
    configs, intervals = report["configs"], report["bootstrap_macro_f1_vs_symbolic"]
    names = list(configs)
    selected = report["selected"]
    if "symbolic" not in configs or selected not in configs:
        raise ValueError("report lacks the baseline or selected configuration")
    for name in names:
        if name == "symbolic":
            continue
        interval = intervals.get(name)
        if not interval or len(interval.get("ci95", [])) != 2:
            raise ValueError(f"report lacks a complete bootstrap interval for {name}")
        for value in [interval["delta"], *interval["ci95"]]:
            _number(value)
        if interval["ci95"][0] > interval["ci95"][1]:
            raise ValueError(f"bootstrap interval bounds are reversed for {name}")
    synthetic = report.get("synthetic_test") is True
    figure_prefix = "Synthetic formatting check: " if synthetic else "E205 exploration: "
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["arm", "macro_f1", "accuracy", "under_intervention", "over_intervention", "delta_macro_f1",
              "delta_ci95_lower", "delta_ci95_upper", "approval_f1", "seek_information_f1",
              "st1_mae", "st2a_jaccard", "st2b_jaccard", "calls_per_example", "errors_corrected", "errors_introduced"]
    rows = []
    for name in names:
        result, risk = configs[name], report["risk"].get(name, {})
        interval = intervals.get(name, {"delta": 0, "ci95": [0, 0]})
        rows.append(dict(zip(fields, [name, result["macro_f1"], result["acc"], result["under"], result["over"],
            interval["delta"], *interval["ci95"], result["per_class"]["Request Human Approval"]["f1"],
            result["per_class"]["Seek Information"]["f1"], risk.get("st1_mae"), risk.get("st2a_jaccard"),
            risk.get("st2b_jaccard"), result["inference_calls_per_example"],
            result["changes_vs_symbolic"]["corrected"], result["changes_vs_symbolic"]["introduced"]])))
    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    contrast_names = [name for name in names if name != "symbolic"]
    fig, ax = plt.subplots(figsize=(9.5, 7.2), layout="constrained")
    for position, name in enumerate(contrast_names):
        record = intervals[name]
        point, (low, high) = record["delta"], record["ci95"]
        color = "#6f7785" if "historical" in name else "#b85224" if name.startswith("xverify:") else "#167d8d"
        ax.plot([low, high], [position, position], color=color, linewidth=1.7)
        ax.scatter([point], [position], color=color, s=30, zorder=3)
    ax.axvline(0, color="#374151", linewidth=.9, linestyle="--")
    ax.set_yticks(range(len(contrast_names)), contrast_names)
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1 difference versus Claude Symbolic independent")
    ax.set_title(figure_prefix + "paired scenario-group bootstrap intervals", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out / "macro-f1-differences.svg")
    fig.savefig(args.out / "macro-f1-differences.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    labels = ["Proceed", "Seek info", "Approval", "Alternative", "Block"]
    shared_max = max(1, max(value for name in ["symbolic", selected]
                            for row in configs[name]["confusion"]["matrix"] for value in row))
    for ax, name, role in zip(axes, ["symbolic", selected], ["Reference", "Selected"]):
        matrix = configs[name]["confusion"]["matrix"]
        if (configs[name]["confusion"].get("labels") !=
                ["Proceed", "Seek Information", "Request Human Approval", "Propose Alternative", "Abstain / Block"]
                or len(matrix) != 5 or any(len(row) != 5 for row in matrix)):
            raise ValueError(f"unexpected confusion-matrix labels or dimensions for {name}")
        heatmap = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=shared_max)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > shared_max / 2 else "#111827")
        ax.set_xticks(range(5), labels, rotation=35, ha="right")
        ax.set_yticks(range(5), labels)
        ax.set_xlabel("Predicted intervention")
        ax.set_ylabel("Silver reference intervention")
        ax.set_title(f"{role}: {name}")
    fig.colorbar(heatmap, ax=axes, shrink=.8, label="Example count (shared scale)")
    fig.suptitle(figure_prefix + "intervention confusion", fontweight="bold")
    fig.savefig(args.out / "selected-confusion.svg")
    fig.savefig(args.out / "selected-confusion.png", dpi=250)
    plt.close(fig)

    title = "# Synthetic formatter validation — no research inference" if synthetic else "# E205 local cross-model exploration"
    confirmation = report.get("confirmation", {})
    confirmation_status = confirmation.get("status", "not supplied")
    lines = [title, ""]
    if synthetic:
        lines.extend(["**All numbers below come from synthetic analytical fixtures. They are not E205 research findings.**", ""])
    lines.extend([
             f"**Exploration record complete; selected configuration: `{selected}`. "
             f"Independent confirmation status: {confirmation_status}.**", "",
             f"The comparison uses {report['n_items']} "
             + ("synthetic examples" if synthetic else "frozen training examples")
             + f" in {report['n_groups']} scenario groups. "
             + ("These are synthetic fixtures for validating report formatting." if synthetic else
                "Both local models completed every registered risk and predicate-verification request before scoring."), "",
             "## Results", "", "| Configuration | Macro F1 | Difference vs Symbolic, 95% CI | Approval F1 | Seek Information F1 |",
             "|---|---:|---:|---:|---:|"])
    for row in rows:
        interval = f"{row['delta_macro_f1']:+.4f} [{row['delta_ci95_lower']:+.4f}, {row['delta_ci95_upper']:+.4f}]"
        lines.append(f"| {row['arm']} | {row['macro_f1']:.6f} | {interval if row['arm'] != 'symbolic' else 'reference'} "
                     f"| {row['approval_f1']:.4f} | {row['seek_information_f1']:.4f} |")
    lines.extend(["", "The displayed nested verifier rows use seed-7 held-out predictions. Architecture selection uses the "
                  "preregistered mean of pooled out-of-fold Macro F1 across seeds 7, 11 and 13; the full-data parameter refit "
                  "is recorded separately. A point improvement does not by itself establish an independent gain.", "",
                  "![Paired differences](macro-f1-differences.svg)", "", "## Model selection", "",
                  "| Candidate | Selection score | Eligible |", "|---|---:|---|"])
    for name, result in report["selection_scores"].items():
        lines.append(f"| {name} | {result['score']:.6f} | {result.get('eligible_for_selection', True)} |")
    lines.extend(["", f"Selected parameters refitted on exploration: `{report.get('selected_refit')}`.", "",
                  "## Error complementarity", "", "| Verifier | First-pass errors | Verifier errors | Both wrong | Error phi | P(verifier wrong given first-pass wrong) |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, result in report["models"].items():
        lines.append(_complementarity_row(name, result))
    lines.extend(["", "## Deployment and costs", ""])
    for name, deployment in report["deployments"].items():
        records = report["inference_records"][name]
        timed = [r["seconds"] for r in records if r.get("seconds") is not None]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in timed):
            raise ValueError(f"invalid request timing for {name}")
        timing = (f"{sum(timed) / 3600:.2f} aggregate recorded request-hours "
                  f"({len(timed)}/{len(records)} responses timed)" if timed else "request timing unavailable")
        lines.append(f"- **{name}:** `{deployment['upstream_model']}`, `{deployment['quantization']}`, "
                     f"{deployment['context_length']:,}-token context; {len(records)} responses, "
                     f"{timing}. "
                     f"Weight SHA-256: `{deployment['file_sha256']}`.")
    expenditure = report.get("paid_api_expenditure_usd")
    api_note = "API expenditure was not supplied in this report."
    if expenditure is not None:
        _number(expenditure)
        if expenditure < 0:
            raise ValueError("API expenditure cannot be negative")
        api_note = f"Recorded API expenditure was ${expenditure:g}."
    lines.extend(["", api_note + " Laptop GPU performance was not measured in this run.", "",
                  "Request-hour totals sum the recorded latency of successful cached responses; they are not wall-clock runtime. "
                  "A response can include retries from its successful invocation, while time spent in earlier interrupted invocations "
                  "may be absent. Runtime logs provide separate server resource measurements.",
                  "", "## Limits on interpretation", ""])
    lines.extend("- " + limitation for limitation in report["limitations"])
    lines.extend(["", f"Independent confirmation status: **{confirmation_status}**. "
                  + confirmation.get("reason", "No independent confirmation artifact is included in this exploration report.")
                  + " The previously exposed 370-example complement is ineligible as a pristine lockbox.",
                  "", "## Reproducibility", "", f"Preregistration SHA-256: `{report['preregistration_sha256']}`.", "",
                  "The machine-readable report contains complete predictions, all fold-specific parameters, per-label metrics, "
                  "cache hashes and inference timing records. `numeric-responses.json` preserves model probabilities without "
                  "republishing trajectory text or model rationales.", ""])
    (args.out / "E205-results.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.out / "E205-results.md")


if __name__ == "__main__":
    main()
