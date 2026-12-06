"""Human-readable metric report for a model bundle (Markdown), from the held-out evaluation stored in it."""
from __future__ import annotations

STAGE_LABELS = {"0": "before draft", "6": "after ban phase 1", "12": "after pick phase 1",
                "16": "after ban phase 2", "20": "full draft"}
COLUMNS = [("auc", "ROC AUC"), ("pr_auc", "PR AUC"), ("accuracy", "Accuracy"), ("balanced_accuracy", "Bal. acc."),
           ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("f1_macro", "Macro F1"), ("mcc", "MCC"),
           ("logloss", "Log-loss"), ("brier", "Brier"), ("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²"),
           ("mcfadden_r2", "McFadden R²"), ("ece", "ECE"), ("calibration_slope", "Cal. slope")]


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def _table(rows: list[tuple[str, dict]], first: str) -> list[str]:
    out = [f"| {first} | n | " + " | ".join(lbl for _, lbl in COLUMNS) + " |",
           "|" + "---|" * (len(COLUMNS) + 2)]
    for label, m in rows:
        out.append(f"| {label} | {m.get('n', '')} | " + " | ".join(_fmt(m.get(k)) for k, _ in COLUMNS) + " |")
    return out


def _ci_table(rows: list[tuple[str, dict]], first: str) -> list[str]:
    keys = [("auc", "ROC AUC"), ("accuracy", "Accuracy"), ("f1", "F1"), ("logloss", "Log-loss"), ("brier", "Brier"),
            ("r2", "R²")]
    out = [f"| {first} | " + " | ".join(f"{lbl} (95% CI)" for _, lbl in keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for label, m in rows:
        ci = m.get("ci95", {})
        cells = [f"{_fmt(m.get(k))} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if k in ci else _fmt(m.get(k)) for k, _ in keys]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return out


def _calibration_note(block: dict, main: dict, key: str, label: str) -> list[str]:
    """Compare the reported (applied) probabilities with the alternative calibration setting."""
    applied = block.get("calibration_applied", True)
    other = block.get("calibrated" if not applied else "uncalibrated", {})
    if key not in other or key not in main:
        return []
    raw, cal = (main[key], other[key]) if not applied else (other[key], main[key])
    verdict = "applied" if applied else "not applied — it did not improve held-out log-loss"
    return [f"Temperature scaling (fitted on an inner split of the training period) at {label}: log-loss "
            f"{raw['logloss']:.3f} → {cal['logloss']:.3f}, ECE {raw['ece']:.3f} → {cal['ece']:.3f}, calibration "
            f"slope {raw['calibration_slope']:.2f} → {cal['calibration_slope']:.2f} ({verdict}).", ""]


def markdown_report(status: dict) -> str:
    m, val, ig = status["manifest"], status.get("validation") or {}, status.get("ingame_validation") or {}
    lines = ["# Draftcast — model evaluation report", "",
             f"Bundle trained {str(m.get('trained_at'))[:19]} on {m.get('n_games')} games "
             f"({str(m.get('data_from'))[:10]} → {str(m.get('data_to'))[:10]}).", "",
             "All metrics are computed on **held-out games**: the most recent 20% of games by date, never used for "
             "training or model selection. Prediction = P(blue side wins); classification metrics use the 0.5 "
             "threshold with 'blue wins' as the positive class. R² is Efron's (1 − Brier/Var(y)), the coefficient of "
             "determination of the predicted probabilities; ECE = expected calibration error (10 bins); calibration "
             "slope 1.0 = perfectly calibrated. 95% CIs from 1000 bootstrap resamples of games.", ""]
    if val:
        rows = [(STAGE_LABELS.get(k, k), v) for k, v in val["value"]["by_step"].items()]
        rows.append(("Elo-only baseline", val["baselines"]["elo_only"]))
        lines += ["## Draft model (before / during the draft)", ""] + _table(rows, "Stage") + [""] + \
            _ci_table(rows, "Stage") + [""]
        lines += _calibration_note(val, val["value"]["by_step"], "20", "full draft")
        if "policy" in val:
            p = val["policy"]
            lines += ["**Pick/ban behaviour model (policy head):** actual next pick in top-1 "
                      f"{p['pick']['top1']:.1%}, top-5 {p['pick']['top5']:.1%}; actual next ban in top-1 "
                      f"{p['ban']['top1']:.1%}, top-5 {p['ban']['top5']:.1%} (≈160 legal champions per step).", ""]
    if ig.get("by_minute"):
        rows = [(f"minute {k}", v) for k, v in ig["by_minute"].items()]
        lines += [f"## In-game model (prior: {ig.get('prior')})", ""] + _table(rows, "Game time") + [""] + \
            _ci_table(rows, "Game time") + ["", "| Game time | Games where model ≥ 80% sure | Accuracy on those |",
                                            "|---|---|---|"]
        for label, v in rows:
            if v.get("confident_accuracy") is not None:
                lines.append(f"| {label} | {v['confident_share']:.0%} | {v['confident_accuracy']:.1%} |")
        lines.append("")
        lines += _calibration_note(ig, ig["by_minute"], "20", "minute 20")
    for u in m.get("updates", []):
        if "before_update_on_new_games" in u:
            lines.append(f"Incremental update {u['at'][:19]}: {u['new_games']} new games; old model on them before "
                         f"learning them — full-draft accuracy {u['before_update_on_new_games']['20']['accuracy']:.1%}.")
    return "\n".join(lines) + "\n"
