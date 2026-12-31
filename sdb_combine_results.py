#!/usr/bin/env python3
"""
sdb_combine_results.py
----------------------
Merge window_level_results.csv files from one or more OSA_RESULTS_BATCH_XX
folders into a single growing combined output.

Each time you finish training a new batch, just add its result folder to the
--batches argument and re-run. The combined files are updated automatically
(existing subjects are never duplicated).

Output files (written to --out, default: OSA_COMBINED_RESULTS/):
  combined_window_level_results.csv   -- one row per subject x model
  combined_model_summary.csv          -- per-model macro + pooled stats
  combined_final_comparison.csv       -- clean comparison table
  combine_log.txt                     -- which batches / subjects were included

Usage examples
--------------
# After 3 batches:
python sdb_combine_results.py \
    --batches OSA_RESULTS_BATCH_01 OSA_RESULTS_BATCH_02 OSA_RESULTS_BATCH_03

# After training batch 04, just add it:
python sdb_combine_results.py \
    --batches OSA_RESULTS_BATCH_01 OSA_RESULTS_BATCH_02 \
              OSA_RESULTS_BATCH_03 OSA_RESULTS_BATCH_04

# Custom output folder:
python sdb_combine_results.py \
    --batches OSA_RESULTS_BATCH_01 OSA_RESULTS_BATCH_02 \
    --out MY_COMBINED_OUTPUT
"""

import argparse
import glob
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")          # non-interactive backend – no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column definitions (must match sdb_pipeline_batch.py)
# ---------------------------------------------------------------------------
KEY_COLS = ["subject", "model"]          # uniqueness key in window-level CSV
RESULT_COLS = [
    "subject", "model", "window_size", "folds", "epochs", "seed",
    "sens", "sens_lo", "sens_hi",
    "spec", "spec_lo", "spec_hi",
    "ppv", "npv", "acc", "f1", "auc",
    "tp", "fp", "tn", "fn",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_batch_results(batch_folder):
    """Load window_level_results.csv from a batch output folder."""
    csv_path = os.path.join(batch_folder, "window_level_results.csv")
    if not os.path.exists(csv_path):
        print(f"  [WARN] No window_level_results.csv found in '{batch_folder}' -- skipping.")
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    # Tag which batch folder each row came from
    df["_source_batch"] = os.path.basename(batch_folder)
    print(f"  [OK]   {batch_folder}  ->  {len(df)} rows  "
          f"({df['subject'].nunique()} subjects, {df['model'].nunique()} models)")
    return df


def upsert_rows(existing, new_rows):
    """
    Merge new_rows into existing on KEY_COLS.
    New rows overwrite existing ones with the same key so re-running a batch
    after retraining a subject always gives the latest values.
    """
    if existing.empty:
        return new_rows.copy()

    def key_str(df):
        return df[KEY_COLS].astype(str).agg("|".join, axis=1)

    new_keys = set(key_str(new_rows))
    keep_mask = ~key_str(existing).isin(new_keys)
    return pd.concat([existing[keep_mask], new_rows], ignore_index=True)


def build_model_summary(results):
    """Compute macro-averaged and pooled metrics per model across all subjects."""
    rows = []
    for model, grp in results.groupby("model"):
        n_pat = grp["subject"].nunique()
        TP = grp["tp"].sum(); FP = grp["fp"].sum()
        TN = grp["tn"].sum(); FN = grp["fn"].sum()
        total = TP + FP + TN + FN

        pooled_acc  = (TP + TN) / max(total, 1)
        pooled_sens = TP / max(TP + FN, 1)
        pooled_spec = TN / max(TN + FP, 1)
        pooled_ppv  = TP / max(TP + FP, 1)
        pooled_npv  = TN / max(TN + FN, 1)
        pooled_f1   = (2 * pooled_ppv * pooled_sens
                       / max(pooled_ppv + pooled_sens, 1e-9))

        rows.append(dict(
            model=model,
            n_patients=n_pat,
            macro_mean_acc=grp["acc"].mean(),   macro_std_acc=grp["acc"].std(ddof=0),
            macro_mean_sens=grp["sens"].mean(), macro_std_sens=grp["sens"].std(ddof=0),
            macro_mean_spec=grp["spec"].mean(), macro_std_spec=grp["spec"].std(ddof=0),
            macro_mean_ppv=grp["ppv"].mean(),   macro_mean_npv=grp["npv"].mean(),
            macro_mean_f1=grp["f1"].mean(),     macro_mean_auc=grp["auc"].mean(),
            pooled_total_tp=int(TP), pooled_total_fp=int(FP),
            pooled_total_tn=int(TN), pooled_total_fn=int(FN),
            pooled_acc=pooled_acc,   pooled_sens=pooled_sens, pooled_spec=pooled_spec,
            pooled_ppv=pooled_ppv,   pooled_npv=pooled_npv,  pooled_f1=pooled_f1,
        ))
    return pd.DataFrame(rows)


def build_final_comparison(summary):
    """Rename columns to human-readable names for the final comparison table."""
    rename = {
        "n_patients":       "Number_of_Patients",
        "macro_mean_acc":   "Macro_Mean_Accuracy",
        "macro_std_acc":    "Macro_STD_Accuracy",
        "macro_mean_sens":  "Macro_Mean_Sensitivity",
        "macro_std_sens":   "Macro_STD_Sensitivity",
        "macro_mean_spec":  "Macro_Mean_Specificity",
        "macro_std_spec":   "Macro_STD_Specificity",
        "macro_mean_ppv":   "Macro_Mean_PPV",
        "macro_mean_npv":   "Macro_Mean_NPV",
        "macro_mean_f1":    "Macro_Mean_F1",
        "macro_mean_auc":   "Macro_Mean_AUC",
        "pooled_acc":       "Pooled_Accuracy",
        "pooled_sens":      "Pooled_Sensitivity",
        "pooled_spec":      "Pooled_Specificity",
        "pooled_ppv":       "Pooled_PPV",
        "pooled_npv":       "Pooled_NPV",
        "pooled_f1":        "Pooled_F1",
    }
    ordered_cols = [
        "model", "Number_of_Patients",
        "Macro_Mean_Accuracy",    "Macro_STD_Accuracy",
        "Macro_Mean_Sensitivity", "Macro_STD_Sensitivity",
        "Macro_Mean_Specificity", "Macro_STD_Specificity",
        "Macro_Mean_PPV", "Macro_Mean_NPV",
        "Macro_Mean_F1",  "Macro_Mean_AUC",
        "Pooled_Accuracy",    "Pooled_Sensitivity",
        "Pooled_Specificity", "Pooled_PPV",
        "Pooled_NPV",         "Pooled_F1",
    ]
    fc = summary.rename(columns=rename)
    for c in ordered_cols:
        if c not in fc.columns:
            fc[c] = np.nan
    return fc[ordered_cols]


def generate_confusion_matrices(summary_df, out_folder):
    """
    Draw one confusion-matrix heatmap per model using pooled TP/FP/TN/FN.
    Old confusion-matrix PNGs in *out_folder* are deleted first so graphs
    always reflect the latest combined data.

    Files produced:
        <out_folder>/confusion_matrix_<MODEL>.png
    """
    # --- Remove all stale confusion matrix PNGs -------------------------
    pattern = os.path.join(out_folder, "confusion_matrix_*.png")
    old_files = glob.glob(pattern)
    for old in old_files:
        os.remove(old)
        print(f"  [del]  Removed stale graph: {old}")

    saved = []
    for _, row in summary_df.iterrows():
        model_name = row["model"]
        TP = int(row["pooled_total_tp"])
        FP = int(row["pooled_total_fp"])
        TN = int(row["pooled_total_tn"])
        FN = int(row["pooled_total_fn"])

        cm = np.array([[TP, FN],
                       [FP, TN]], dtype=int)
        labels = [["TP", "FN"],
                  ["FP", "TN"]]
        row_labels = ["Actual OSA (+)", "Actual No-OSA (-)"]
        col_labels = ["Predicted OSA (+)", "Predicted No-OSA (-)"]

        total = TP + FP + TN + FN or 1
        cm_pct = cm / total * 100          # percentage of grand total

        # ---- Figure ------------------------------------------------
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#0f1117")
        ax.set_facecolor("#0f1117")

        # Color palette: green shades for correct, red shades for errors
        cell_colors = np.array([["#1a7a4a", "#7a1a1a"],
                                 ["#7a1a1a", "#1a7a4a"]])

        for i in range(2):
            for j in range(2):
                count = cm[i, j]
                pct   = cm_pct[i, j]
                abbr  = labels[i][j]
                color = cell_colors[i, j]

                ax.add_patch(plt.Rectangle(
                    (j, 1 - i), 1, 1,
                    transform=ax.transData,
                    color=color, linewidth=0,
                    zorder=1
                ))
                ax.text(
                    j + 0.5, 1.5 - i,
                    f"{abbr}\n{count:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white", zorder=2
                )

        # Grid lines
        for v in [1, 2]:
            ax.axvline(v, color="#0f1117", lw=3)
        for h in [1, 2]:
            ax.axhline(h, color="#0f1117", lw=3)

        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(col_labels, color="#c8d6e5", fontsize=10)
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(row_labels[::-1], color="#c8d6e5", fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        total_n = TP + FP + TN + FN
        sens    = TP / max(TP + FN, 1)
        spec    = TN / max(TN + FP, 1)
        acc     = (TP + TN) / max(total_n, 1)
        f1_val  = 2 * TP / max(2 * TP + FP + FN, 1)

        title = (
            f"Confusion Matrix — {model_name}\n"
            f"n={total_n:,}  |  Acc={acc:.3f}  Sens={sens:.3f}  "
            f"Spec={spec:.3f}  F1={f1_val:.3f}"
        )
        ax.set_title(title, color="white", fontsize=11, pad=18,
                     fontweight="bold")

        plt.tight_layout()

        # Safe filename: replace spaces and special chars
        safe_name = model_name.replace(" ", "_").replace("/", "-").replace("\\", "-")
        out_path = os.path.join(out_folder, f"confusion_matrix_{safe_name}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(out_path)
        print(f"  [cm]   Saved: {out_path}")

    return saved


def write_log(log_path, batches, combined):
    """Write a human-readable log of what was merged."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"sdb_combine_results.py -- run at {ts}",
        "=" * 60,
        f"Batch folders included ({len(batches)}):",
    ]
    for b in batches:
        csv_path = os.path.join(b, "window_level_results.csv")
        exists = os.path.exists(csv_path)
        lines.append(f"  {'OK  ' if exists else 'MISS'} {b}")

    lines += [
        "",
        f"Total subjects in combined output : {combined['subject'].nunique()}",
        f"Total rows    in combined output  : {len(combined)}",
        "",
        "Subjects per batch:",
    ]
    if "_source_batch" in combined.columns:
        for batch_name, grp in combined.groupby("_source_batch"):
            subjects = sorted(grp["subject"].unique())
            lines.append(f"  {batch_name}: {', '.join(subjects)}")

    lines += [
        "",
        "All subjects included:",
        "  " + ", ".join(sorted(combined["subject"].unique())),
    ]
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  [log]  {log_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Combine OSA batch results into a single growing summary."
    )
    ap.add_argument(
        "--batches", nargs="+", required=True,
        metavar="FOLDER",
        help="One or more OSA_RESULTS_BATCH_XX folders to merge "
             "(e.g. OSA_RESULTS_BATCH_01 OSA_RESULTS_BATCH_02)",
    )
    ap.add_argument(
        "--out", default="OSA_COMBINED_RESULTS",
        help="Output folder for combined CSVs (default: OSA_COMBINED_RESULTS)",
    )
    a = ap.parse_args()

    print("=" * 60)
    print("  SDB Results Combiner")
    print("=" * 60)
    print(f"\nBatch folders requested : {len(a.batches)}")
    print(f"Output folder           : {a.out}\n")

    # ------------------------------------------------------------------
    # 1. Validate batch folders
    # ------------------------------------------------------------------
    missing_folders = [b for b in a.batches if not os.path.isdir(b)]
    if missing_folders:
        print("[ERROR] The following batch folders do not exist:")
        for f in missing_folders:
            print(f"  x  {f}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Load all batch CSVs
    # ------------------------------------------------------------------
    print("Loading batch results:")
    frames = []
    for batch in a.batches:
        df = load_batch_results(batch)
        if not df.empty:
            frames.append(df)

    if not frames:
        print("\n[ERROR] No valid window_level_results.csv found in any batch folder.")
        sys.exit(1)

    all_new = pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------
    # 3. Load existing combined results (if any) and upsert
    # ------------------------------------------------------------------
    os.makedirs(a.out, exist_ok=True)
    combined_csv = os.path.join(a.out, "combined_window_level_results.csv")
    summary_csv  = os.path.join(a.out, "combined_model_summary.csv")
    compare_csv  = os.path.join(a.out, "combined_final_comparison.csv")
    log_path     = os.path.join(a.out, "combine_log.txt")

    if os.path.exists(combined_csv):
        existing = pd.read_csv(combined_csv)
        print(f"\nExisting combined file: {len(existing)} rows -- will update.")
    else:
        existing = pd.DataFrame(columns=RESULT_COLS)
        print("\nNo existing combined file -- creating fresh.")

    combined = upsert_rows(existing, all_new)

    # Ensure all expected columns exist
    for c in RESULT_COLS:
        if c not in combined.columns:
            combined[c] = np.nan

    # Keep _source_batch for the log, then drop before saving CSV
    source_col = combined["_source_batch"].copy() if "_source_batch" in combined.columns else None
    save_combined = combined.drop(columns=["_source_batch"], errors="ignore")
    save_combined = save_combined[RESULT_COLS]
    save_combined.to_csv(combined_csv, index=False)

    # Re-attach for log writing
    if source_col is not None:
        combined["_source_batch"] = source_col

    print(f"\ncombined_window_level_results.csv: {len(save_combined)} total rows")
    print(f"  Subjects : {save_combined['subject'].nunique()}")
    print(f"  Models   : {save_combined['model'].nunique()}")

    # ------------------------------------------------------------------
    # 4. Build and save summary tables
    # ------------------------------------------------------------------
    summary_df = build_model_summary(save_combined)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\ncombined_model_summary.csv: {len(summary_df)} model(s)")

    compare_df = build_final_comparison(summary_df)
    compare_df.to_csv(compare_csv, index=False)
    print("combined_final_comparison.csv saved.")

    # ------------------------------------------------------------------
    # 5. Print the comparison table to console
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  COMBINED FINAL MODEL COMPARISON")
    print("=" * 60)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(compare_df.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 6. Generate / update confusion matrix graphs
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  CONFUSION MATRICES  (pooled across all subjects)")
    print("=" * 60)
    cm_files = generate_confusion_matrices(summary_df, a.out)

    # ------------------------------------------------------------------
    # 7. Write log
    # ------------------------------------------------------------------
    write_log(log_path, a.batches, combined)

    print(f"\nDone. All outputs -> {os.path.abspath(a.out)}/")
    print(f"  {combined_csv}")
    print(f"  {summary_csv}")
    print(f"  {compare_csv}")
    print(f"  {log_path}")
    for cm_f in cm_files:
        print(f"  {cm_f}")


if __name__ == "__main__":
    main()

