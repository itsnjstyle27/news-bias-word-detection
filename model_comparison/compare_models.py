#!/usr/bin/env python
"""
Model Comparison Module - Spinde et al. (2021) Research Paper Benchmark.

Evaluates the top 10 models from the research paper on the MBIC dataset:
1. Computes Accuracy, F1-Score, Precision, Recall, and ROC AUC.
2. Computes Confusion Matrix components: True Positives (TP), True Negatives (TN),
   False Positives (FP), and False Negatives (FN).
3. Computes Word Counts:
   - Total correctly predicted words (TP + TN)
   - Total words where models failed to classify (FP + FN)
4. Generates 5 professional publication-grade comparison plots.
5. Saves CSV, JSON, and Markdown comparison reports.
"""

import os
import sys
import json
import time
import logging
import warnings
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.helpers import format_metrics_table
from src.data.dataset_loader import MBICDataLoader
from src.models.all_models import build_all_models_suite
from src.evaluation.metrics import evaluate_model

# Top 10 Best Models Selected from the Research Paper
TOP_10_MODEL_NAMES = [
    "XGBoost (Fine-Tuned & Weighted)",   # Paper Champion (Table 7)
    "Random Forest (Weighted)",          # Highest Raw Accuracy (Table 6)
    "Linear Discriminant Analysis (LDA)",# High Precision & Fast Linear Learner (Table 6)
    "Multilayer Perceptron (MLP)",       # Neural Network Baseline (Table 6)
    "B4: Semi-Automated Bias Lexicon",   # Paper Novel Embeddings-Based Bias Lexicon (Table 7)
    "B2: Negative Sentiment Lexicon",    # Paper Sentiment Rule Baseline (Table 7)
    "SVM (RBF Kernel, Weighted)",        # Non-Linear Kernel SVM (Table 6)
    "Linear SVM (Weighted)",             # Maximum Margin Linear Separator (Table 6)
    "Logistic Regression (Weighted)",    # Probabilistic Linear Model (Table 6)
    "Complement Naive Bayes",            # Imbalanced Probabilistic Classifier (Table 6)
]


def run_top10_comparison(output_dir: str = None) -> List[Dict[str, Any]]:
    """Train and evaluate the top 10 models from the paper with clean, to-the-point output."""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    loader = MBICDataLoader()
    splits = loader.get_train_test_split(test_size=0.10, val_size=0.10, random_state=42)

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    n_test = len(y_test)
    n_pos = int((y_test == 1).sum())
    n_neg = int((y_test == 0).sum())

    print("\n" + "=" * 115)
    print("TOP 10 MODELS BENCHMARK - RESEARCH PAPER COMPARISON (Spinde et al., 2021)")
    print(f"Dataset: MBIC Held-Out Test Set ({n_test:,} words: {n_pos} Biased [{n_pos/n_test:.1%}], {n_neg} Non-Biased [{n_neg/n_test:.1%}])")
    print("=" * 115)
    print("\nTraining and evaluating models:")

    # Get suite of all models and filter to top 10
    all_models = build_all_models_suite(random_state=42)
    top_models = {name: all_models[name] for name in TOP_10_MODEL_NAMES}

    results = []
    test_words = X_test["text"].values if "text" in X_test.columns else np.array(["word"] * n_test)

    for idx, (name, model) in enumerate(top_models.items(), 1):
        t0 = time.time()
        # Clean progress indicator
        print(f"  [{idx:>2}/10] {name:<36} ... ", end="", flush=True)
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, model_name=name)
        elapsed = time.time() - t0

        # Compute detailed word counts
        tp = int(metrics["tp"])
        tn = int(metrics["tn"])
        fp = int(metrics["fp"])
        fn = int(metrics["fn"])

        correct_words_count = tp + tn
        failed_words_count = fp + fn
        correct_words_pct = (correct_words_count / n_test) * 100
        failed_words_pct = (failed_words_count / n_test) * 100

        # Retrieve predictions to identify sample correctly predicted & failed words
        y_pred_arr = np.asarray(model.predict(X_test))
        y_true_arr = np.asarray(y_test)

        tp_indices = np.where((y_true_arr == 1) & (y_pred_arr == 1))[0]
        fp_indices = np.where((y_true_arr == 0) & (y_pred_arr == 1))[0]
        fn_indices = np.where((y_true_arr == 1) & (y_pred_arr == 0))[0]

        sample_tp_words = list(pd.Series(test_words[tp_indices]).value_counts().head(8).index)
        sample_fp_words = list(pd.Series(test_words[fp_indices]).value_counts().head(8).index)
        sample_fn_words = list(pd.Series(test_words[fn_indices]).value_counts().head(8).index)

        record = {
            "model": name,
            "accuracy": round(float(metrics["accuracy"]), 4),
            "accuracy_pct": round(float(metrics["accuracy"]) * 100, 2),
            "f1": round(float(metrics["f1"]), 4),
            "precision": round(float(metrics["precision"]), 4),
            "recall": round(float(metrics["recall"]), 4),
            "roc_auc": round(float(metrics["roc_auc"]), 4),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "correct_words_count": correct_words_count,
            "failed_words_count": failed_words_count,
            "correct_words_pct": round(correct_words_pct, 2),
            "failed_words_pct": round(failed_words_pct, 2),
            "sample_correctly_predicted_biased_words": sample_tp_words,
            "sample_failed_false_alarms": sample_fp_words,
            "sample_failed_missed_bias": sample_fn_words,
            "elapsed_sec": round(elapsed, 2),
        }
        results.append(record)
        print(f"Done ({record['accuracy_pct']}% Acc | {correct_words_count:,} Correct | {elapsed:.1f}s)")

    # Sort results by Accuracy descending
    results = sorted(results, key=lambda x: x["accuracy"], reverse=True)

    # Print Clean, To-the-Point Leaderboard Table
    print("\n" + "=" * 115)
    print(f"{'RANK':<5} {'MODEL':<36} {'ACCURACY':<10} {'CORRECT':<9} {'FAILED':<8} {'TP':<5} {'TN':<6} {'FP':<5} {'FN':<5} {'F1':<7} {'PREC':<7} {'REC':<7} {'AUC':<6}")
    print("-" * 115)
    for rank, r in enumerate(results, 1):
        print(
            f" {rank:<4} {r['model']:<36} "
            f"{r['accuracy_pct']:>6.2f}%   "
            f"{r['correct_words_count']:>5}    "
            f"{r['failed_words_count']:>5}   "
            f"{r['tp']:>4} "
            f"{r['tn']:>5} "
            f"{r['fp']:>4} "
            f"{r['fn']:>4}  "
            f"{r['f1']:>6.4f} "
            f"{r['precision']:>6.4f} "
            f"{r['recall']:>6.4f} "
            f"{r['roc_auc']:>6.4f}"
        )
    print("=" * 115)

    # Key takeaways
    top_acc = results[0]
    print("\nKEY TAKEAWAYS:")
    print(f"  * Highest Accuracy: {top_acc['model']} at {top_acc['accuracy_pct']}% ({top_acc['correct_words_count']:,}/{n_test:,} words correct).")
    top_f1 = max(results, key=lambda r: r["f1"])
    print(f"  * Highest F1: {top_f1['model']} with {top_f1['f1']:.4f} ({top_f1['recall']:.2%} recall), at {top_f1['accuracy_pct']:.2f}% accuracy due to {top_f1['fp']} false alarms.")
    print("  * Next Step: See 'optimized_model/' for our model, which trades recall for fewer false alarms.")

    # Save outputs
    save_summary_files(results, output_dir, n_pos, n_neg)
    generate_comparison_plots(results, plots_dir, n_test)

    print("\nARTIFACTS SAVED:")
    print(f"  * Detailed Report: {os.path.join(output_dir, 'MODEL_COMPARISON_REPORT.md')}")
    print(f"  * CSV Table:       {os.path.join(output_dir, 'model_comparison_table.csv')}")
    print(f"  * JSON Metrics:    {os.path.join(output_dir, 'comparison_summary.json')}")
    print(f"  * Graphs:          {plots_dir} (5 PNG figures)")
    print("=" * 115 + "\n")

    return results


def save_summary_files(results: List[Dict[str, Any]], output_dir: str, n_pos: int, n_neg: int):
    """Save JSON, CSV and Markdown comparison reports."""
    # 1. JSON
    json_path = os.path.join(output_dir, "comparison_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 2. CSV Table
    csv_rows = []
    for r in results:
        csv_rows.append({
            "Model": r["model"],
            "Accuracy (%)": r["accuracy_pct"],
            "F1 Score": r["f1"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "ROC AUC": r["roc_auc"],
            "Correct Words Count": r["correct_words_count"],
            "Failed Words Count": r["failed_words_count"],
            "True Positives (TP)": r["tp"],
            "True Negatives (TN)": r["tn"],
            "False Positives (FP)": r["fp"],
            "False Negatives (FN)": r["fn"],
            "Time (s)": r["elapsed_sec"],
        })
    df_csv = pd.DataFrame(csv_rows)
    csv_path = os.path.join(output_dir, "model_comparison_table.csv")
    df_csv.to_csv(csv_path, index=False)

    # 3. Markdown Report
    headers = [
        "Rank", "Model", "Accuracy", "Correct Words", "Failed Words",
        "TP", "TN", "FP", "FN", "F1", "Precision", "Recall", "ROC AUC"
    ]
    rows = []
    for idx, r in enumerate(results, 1):
        rows.append([
            str(idx),
            r["model"],
            f"{r['accuracy_pct']}%",
            f"{r['correct_words_count']} ({r['correct_words_pct']}%)",
            f"{r['failed_words_count']} ({r['failed_words_pct']}%)",
            str(r["tp"]),
            str(r["tn"]),
            str(r["fp"]),
            str(r["fn"]),
            f"{r['f1']:.4f}",
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['roc_auc']:.4f}",
        ])
    table_md = format_metrics_table(headers, rows)

    report_path = os.path.join(output_dir, "MODEL_COMPARISON_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Model Comparison Report: Top 10 Models from Research Paper\n\n")
        f.write("> **Benchmark Reference**: *Automated identification of bias inducing words in news articles using linguistic and context-oriented features* (Spinde et al., Elsevier 2021)\n\n")
        f.write(f"Evaluated on identical held-out test split of **{n_pos + n_neg:,} words** ({n_pos:,} biased words, {n_neg:,} non-biased words) with fixed `random_state=42`.\n\n")
        f.write("## Comprehensive Performance & Confusion Matrix Table\n\n")
        f.write(table_md)
        f.write("\n\n---\n\n")
        f.write("## Deep-Dive: Word Counts & Error Breakdown\n\n")
        f.write("| Model | Correct Words Count | Failed Words Count | Sample Correctly Predicted Biased Words | Sample False Alarms (FP Words) | Sample Missed Bias (FN Words) |\n")
        f.write("| :--- | :---: | :---: | :--- | :--- | :--- |\n")
        for r in results:
            tp_words = ", ".join(f"*{w}*" for w in r["sample_correctly_predicted_biased_words"][:5])
            fp_words = ", ".join(f"*{w}*" for w in r["sample_failed_false_alarms"][:5])
            fn_words = ", ".join(f"*{w}*" for w in r["sample_failed_missed_bias"][:5])
            f.write(f"| **{r['model']}** | **{r['correct_words_count']}** ({r['correct_words_pct']}%) | **{r['failed_words_count']}** ({r['failed_words_pct']}%) | {tp_words or 'None'} | {fp_words or 'None'} | {fn_words or 'None'} |\n")

        f.write("\n\n---\n\n")
        f.write("## Key Empirical Observations\n\n")
        by_name = {r["model"]: r for r in results}
        forest, mlp = by_name["Random Forest (Weighted)"], by_name["Multilayer Perceptron (MLP)"]
        xgb = by_name["XGBoost (Fine-Tuned & Weighted)"]
        b2, b4 = by_name["B2: Negative Sentiment Lexicon"], by_name["B4: Semi-Automated Bias Lexicon"]

        f.write("1. **The Accuracy Paradox in Imbalanced Word Data**:\n")
        f.write(f"   - Only {n_pos / (n_pos + n_neg):.1%} of the words are biased, so a model that never flags a word already scores {n_neg / (n_pos + n_neg):.2%} accuracy.\n")
        f.write(f"   - *Random Forest* ({forest['accuracy_pct']:.2f}%) and *Multilayer Perceptron* ({mlp['accuracy_pct']:.2f}%) achieve high accuracy by predicting few positive words, resulting in low recall ({mlp['recall']:.2f} - {forest['recall']:.2f}).\n")
        f.write(f"   - Conversely, the paper's champion *XGBoost (Fine-Tuned & Weighted)* reaches an F1 of {xgb['f1']:.4f} and high recall ({xgb['recall']:.4f}), but sacrifices raw accuracy ({xgb['accuracy_pct']:.2f}%) due to {xgb['fp']} False Positives.\n")
        f.write("2. **Lexicon Baselines vs. ML Classifiers**:\n")
        f.write(f"   - The *Negative Sentiment Lexicon (B2)* achieves {b2['accuracy_pct']:.2f}% accuracy and F1 of {b2['f1']:.4f}: many biased words are also negative words.\n")
        f.write(f"   - The *Semi-Automated Bias Lexicon (B4)* has high precision ({b4['precision']:.2%}) and {b4['accuracy_pct']:.2f}% accuracy, but misses {1 - b4['recall']:.2%} of biased words (only {b4['tp']} detected out of {n_pos}), because a fixed word list does not adapt to context.\n")
        f.write("3. **The Need for Optimization**:\n")
        f.write("   - No model combines the recall of XGBoost with few false alarms. The model in `optimized_model/` cuts the false alarms and gives up recall for it.\n")


def generate_comparison_plots(results: List[Dict[str, Any]], plots_dir: str, n_test: int):
    """Generate 5 professional comparison visualizations."""
    sns.set_theme(style="whitegrid", font="sans-serif")

    # Plot 1: Model Accuracy Comparison (Horizontal Bar Chart)
    fig, ax = plt.subplots(figsize=(12, 7), dpi=250)
    sorted_by_acc = sorted(results, key=lambda x: x["accuracy"])
    names = [r["model"] for r in sorted_by_acc]
    accs = [r["accuracy_pct"] for r in sorted_by_acc]

    colors = []
    for n in names:
        if "XGBoost" in n:
            colors.append("#2E7D32")
        elif "Random Forest" in n or "LDA" in n or "MLP" in n:
            colors.append("#1565C0")
        elif n.startswith("B"):
            colors.append("#E65100")
        else:
            colors.append("#546E7A")

    bars = ax.barh(names, accs, color=colors, height=0.62, edgecolor="#212121", linewidth=0.8, alpha=0.92)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Accuracy (%)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(f"Top 10 Research Paper Models: Accuracy Comparison\n(Evaluated on MBIC Held-Out Test Split, N={n_test:,} words)", fontsize=14, fontweight="bold", pad=15)

    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#212121"
        )
    plt.tight_layout()
    p1 = os.path.join(plots_dir, "1_model_accuracy_comparison.png")
    plt.savefig(p1, bbox_inches="tight")
    plt.close()

    # Plot 2: Confusion Matrices Grid (2 rows x 5 columns)
    fig, axes = plt.subplots(2, 5, figsize=(20, 9), dpi=250)
    axes = axes.flatten()

    for idx, (ax, r) in enumerate(zip(axes, results)):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            linewidths=1,
            linecolor="#CFD8DC"
        )
        short_title = r["model"].replace(" (Weighted)", "").replace(" (Fine-Tuned & Weighted)", " (Tuned)")
        ax.set_title(f"#{idx+1}: {short_title}\nAcc: {r['accuracy_pct']}% | F1: {r['f1']:.3f}", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticklabels(["Non-Bias (0)", "Biased (1)"], fontsize=8.5)
        ax.set_yticklabels(["Non-Bias (0)", "Biased (1)"], fontsize=8.5)
        if idx % 5 == 0:
            ax.set_ylabel("True Label", fontsize=10, fontweight="bold")
        if idx >= 5:
            ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")

    fig.suptitle(f"Confusion Matrix Comparison across Top 10 Models (Test Set: {n_test:,} Words)\n[Top-Left: TN | Top-Right: FP | Bottom-Left: FN | Bottom-Right: TP]", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p2 = os.path.join(plots_dir, "2_confusion_matrices_grid.png")
    plt.savefig(p2, bbox_inches="tight")
    plt.close()

    # Plot 3: Correct Words vs Failed Words Count (Stacked Bar Chart)
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=250)
    sorted_by_correct = sorted(results, key=lambda x: x["correct_words_count"])
    m_names = [r["model"] for r in sorted_by_correct]
    correct_counts = [r["correct_words_count"] for r in sorted_by_correct]
    failed_counts = [r["failed_words_count"] for r in sorted_by_correct]

    ax.barh(m_names, correct_counts, color="#2E7D32", height=0.6, label="Correctly Classified Words (TP + TN)", edgecolor="black", alpha=0.9)
    ax.barh(m_names, failed_counts, left=correct_counts, color="#D32F2F", height=0.6, label="Failed Words (FP + FN)", edgecolor="black", alpha=0.88)

    ax.set_xlim(0, n_test * 1.08)
    ax.set_xlabel("Total Word Count", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(f"Correctly Classified vs. Failed Words Count across Top 10 Models\n(Total Held-Out Test Tokens = {n_test:,})", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="lower right", fontsize=11, frameon=True)

    for idx, (c_cnt, f_cnt) in enumerate(zip(correct_counts, failed_counts)):
        ax.text(c_cnt / 2, idx, f"{c_cnt:,}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax.text(c_cnt + f_cnt + 25, idx, f"{f_cnt:,} failed", ha="left", va="center", color="#B71C1C", fontweight="bold", fontsize=9)

    plt.tight_layout()
    p3 = os.path.join(plots_dir, "3_correct_vs_failed_word_counts.png")
    plt.savefig(p3, bbox_inches="tight")
    plt.close()

    # Plot 4: Comprehensive Multi-Metric Comparison (Grouped Bar Chart)
    fig, ax = plt.subplots(figsize=(15, 8), dpi=250)
    metrics_to_plot = ["accuracy", "f1", "precision", "recall", "roc_auc"]
    metric_labels = ["Accuracy", "F1 Score", "Precision", "Recall", "ROC AUC"]
    metric_colors = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2", "#0097A7"]

    x = np.arange(len(results))
    width = 0.16

    for m_idx, (metric_key, m_label, m_col) in enumerate(zip(metrics_to_plot, metric_labels, metric_colors)):
        vals = [r[metric_key] for r in results]
        offset = (m_idx - 2) * width
        ax.bar(x + offset, vals, width, label=m_label, color=m_col, edgecolor="black", alpha=0.9)

    ax.set_ylabel("Metric Score (0.0 to 1.0)", fontsize=12, fontweight="bold")
    ax.set_title("Multi-Metric Evaluation: Top 10 Research Paper Models", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([r["model"].replace(" (Weighted)", "").replace(" (Fine-Tuned & Weighted)", " (Tuned)") for r in results], rotation=25, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right", fontsize=11, ncol=5)
    plt.tight_layout()
    p4 = os.path.join(plots_dir, "4_comprehensive_metrics_comparison.png")
    plt.savefig(p4, bbox_inches="tight")
    plt.close()

    # Plot 5: Error Distribution Breakdown (False Positives vs False Negatives)
    fig, ax = plt.subplots(figsize=(13, 7), dpi=250)
    fps = [r["fp"] for r in results]
    fns = [r["fn"] for r in results]
    m_labels = [r["model"].replace(" (Weighted)", "").replace(" (Fine-Tuned & Weighted)", " (Tuned)") for r in results]

    x = np.arange(len(results))
    w = 0.38
    b_fp = ax.bar(x - w/2, fps, w, label="False Positives (Neutral word mislabeled as Biased)", color="#E53935", edgecolor="black", alpha=0.9)
    b_fn = ax.bar(x + w/2, fns, w, label="False Negatives (Biased word missed by Model)", color="#FB8C00", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Number of Failed Words", fontsize=12, fontweight="bold")
    ax.set_title("Failure Mode Analysis: False Positives (False Alarms) vs False Negatives (Missed Bias)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, rotation=25, ha="right", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)

    for bar in b_fp:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, str(int(bar.get_height())), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B71C1C")
    for bar in b_fn:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, str(int(bar.get_height())), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#E65100")

    ax.set_ylim(0, max(max(fps), max(fns)) * 1.15)
    plt.tight_layout()
    p5 = os.path.join(plots_dir, "5_error_distribution_breakdown.png")
    plt.savefig(p5, bbox_inches="tight")
    plt.close()


def main():
    # Keep the console output to the progress lines and tables
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    run_top10_comparison()


if __name__ == "__main__":
    main()
