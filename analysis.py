"""Reusable classification diagnostics with numerical outputs and saved plots.

Functions consume prediction arrays, not model instances. Probability intervals
summarize sampled weight uncertainty; fixed-threshold prediction sets have no
automatic marginal or conditional coverage guarantee. All entropies use nats.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve


ANALYSES = ("classification", "nll", "brier", "calibration", "confidence_errors",
            "bayesian_uncertainty", "probability_intervals", "prediction_sets", "ambiguous_predictions")


def save_json(path, values):
    """Save JSON containing ordinary Python values, never nonstandard NaNs."""
    with open(path, "w") as handle:
        json.dump(values, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save_table(path, columns):
    """Write equal-length named columns to CSV without requiring pandas."""
    lengths = {len(values) for values in columns.values()}
    if len(lengths) != 1:
        raise ValueError("CSV columns must have equal lengths.")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def save_plot(fig, path):
    """Save and close a figure so repeated analyses do not accumulate figures."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analysis_dir(output_dir, name):
    """Create the named destination for an analysis's tables and plots."""
    path = Path(output_dir) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def entropy(probabilities):
    """Calculate categorical entropy along the final axis, defining 0 log 0 = 0."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return -(probabilities * np.log(np.maximum(probabilities, np.finfo(float).tiny))).sum(axis=-1)


def load_predictions(predictions_dir):
    """Load summaries and memory-map optional sampled probabilities and images."""
    path = Path(predictions_dir)
    with np.load(path / "predictions.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for key, filename in (("sampled_probabilities", "sampled_probabilities.npy"), ("images", "images.npy")):
        if (path / filename).exists():
            data[key] = np.load(path / filename, mmap_mode="r", allow_pickle=False)
    validate_predictions(data)
    return data


def validate_predictions(data):
    """Reject invalid probabilities, labels, or misaligned sample statistics."""
    probabilities = np.asarray(data["mean_probabilities"])
    if probabilities.ndim != 2 or probabilities.shape[0] < 1 or probabilities.shape[1] < 2:
        raise ValueError("Mean probabilities must have shape (nonempty images, at least two classes).")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Mean probabilities must be finite values in [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Class probabilities must sum to one.")
    count, classes = probabilities.shape
    if len(data["sample_ids"]) != count or len(np.unique(data["sample_ids"])) != count:
        raise ValueError("Sample identifiers must be aligned and unique.")
    for key, values in data.items():
        if key == "sampled_probabilities":
            if values.ndim != 3 or values.shape[1:] != probabilities.shape or values.shape[0] < 1:
                raise ValueError("Sampled probabilities must have shape (samples, images, classes).")
            for start in range(0, count, 256):
                chunk = values[:, start:start + 256]
                if (not np.isfinite(chunk).all() or np.any((chunk < 0) | (chunk > 1))
                        or not np.allclose(chunk.sum(axis=2), 1, atol=1e-6)):
                    raise ValueError("Invalid sampled class probabilities.")
        elif key != "mean_probabilities":
            if len(values) != count:
                raise ValueError(f"Misaligned array: {key}")
            if key not in {"images", "sample_ids"} and not np.isfinite(values).all():
                raise ValueError(f"Nonfinite array: {key}")
    if "labels" in data:
        labels = data["labels"]
        if labels.shape != (count,) or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= classes)):
            raise ValueError("Labels must be integer indices aligned with predictions.")


def plot_confusion_matrix(matrix, names, output_path, normalized=False):
    """Save labelled cells as counts or true-class-normalized percentages.

    Rows with no true examples remain zero in normalized matrices. Class labels
    and annotations scale with the number of classes to support CIFAR100.
    """
    count = len(names)
    size = max(7, min(40, count * 0.8))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, cmap="Blues", vmin=0,
                   vmax=1 if normalized else max(1, matrix.max()))
    indices = np.arange(count)
    label_size = max(4, min(10, 160 / count))
    ax.set_xticks(indices, names, rotation=90, fontsize=label_size)
    ax.set_yticks(indices, names, fontsize=label_size)
    ax.set_xticks(np.arange(-0.5, count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, count, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    threshold = 0.5 if normalized else matrix.max() / 2
    for row in indices:
        for column in indices:
            value = matrix[row, column]
            text = f"{value:.1%}" if normalized else str(int(value))
            ax.text(column, row, text, ha="center", va="center",
                    fontsize=max(3, min(10, 160 / count)),
                    color="white" if value > threshold else "black")
    title = "Top-1 confusion matrix (normalized by true class)" if normalized else "Top-1 confusion matrix (counts)"
    ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion within true class" if normalized else "Number of images")
    save_plot(fig, output_path)


def classification_analysis(data, output_dir, names):
    """Save classification metrics and annotated count/row-normalized matrices.

    Normalized rows sum to one for classes with support; absent classes have
    zero rows. The normalized diagonal is per-class recall, not precision.
    """
    path = analysis_dir(output_dir, "classification")
    labels, predicted = data["labels"], data["mean_probabilities"].argmax(axis=1)
    indices = np.arange(len(names))
    matrix = confusion_matrix(labels, predicted, labels=indices)
    report = classification_report(labels, predicted, labels=indices, target_names=names,
                                    output_dict=True, zero_division=0)
    save_json(path / "classification_report.json", report)
    save_table(path / "per_class_metrics.csv", {"class_index": indices, "class_name": names,
        **{key: [report[name][key] for name in names] for key in ("precision", "recall", "f1-score", "support")}})
    save_table(path / "confusion_matrix.csv", {"true_class": names,
        **{f"predicted_{name}": matrix[:, i] for i, name in enumerate(names)}})
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                           where=row_totals != 0)
    save_table(path / "confusion_matrix_normalized.csv", {"true_class": names,
        **{f"predicted_{name}": normalized[:, i] for i, name in enumerate(names)}})
    plot_confusion_matrix(matrix, names, path / "confusion_matrix.png")
    plot_confusion_matrix(normalized, names, path / "confusion_matrix_normalized.png", normalized=True)
    return {"accuracy": float(np.mean(labels == predicted)),
            "macro_f1": float(report["macro avg"]["f1-score"])}


def nll_analysis(data, output_dir, names=None):
    """Compare per-image expected/predictive NLL and the log AM/GM gap.

    Gap = expected NLL - predictive NLL measures variability in the true-class
    probability on a logarithmic scale. A small gap does not imply correctness
    or agreement on other classes. All NLLs retain their log-space values.
    """
    path = analysis_dir(output_dir, "nll")
    if "expected_nll" not in data or "predictive_nll" not in data:
        raise ValueError("NLL requires the log-space NLL arrays saved during labelled inference.")
    expected, predictive = data["expected_nll"], data["predictive_nll"]
    gap = expected - predictive
    probabilities, labels = data["mean_probabilities"], data["labels"]
    predicted = probabilities.argmax(axis=1)
    correct = predicted == labels
    true_probability = probabilities[np.arange(len(labels)), labels]
    groups = (("Correct", correct, "tab:blue"), ("Incorrect", ~correct, "tab:orange"))
    metrics = {"expected_nll": float(expected.mean()), "predictive_nll": float(predictive.mean()),
               "mean_nll_gap": float(gap.mean()), "median_nll_gap": float(np.median(gap)),
               "p95_nll_gap": float(np.quantile(gap, .95))}
    for name, mask, _ in groups:
        if mask.any():
            metrics[f"mean_nll_gap_{name.lower()}"] = float(gap[mask].mean())
    save_json(path / "metrics.json", metrics)
    save_table(path / "per_sample.csv", {"sample_id": data["sample_ids"],
        "true_class": labels, "predicted_class": predicted, "correct": correct,
        "mean_true_class_probability": true_probability,
        "prediction_confidence": probabilities.max(axis=1),
        "expected_nll": expected, "predictive_nll": predictive, "nll_gap": gap})

    # Common bins make the marginal distributions directly comparable, but
    # paired plots below retain information about which values share an image.
    fig, ax = plt.subplots()
    bins = np.histogram_bin_edges(np.concatenate([expected, predictive]), bins=40)
    ax.hist(expected, bins=bins, alpha=.5, label="Expected NLL")
    ax.hist(predictive, bins=bins, alpha=.5, label="Predictive NLL")
    ax.set(xlabel="Negative log-likelihood (nats)", ylabel="Images", title="Likelihood diagnostics")
    ax.legend()
    save_plot(fig, path / "nll_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    full_limit = max(float(expected.max()), float(predictive.max()), .05) * 1.03
    central_limit = max(float(np.quantile(np.maximum(expected, predictive), .95)), .05) * 1.03
    for ax, limit, title in zip(axes, (full_limit, central_limit),
                                ("All images", "Central view (95th-percentile axis limit)")):
        for name, mask, color in groups:
            if mask.any():
                ax.scatter(predictive[mask], expected[mask], s=9, alpha=.3,
                           color=color, label=f"{name} (n={mask.sum()})", rasterized=True)
        ax.plot([0, limit], [0, limit], "--", color="black", linewidth=1, label="Expected = predictive")
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Predictive NLL (nats)",
               ylabel="Expected NLL (nats)", title=title)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize="small")
    save_plot(fig, path / "expected_vs_predictive_nll.png")

    # Probability here is the true class's MC mean, not the winning class's
    # confidence and not the mean over classes (which is always 1 / C).
    edges = np.linspace(0, 1, 11)
    bin_indices = np.minimum((true_probability * 10).astype(int), 9)
    counts = np.bincount(bin_indices, minlength=10)
    statistics = {"mean_nll_gap": [], "median_nll_gap": [], "p10_nll_gap": [], "p90_nll_gap": []}
    for index, count in enumerate(counts):
        values = gap[bin_indices == index]
        for key, function in (("mean_nll_gap", np.mean), ("median_nll_gap", np.median),
                              ("p10_nll_gap", lambda x: np.quantile(x, .1)),
                              ("p90_nll_gap", lambda x: np.quantile(x, .9))):
            statistics[key].append(float(function(values)) if count else None)
    save_table(path / "gap_by_true_probability.csv", {"probability_bin_lower": edges[:-1],
        "probability_bin_upper": edges[1:], "count": counts, **statistics})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, mask, color in groups:
        if mask.any():
            axes[0].scatter(true_probability[mask], gap[mask], s=9, alpha=.3,
                            color=color, label=f"{name} (n={mask.sum()})", rasterized=True)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set(xlim=(0, 1), xlabel="Mean probability of the true class",
                ylabel="Expected NLL - predictive NLL (nats)", title="Per-image NLL gap")
    axes[0].legend(fontsize="small")
    centers = (edges[:-1] + edges[1:]) / 2
    # NaNs break lines across empty bins rather than implying observations there.
    values = {key: np.array([np.nan if value is None else value for value in column])
              for key, column in statistics.items()}
    axes[1].plot(centers, values["median_nll_gap"], "o-", label="Median")
    axes[1].plot(centers, values["mean_nll_gap"], "s--", label="Mean")
    axes[1].fill_between(centers, values["p10_nll_gap"], values["p90_nll_gap"], alpha=.2,
                         label="10th-90th percentiles across images")
    axes[1].set(xlim=(0, 1), xlabel="Mean true-class probability (bin centers)",
                ylabel="Expected NLL - predictive NLL (nats)", title="Gap distribution within probability bins")
    axes[1].legend(fontsize="small")
    save_plot(fig, path / "nll_gap_vs_true_probability.png")
    return metrics


def brier_analysis(data, output_dir, names):
    """Report mean summed multiclass squared error (range 0 to 2)."""
    path = analysis_dir(output_dir, "brier")
    probabilities, labels = data["mean_probabilities"], data["labels"]
    residuals = probabilities - np.eye(len(names))[labels]
    scores = np.square(residuals).sum(axis=1)
    metrics = {"brier_score": float(scores.mean())}
    save_json(path / "metrics.json", metrics)
    save_table(path / "per_sample.csv", {"sample_id": data["sample_ids"], "brier_score": scores})
    # Class components sum to the multiclass score; these are not conditioned on true class.
    save_table(path / "class_components.csv", {"class": names,
        "mean_squared_error_component": np.square(residuals).mean(axis=0)})
    fig, ax = plt.subplots()
    ax.hist(scores, bins=40)
    ax.set(xlabel="Multiclass Brier score", ylabel="Images", title="Probability squared error")
    save_plot(fig, path / "brier_distribution.png")
    return metrics


def calibration_analysis(data, output_dir, names=None, n_bins=15):
    """Save equal-width top-label ECE bins, reliability plot and confidence counts.

    Confidence is maximum mean probability; accuracy is top-1 correctness.
    Empty bins have zero weight and are saved with blank accuracy values.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    path = analysis_dir(output_dir, "calibration")
    probabilities = data["mean_probabilities"]
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == data["labels"]
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    average_confidence, accuracy = [], []
    ece = 0.0
    for i, count in enumerate(counts):
        mask = bins == i
        conf = float(confidence[mask].mean()) if count else None
        acc = float(correct[mask].mean()) if count else None
        average_confidence.append(conf)
        accuracy.append(acc)
        if count:
            ece += count / len(confidence) * abs(acc - conf)
    save_table(path / "bin_statistics.csv", {"bin_lower": np.arange(n_bins) / n_bins,
        "bin_upper": np.arange(1, n_bins + 1) / n_bins, "count": counts,
        "mean_confidence": average_confidence, "accuracy": accuracy})
    metrics = {"ece": float(ece)}
    save_json(path / "metrics.json", {**metrics, "n_bins": n_bins, "binning": "equal width; confidence=1 in last bin"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    occupied = counts > 0
    axes[0].plot(np.array(average_confidence)[occupied], np.array(accuracy)[occupied], "o-", label="Model")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy", title=f"Reliability (ECE={ece:.4f})")
    axes[0].legend()
    axes[1].bar((np.arange(n_bins) + .5) / n_bins, counts, width=.9 / n_bins)
    axes[1].set(xlabel="Confidence", ylabel="Images", title="Confidence histogram")
    save_plot(fig, path / "reliability_diagram.png")
    return metrics


def confidence_analysis(data, output_dir, names=None):
    """Compare confidence on correct/errors and save accuracy versus retention.

    Tied confidences use stable input order for the retention curve. Error
    detection AUROC and ROC use 1-confidence, with incorrect predictions as
    positives. Both are omitted when only one outcome exists. ROC thresholds
    flag predictions whose error score is greater than or equal to the threshold.
    """
    path = analysis_dir(output_dir, "confidence_errors")
    confidence = data["mean_probabilities"].max(axis=1)
    correct = data["mean_probabilities"].argmax(axis=1) == data["labels"]
    order = np.argsort(-confidence, kind="stable")
    retained = np.arange(1, len(confidence) + 1)
    accuracy = np.cumsum(correct[order]) / retained
    metrics = {"mean_confidence": float(confidence.mean())}
    details = {}
    for label, mask in (("correct", correct), ("incorrect", ~correct)):
        details[f"mean_confidence_{label}"] = float(confidence[mask].mean()) if mask.any() else None
        if mask.any():
            metrics[f"mean_confidence_{label}"] = details[f"mean_confidence_{label}"]
    if correct.any() and (~correct).any():
        error_score = 1 - confidence
        metrics["error_detection_auroc"] = float(roc_auc_score(~correct, error_score))
        fpr, tpr, thresholds = roc_curve(~correct, error_score, drop_intermediate=False)
        save_table(path / "error_detection_roc.csv", {"false_positive_rate": fpr,
            "true_positive_rate": tpr, "error_score_threshold": thresholds})
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(fpr, tpr, label=f"AUROC = {metrics['error_detection_auroc']:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance ranking")
        ax.set(xlim=(0, 1), ylim=(0, 1),
               xlabel="False-positive rate\n(correct predictions flagged)",
               ylabel="True-positive rate\n(incorrect predictions detected)",
               title="Error-detection ROC (positive = incorrect)")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="lower right")
        save_plot(fig, path / "error_detection_roc.png")
    else:
        details["error_detection_roc_status"] = "Undefined: requires both correct and incorrect predictions"
    save_json(path / "metrics.json", {**metrics, **details})
    save_table(path / "per_sample.csv", {"sample_id": data["sample_ids"], "confidence": confidence, "correct": correct})
    save_table(path / "accuracy_retention.csv", {"retained_fraction": retained / len(confidence),
        "retained_count": retained, "accuracy": accuracy, "boundary_confidence": confidence[order]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, mask in (("Correct", correct), ("Incorrect", ~correct)):
        if mask.any():
            axes[0].hist(confidence[mask], bins=np.linspace(0, 1, 21), alpha=.5, label=label)
    axes[0].set(xlabel="Confidence", ylabel="Images", title="Confidence and correctness")
    axes[0].legend()
    axes[1].plot(retained / len(confidence), accuracy)
    axes[1].set(xlabel="Retained fraction (most confident first)", ylabel="Accuracy", ylim=(0, 1))
    save_plot(fig, path / "confidence_and_retention.png")
    return metrics


def uncertainty_analysis(data, output_dir, names=None):
    """Save predictive entropy, expected entropy and their nonnegative difference.

    Disagreement is mutual information under the sampled approximate posterior;
    it does not prove a particular real-world cause of uncertainty.
    """
    path = analysis_dir(output_dir, "bayesian_uncertainty")
    predictive = entropy(data["mean_probabilities"])
    expected = data["expected_entropy"]
    disagreement = np.maximum(0, predictive - expected)
    columns = {"predictive_entropy": predictive, "expected_entropy": expected, "mutual_information": disagreement}
    save_table(path / "per_sample.csv", {"sample_id": data["sample_ids"], **columns})
    metrics = {f"mean_{name}": float(values.mean()) for name, values in columns.items()}
    save_json(path / "metrics.json", metrics)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (name, values) in zip(axes, columns.items()):
        ax.hist(values, bins=30)
        ax.set(xlabel=name.replace("_", " ") + " (nats)", ylabel="Images")
    save_plot(fig, path / "uncertainty_distributions.png")
    return metrics


def interval_analysis(data, output_dir, names, interval_level=0.9, cached_interval_level=0.9):
    """Save per-class empirical posterior probability intervals and their widths.

    Recomputes bounds in image chunks if a different level is requested and raw
    samples exist. These intervals are not label prediction sets or calibrated
    confidence intervals for the true probabilities. PICP is not computed.
    """
    if not 0 < interval_level < 1:
        raise ValueError("interval_level must be in (0, 1).")
    path = analysis_dir(output_dir, "probability_intervals")
    lower, upper = data["probability_lower"], data["probability_upper"]
    if not np.isclose(interval_level, cached_interval_level):
        if "sampled_probabilities" not in data:
            raise ValueError("Changing interval level requires saved sampled probabilities.")
        lower, upper = np.empty_like(lower), np.empty_like(upper)
        samples = data["sampled_probabilities"]
        for start in range(0, len(lower), 256):
            stop = min(start + 256, len(lower))
            lower[start:stop], upper[start:stop] = np.quantile(samples[:, start:stop],
                [(1 - interval_level) / 2, (1 + interval_level) / 2], axis=0)
    widths = upper - lower
    predicted = data["mean_probabilities"].argmax(axis=1)
    rows = np.arange(len(predicted))
    predicted_width = widths[rows, predicted]
    np.savez_compressed(path / "intervals.npz", lower=lower, upper=upper, widths=widths, sample_ids=data["sample_ids"])
    columns = {"sample_id": data["sample_ids"], "predicted_class": predicted,
        "predicted_class_width": predicted_width, "mean_class_width": widths.mean(axis=1)}
    metrics = {"mean_predicted_class_interval_width": float(predicted_width.mean()),
               "mean_interval_width": float(widths.mean())}
    if "labels" in data:
        true_width = widths[rows, data["labels"]]
        columns["true_class_width"] = true_width
        metrics["mean_true_class_interval_width"] = float(true_width.mean())
    save_table(path / "per_sample.csv", columns)
    save_table(path / "per_class.csv", {"class": names, "mean_interval_width": widths.mean(axis=0)})
    save_json(path / "metrics.json", {**metrics, "interval_level": interval_level,
        "interpretation": "Empirical approximate-posterior probability quantiles; no coverage guarantee"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(predicted_width, bins=30)
    axes[0].set(xlabel="Predicted-class interval width", ylabel="Images")
    if "labels" in data:
        correct = predicted == data["labels"]
        for label, mask in (("Correct", correct), ("Incorrect", ~correct)):
            if mask.any():
                axes[1].hist(predicted_width[mask], bins=30, alpha=.5, label=label)
        axes[1].legend()
        axes[1].set(xlabel="Predicted-class interval width", ylabel="Images")
    else:
        axes[1].plot(widths.mean(axis=0), "o")
        axes[1].set(xlabel="Class index", ylabel="Mean interval width")
    save_plot(fig, path / "interval_widths.png")
    return metrics


def prediction_set_analysis(data, output_dir, names, threshold=0.1):
    """Use mean probability >= threshold; empty sets abstain as Uncategorized.

    Marginal coverage includes empty sets as uncovered. Class-conditional
    coverage conditions on the true class. Accepted accuracy includes only
    singleton sets, while top-1 accuracy elsewhere includes all examples.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Probability threshold must be in [0, 1].")
    path = analysis_dir(output_dir, "prediction_sets")
    probabilities = data["mean_probabilities"]
    included = probabilities >= threshold
    sizes = included.sum(axis=1)
    singleton = sizes == 1
    columns = {"sample_id": data["sample_ids"], "set_size": sizes,
        "prediction_set": ["|".join(names[j] for j in np.flatnonzero(row)) if row.any() else "Uncategorized" for row in included],
        "abstained": sizes == 0}
    metrics = {"mean_set_size": float(sizes.mean()), "abstention_rate": float(np.mean(sizes == 0)),
               "singleton_rate": float(singleton.mean())}
    details = {}
    if "labels" in data:
        labels = data["labels"]
        covered = included[np.arange(len(labels)), labels]
        columns["covered"] = covered
        metrics["marginal_coverage"] = float(covered.mean())
        if singleton.any():
            metrics["accepted_singleton_accuracy"] = float(np.mean(probabilities[singleton].argmax(axis=1) == labels[singleton]))
        else:
            details["accepted_singleton_accuracy"] = None
        counts = np.bincount(labels, minlength=len(names))
        coverage = [float(covered[labels == i].mean()) if counts[i] else None for i in range(len(names))]
        save_table(path / "class_conditional_coverage.csv", {"class": names, "count": counts,
            "coverage": coverage, "mean_set_size": [float(sizes[labels == i].mean()) if counts[i] else None for i in range(len(names))]})
    save_table(path / "per_sample.csv", columns)
    save_json(path / "metrics.json", {**metrics, **details, "probability_threshold": threshold,
        "rule": "Include mean probability >= threshold; no coverage guarantee"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(np.arange(len(names) + 1), np.bincount(sizes, minlength=len(names) + 1))
    axes[0].set(xlabel="Number of classes in set (0 = abstention)", ylabel="Images")
    if "labels" in data:
        axes[1].bar(np.arange(len(names)), [0 if value is None else value for value in coverage])
        axes[1].set(xlabel="True class index", ylabel="Conditional coverage", ylim=(0, 1))
        if len(names) <= 20:
            axes[1].set_xticks(np.arange(len(names)), names, rotation=90)
    else:
        axes[1].axis("off")
    save_plot(fig, path / "set_sizes_and_coverage.png")
    return metrics


def ambiguity_analysis(data, output_dir, names, top_k=12):
    """Rank low-margin cases, aggregate class pairs and plot sampled predictions.

    Optional saved input images are rescaled for display only. Winning
    frequencies are descriptive MC statistics, not calibrated class probabilities.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    path = analysis_dir(output_dir, "ambiguous_predictions")
    probabilities = data["mean_probabilities"]
    ordered = np.argsort(-probabilities, axis=1, kind="stable")
    rows = np.arange(len(ordered))
    margins = probabilities[rows, ordered[:, 0]] - probabilities[rows, ordered[:, 1]]
    disagreement = np.maximum(0, entropy(probabilities) - data["expected_entropy"])
    rank = np.argsort(margins, kind="stable")
    columns = {"sample_id": data["sample_ids"][rank], "first_class": ordered[rank, 0],
        "second_class": ordered[rank, 1], "margin": margins[rank], "mutual_information": disagreement[rank]}
    if "labels" in data:
        columns["true_class"] = data["labels"][rank]
    save_table(path / "ranked_cases.csv", columns)
    pairs = np.sort(ordered[:, :2], axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    save_table(path / "class_pair_summary.csv", {"first_class": [names[i] for i in unique[:, 0]],
        "second_class": [names[i] for i in unique[:, 1]], "count": counts,
        "mean_margin": [float(margins[np.all(pairs == pair, axis=1)].mean()) for pair in unique]})
    fig, ax = plt.subplots()
    ax.scatter(margins, disagreement, s=8, alpha=.4)
    ax.set(xlabel="Top-two mean probability margin", ylabel="Sampled-model disagreement (nats)")
    save_plot(fig, path / "margin_vs_disagreement.png")
    for row in rank[:top_k]:
        classes = ordered[row, :min(5, len(names))]
        fig, axes = plt.subplots(1, 4, figsize=(15, 3))
        if "images" in data:
            image = np.asarray(data["images"][row]).transpose(1, 2, 0)
            if image.min() < 0 or image.max() > 1:
                image = (image - image.min()) / max(float(np.ptp(image)), 1e-12)
            axes[0].imshow(image[:, :, 0] if image.shape[2] == 1 else image,
                           cmap="gray" if image.shape[2] == 1 else None)
        else:
            axes[0].text(.5, .5, "Image not saved\n(use --save_images)", ha="center", va="center")
        axes[0].axis("off")
        axes[1].bar(np.arange(len(classes)), probabilities[row, classes])
        axes[1].set_xticks(np.arange(len(classes)), [names[i] for i in classes], rotation=60)
        axes[1].set(ylim=(0, 1), title="Mean probabilities")
        if "sampled_probabilities" in data:
            for i in classes[:3]:
                axes[2].hist(data["sampled_probabilities"][:, row, i], bins=np.linspace(0, 1, 16), alpha=.4, label=names[i])
            axes[2].legend(fontsize="small")
            axes[2].set(title="Sampled probabilities", xlabel="Probability", ylabel="Samples")
        else:
            axes[2].text(.5, .5, "Raw samples not saved", ha="center", va="center")
            axes[2].axis("off")
        axes[3].bar(np.arange(len(classes)), data["winning_frequencies"][row, classes])
        axes[3].set_xticks(np.arange(len(classes)), [names[i] for i in classes], rotation=60)
        axes[3].set(ylim=(0, 1), title="Sampled winning frequencies")
        truth = f"; true={names[data['labels'][row]]}" if "labels" in data else ""
        fig.suptitle(f"Sample {data['sample_ids'][row]}: margin={margins[row]:.4f}{truth}")
        save_plot(fig, path / f"case_{row}.png")
    metrics = {"mean_top_two_margin": float(margins.mean())}
    save_json(path / "metrics.json", metrics)
    return metrics


def run_analyses(data, output_dir, metadata, analyses=None, probability_threshold=0.1,
                 interval_level=None, n_bins=15, top_k=12):
    """Run selected diagnostics, returning finite scalars and skipped analyses.

    Label-dependent diagnostics are explicitly skipped for unlabelled inputs.
    Saved summaries distinguish missing/undefined metrics from zero values.
    """
    validate_predictions(data)
    names = metadata["class_names"]
    if len(names) != data["mean_probabilities"].shape[1]:
        raise ValueError("Class names disagree with probability dimensions.")
    selected = list(ANALYSES) if analyses is None else analyses
    unknown = set(selected) - set(ANALYSES)
    if unknown:
        raise ValueError(f"Unknown analyses: {sorted(unknown)}")
    functions = {"classification": classification_analysis, "nll": nll_analysis,
        "brier": brier_analysis, "calibration": calibration_analysis,
        "confidence_errors": confidence_analysis, "bayesian_uncertainty": uncertainty_analysis,
        "probability_intervals": interval_analysis, "prediction_sets": prediction_set_analysis,
        "ambiguous_predictions": ambiguity_analysis}
    requires_labels = {"classification", "nll", "brier", "calibration", "confidence_errors"}
    kwargs = {"calibration": {"n_bins": n_bins}, "prediction_sets": {"threshold": probability_threshold},
        "probability_intervals": {"interval_level": interval_level if interval_level is not None else metadata["interval_level"],
                                  "cached_interval_level": metadata["interval_level"]},
        "ambiguous_predictions": {"top_k": top_k}}
    metrics, skipped = {}, {}
    for name in selected:
        if name in requires_labels and "labels" not in data:
            skipped[name] = "Ground-truth labels were not supplied"
            continue
        values = functions[name](data, output_dir, names, **kwargs.get(name, {}))
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite metric from {name}")
        metrics.update(values)
    return metrics, skipped
