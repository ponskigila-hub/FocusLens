"""Compare binary methods by participant-grouped cross-validation on Train."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
import torch

from .train_binary_heads import metrics


SEED = 42
FOLDS = 4


def candidates():
    def logistic(c, weight=None):
        return LogisticRegression(C=c, class_weight=weight, max_iter=400, random_state=SEED)

    def compact(estimator):
        return make_pipeline(StandardScaler(), PCA(48, svd_solver="randomized", random_state=SEED), estimator)

    return {
        "logistic-C0.01": (False, make_pipeline(StandardScaler(), logistic(0.01))),
        "logistic-C0.1": (False, make_pipeline(StandardScaler(), logistic(0.1))),
        "logistic-C1": (False, make_pipeline(StandardScaler(), logistic(1))),
        "logistic-C0.01-weight2": (False, make_pipeline(StandardScaler(), logistic(0.01, {0: 2, 1: 1}))),
        "logistic-C0.01-balanced": (False, make_pipeline(StandardScaler(), logistic(0.01, "balanced"))),
        "logistic-temporal-C0.01": (True, make_pipeline(StandardScaler(), logistic(0.01))),
        "logistic-temporal-C0.1": (True, make_pipeline(StandardScaler(), logistic(0.1))),
        "linear-svm": (False, make_pipeline(StandardScaler(), LinearSVC(C=0.01, random_state=SEED))),
        "rbf-svm": (False, compact(SVC(C=2))),
        "rbf-svm-weight2": (False, compact(SVC(C=2, class_weight={0: 2, 1: 1}))),
        "nearest-neighbors": (False, compact(KNeighborsClassifier(n_neighbors=25, weights="distance"))),
        "extra-trees": (False, ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5, max_features="sqrt",
                                                    random_state=SEED, n_jobs=2)),
        "gradient-boosting": (True, compact(HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                                                            l2_regularization=2, early_stopping=False,
                                                                            random_state=SEED))),
        "mlp": (True, compact(MLPClassifier(hidden_layer_sizes=(32,), alpha=0.03, max_iter=250,
                                             early_stopping=False, random_state=SEED))),
    }


def folds(labels, groups):
    splits = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for outer_fit, outer_valid in splits.split(labels, labels, groups):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        fit, calibrate = next(inner.split(labels[outer_fit], labels[outer_fit], groups[outer_fit]))
        fit, calibrate = outer_fit[fit], outer_fit[calibrate]
        group_sets = [set(groups[index]) for index in (fit, calibrate, outer_valid)]
        if (sum(map(len, group_sets)) != len(set.union(*group_sets))
                or any(len(np.unique(labels[index])) != 2 for index in (fit, calibrate, outer_valid))):
            raise ValueError("Each fold partition needs both labels and disjoint participant groups.")
        yield outer_fit, fit, calibrate, outer_valid


def low_scores(model, features):
    if hasattr(model, "decision_function"):
        return -model.decision_function(features)
    return model.predict_proba(features)[:, 0]


def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels == 0, scores)
    tp = recall[:-1] * np.count_nonzero(labels == 0)
    fp = np.divide(tp, precision[:-1], out=np.zeros_like(tp), where=precision[:-1] > 0) - tp
    fn = np.count_nonzero(labels == 0) - tp
    tn = np.count_nonzero(labels == 1) - fp
    low_f1 = 2 * tp / (2 * tp + fp + fn)
    high_f1 = 2 * tn / (2 * tn + fp + fn)
    ranked = np.lexsort((thresholds, precision[:-1], (low_f1 + high_f1) / 2))
    return float(thresholds[ranked[-1]])


def evaluate(labels, scores, threshold):
    result = metrics(torch.from_numpy(labels), torch.from_numpy((scores < threshold).astype(np.int64)))
    return {**result, "average_precision_low": float(average_precision_score(labels == 0, scores))}


def fit(estimator, features, labels):
    with warnings.catch_warnings(record=True) as issues:
        warnings.simplefilter("always", ConvergenceWarning)
        model = clone(estimator).fit(features, labels)
    return model, [str(issue.message) for issue in issues]


def cross_validate(estimator, features, labels, partitions):
    oof_predictions = np.empty(len(labels), dtype=np.int64)
    results, issues = [], []
    for _, inner_fit, calibration, held_out in partitions:
        model, warnings_fit = fit(estimator, features[inner_fit], labels[inner_fit])
        issues.extend(warnings_fit)
        threshold = choose_threshold(labels[calibration], low_scores(model, features[calibration]))
        held_scores = low_scores(model, features[held_out])
        oof_predictions[held_out] = held_scores < threshold
        results.append({"fit": evaluate(labels[inner_fit], low_scores(model, features[inner_fit]), threshold),
                        "held_out": evaluate(labels[held_out], held_scores, threshold), "threshold": threshold})
    keys = ("macro_f1", "average_precision_low", "low_precision", "low_recall")
    means = {role: {key: float(np.mean([row[role][key] for row in results])) for key in keys}
             for role in ("fit", "held_out")}
    spreads = {key: float(np.std([row["held_out"][key] for row in results], ddof=1)) for key in keys}
    return {"folds": results, "mean": means, "held_out_sd": spreads,
            "pooled_oof": metrics(torch.from_numpy(labels), torch.from_numpy(oof_predictions)),
            "fit_warnings": sorted(set(issues))}


def calibrate_selected(estimator, features, labels, groups, partitions):
    scores = np.empty(len(labels))
    issues, learning_curve = [], []
    for fit_idx, _, _, held_out in partitions:
        model, warnings_fit = fit(estimator, features[fit_idx], labels[fit_idx])
        scores[held_out] = low_scores(model, features[held_out])
        issues.extend(warnings_fit)
        half_split = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
        half_idx, _ = next(half_split.split(labels[fit_idx], labels[fit_idx], groups[fit_idx]))
        half_idx = fit_idx[half_idx]
        half_model, warnings_fit = fit(estimator, features[half_idx], labels[half_idx])
        issues.extend(warnings_fit)
        learning_curve.append({name: {
            "fit_participants": len(set(groups[idx])), "fit_support": np.bincount(labels[idx]).tolist(),
            "fit_ap": float(average_precision_score(labels[idx] == 0, low_scores(candidate, features[idx]))),
            "held_out_ap": float(average_precision_score(labels[held_out] == 0,
                                                         low_scores(candidate, features[held_out]))),
        } for name, idx, candidate in (("half", half_idx, half_model), ("full", fit_idx, model))})
    return choose_threshold(labels, scores), sorted(set(issues)), learning_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Prior binary-head validation.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classifier_path = args.output.with_name(f"{args.output.stem}-selected.joblib")
    if args.output.exists() or classifier_path.exists():
        parser.error("Choose a new report path.")
    started = perf_counter()
    with np.load(args.features, allow_pickle=False) as archive:
        data = dict(archive)
    labels, groups = data["train_labels"], data["train_groups"]
    if set(groups) & set(data["validation_groups"]):
        raise ValueError("Train and Validation participants overlap.")
    partitions = list(folds(labels, groups))
    train = {False: data["train_mean"], True: np.hstack((data["train_mean"], data["train_temporal"]))}
    models, results = candidates(), {}
    for name, (temporal, model) in models.items():
        result = cross_validate(model, train[temporal], labels, partitions)
        results[name] = {**result, "temporal_features": temporal, "estimator": str(model)}
        print(name, json.dumps(result["mean"]["held_out"]), flush=True)

    # Rank using Train only. Average precision measures minority ranking across thresholds.
    selected = max(results, key=lambda name: (results[name]["mean"]["held_out"]["average_precision_low"],
                                               results[name]["mean"]["held_out"]["macro_f1"]))
    temporal, estimator = models[selected]
    threshold, calibration_issues, learning_curve = calibrate_selected(estimator, train[temporal], labels,
                                                                       groups, partitions)
    fitted, issues = fit(estimator, train[temporal], labels)
    validation = data["validation_mean"]
    if temporal:
        validation = np.hstack((validation, data["validation_temporal"]))
    validation_labels = data["validation_labels"]
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if reference["validation_support"] != np.bincount(validation_labels).tolist() or (
            Path(reference["cache"].replace("\\", "/")).name != data["cache"].item()):
        raise ValueError("Validation reference has different support or cache fingerprint.")
    baseline = reference["validation"]["m2_merged"]
    score = evaluate(validation_labels, low_scores(fitted, validation), threshold)
    checks = {"macro_f1_improved": score["macro_f1"] > baseline["macro_f1"],
              "low_recall_improved": score["low_recall"] > baseline["low_recall"],
              "low_precision_preserved": score["low_precision"] >= baseline["low_precision"]}
    report = {"features": str(args.features), "features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
              "weights": data["weights"].item(), "cache": data["cache"].item(), "sklearn": sklearn.__version__,
              "seed": SEED, "train_support": np.bincount(labels).tolist(),
              "train_participants": len(set(groups)), "validation_support": np.bincount(validation_labels).tolist(),
              "validation_participants": len(set(data["validation_groups"])),
              "fold_support": [{role: np.bincount(labels[idx]).tolist() for role, idx in
                                (("fit", fit_idx), ("calibration", calibration), ("held_out", held))}
                               for _, fit_idx, calibration, held in partitions],
              "candidates": results, "selected_on_train_cv": selected, "selected_threshold": threshold,
              "selected_calibration_warnings": calibration_issues, "selected_learning_curve": learning_curve,
              "validation_selected": score,
              "validation_reference_m2_merged": baseline, "validation_checks": checks,
              "passed": all(checks.values()), "test_evaluated": False, "final_fit_warnings": issues,
              "seconds": round(perf_counter() - started, 2)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator": fitted, "low_threshold": threshold, "temporal": temporal,
                 "imagenet_weights": data["weights"].item()}, classifier_path)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "validation": score, "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
