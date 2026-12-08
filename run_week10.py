"""Validation-based evaluation of popularity-bias mitigation methods."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from implicit.nearest_neighbours import bm25_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import data_loading, popularity, model, metrics
from src.validation import train_val_test_split
from src.experiment import generate_recommendations
from src.research_details import paired_effect_size, grouping_details, demo_profiles


LAMBDAS = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]
METHODS = ["baseline", "penalty", "xquad", "cp"]
SEEDS = [1, 2, 3]
SAMPLE_SIZE = 3000
RECALL_RETENTION = 0.95

LABELS = {
    "baseline": "ALS",
    "penalty": "Popularity Penalty",
    "xquad": "Binary xQuAD",
    "cp": "Calibrated Popularity"
}

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


def save_json(filename, data):
    with open(RESULTS / filename, "w") as file:
        json.dump(data, file, indent=2)

    print(f"Saved {filename}", flush=True)


def calibration_error(recs, target, bins, alpha=0.01):
    """Calculate smoothed KL divergence."""

    counts = np.bincount(
        bins[np.asarray(recs, dtype=int)],
        minlength=3
    ).astype(float)

    rec_dist = counts / counts.sum()
    smoothed = (1 - alpha) * rec_dist + alpha * target
    mask = target > 0

    return float(
        np.sum(
            target[mask] *
            np.log(target[mask] / smoothed[mask])
        )
    )


def prepare_data():
    print("Loading Last.fm dataset...", flush=True)

    artists, users, plays = data_loading.load_raw()
    ui = data_loading.to_user_items(plays)

    print("Creating train/validation/test split...", flush=True)

    train, val_dict, test_dict = train_val_test_split(
        ui,
        val_frac=0.1,
        test_frac=0.2,
        seed=0
    )

    print("Checking split integrity...", flush=True)

    assert set(val_dict) == set(test_dict)

    for u in val_dict:
        train_ids = set(train[u].indices)
        val_ids = set(val_dict[u])
        test_ids = set(test_dict[u])

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    assert train.nnz + sum(
        len(v) for v in val_dict.values()
    ) + sum(
        len(v) for v in test_dict.values()
    ) == ui.nnz

    print("Full dataset split checks passed.")

    total = ui.nnz

    split_info = {
        "training": int(train.nnz),
        "validation": sum(len(v) for v in val_dict.values()),
        "testing": sum(len(v) for v in test_dict.values()),
        "total": int(total),
        "eligible_users": len(val_dict)
    }

    print("Split information:", split_info)

    pop = popularity.artist_popularity(train).astype(float)
    is_head = popularity.head_tail_split(pop, head_frac=0.2)
    bins = popularity.popularity_bins(pop)

    print("Training ALS...", flush=True)

    weighted_train = bm25_weight(
        train,
        K1=100,
        B=0.8
    ).tocsr()

    als = model.train_als(
        weighted_train,
        factors=64,
        iterations=12,
        random_state=0
    )

    groups = popularity.user_mainstream_groups(
        train,
        pop,
        n_groups=3
    )

    return {
        "artists": artists,
        "train": train,
        "val_dict": val_dict,
        "test_dict": test_dict,
        "pop": pop,
        "is_head": is_head,
        "bins": bins,
        "als": als,
        "groups": groups,
        "split_info": split_info
    }


def prepare_sample(data, seed):
    """Generate candidates for a reproducible user sample."""

    rng = np.random.default_rng(seed)

    eligible = np.array(sorted(data["val_dict"]))

    sample = rng.choice(
        eligible,
        size=min(SAMPLE_SIZE, len(eligible)),
        replace=False
    )

    print(
        f"Generating candidates for seed {seed}: "
        f"{len(sample)} users...",
        flush=True
    )

    candidates = model.recommend_all(
        data["als"],
        data["train"],
        sample,
        N=80
    )

    targets = popularity.user_target_distribution(
        data["train"],
        data["bins"],
        users=sample
    )

    for u in sample:
        u = int(u)

        if u not in targets:
            targets[u] = np.array([1/3, 1/3, 1/3])

    sample_data = dict(data)
    sample_data["sample"] = sample
    sample_data["candidates"] = candidates
    sample_data["targets"] = targets

    return sample_data


def evaluate(recs, data, holdout, user_ids=None):
    """Return aggregate metrics and paired per-user scores."""

    if user_ids is None:
        user_ids = data["sample"]

    user_ids = [int(u) for u in user_ids]

    recalls = []
    ndcgs = []
    arps = []
    kls = []

    subset = {}

    for u in user_ids:
        items = recs[u]
        actual = set(holdout[u])

        subset[u] = items

        recalls.append(
            metrics.recall_at_k(items, actual)
        )

        ndcgs.append(
            metrics.ndcg_at_k(items, actual)
        )

        arps.append(
            np.mean(data["pop"][np.asarray(items, dtype=int)])
        )

        kls.append(
            calibration_error(
                items,
                data["targets"][u],
                data["bins"]
            )
        )

    n_artists = data["train"].shape[1]

    per_user = {
        "recall": np.asarray(recalls),
        "ndcg": np.asarray(ndcgs),
        "arp": np.asarray(arps),
        "calibration_kl": np.asarray(kls)
    }

    summary = {
        name: float(np.mean(values))
        for name, values in per_user.items()
    }

    summary["coverage"] = metrics.catalog_coverage(
        subset, n_artists
    )

    summary["gini"] = metrics.gini_index(
        subset, n_artists
    )

    summary["users"] = len(user_ids)

    return summary, per_user


def tune_lambda(data):
    """Select parameters using validation interactions only."""

    results = {method: {} for method in METHODS}

    for lam in LAMBDAS:
        print(f"Validation: lambda={lam}", flush=True)

        recommendations = generate_recommendations(
            data, lam=lam
        )

        if lam == 0.0:
            for method in METHODS:
                assert all(
                    recommendations[method][int(u)] ==
                    recommendations["baseline"][int(u)]
                    for u in data["sample"]
                ), f"Lambda-zero mismatch: {method}"

            print("Lambda-zero consistency check passed.")

        for method in METHODS:
            summary, _ = evaluate(
                recommendations[method],
                data,
                data["val_dict"]
            )

            results[method][str(lam)] = summary

    baseline_recall = results["baseline"]["0.0"]["recall"]
    minimum_recall = RECALL_RETENTION * baseline_recall

    selected = {"baseline": 0.0}

    for method in METHODS[1:]:
        objective = (
            "calibration_kl" if method == "cp" else "arp"
        )

        eligible = [
            lam for lam in LAMBDAS
            if results[method][str(lam)]["recall"]
            >= minimum_recall
        ]

        selected[method] = min(
            eligible,
            key=lambda lam: (
                results[method][str(lam)][objective],
                -results[method][str(lam)]["recall"],
                lam
            )
        )

    print("\nSelected lambda values:", selected)

    save_json(
        "week10_validation.json",
        {
            "recall_retention": RECALL_RETENTION,
            "minimum_recall": minimum_recall,
            "selected_lambdas": selected,
            "results": results
        }
    )

    return selected, results


def selected_recommendations(data, selected):
    """Generate recommendations at the chosen parameters."""

    output = {}

    for lam in sorted(set(selected.values())):
        recs = generate_recommendations(data, lam=lam)

        for method in METHODS:
            if selected[method] == lam:
                output[method] = recs[method]

    return output


def final_evaluation(data, selected):
    recommendations = selected_recommendations(
        data, selected
    )

    results = {}
    per_user = {}

    for method in METHODS:
        results[method], per_user[method] = evaluate(
            recommendations[method],
            data,
            data["test_dict"]
        )

    return results, per_user, recommendations


def significance_tests(per_user):
    """Paired Wilcoxon tests with Holm correction."""

    results = []

    for method in METHODS[1:]:
        for metric in [
            "recall", "ndcg", "arp", "calibration_kl"
        ]:
            baseline = per_user["baseline"][metric]
            treatment = per_user[method][metric]

            differences = treatment - baseline

            if np.all(differences == 0):
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = wilcoxon(
                    differences,
                    alternative="two-sided"
                )

            results.append({
                "method": method,
                "metric": metric,
                "statistic": float(statistic),
                "rank_biserial": paired_effect_size(differences),
                "nonzero_pairs": int(np.count_nonzero(differences)),
                "p_value": float(p_value),
                "mean_difference": float(
                    np.mean(differences)
                ),
                "median_difference": float(
                    np.median(differences)
                )
            })

    ordered = sorted(
        range(len(results)),
        key=lambda i: results[i]["p_value"]
    )

    previous = 0.0
    n = len(results)

    for rank, i in enumerate(ordered):
        adjusted = min(
            1.0,
            (n - rank) * results[i]["p_value"]
        )

        adjusted = max(previous, adjusted)
        previous = adjusted

        results[i]["adjusted_p_value"] = adjusted
        results[i]["significant"] = adjusted < 0.05

    return results


def group_analysis(data, recommendations):
    group_names = {
        0: "Niche",
        1: "Moderate",
        2: "Mainstream"
    }

    results = {}

    for group_id, name in group_names.items():
        user_ids = [
            int(u) for u in data["sample"]
            if data["groups"][int(u)] == group_id
        ]

        if not user_ids:
            continue

        results[name] = {}

        for method in METHODS:
            summary, _ = evaluate(
                recommendations[method],
                data,
                data["test_dict"],
                user_ids=user_ids
            )

            results[name][method] = summary

    return results


def robustness_analysis(data, selected, primary_results):
    """Check stability across evaluation-user samples."""

    runs = {"1": primary_results}

    for seed in SEEDS[1:]:
        print(f"\nRobustness sample: seed={seed}", flush=True)

        sample_data = prepare_sample(data, seed)

        results, _, _ = final_evaluation(
            sample_data, selected
        )

        runs[str(seed)] = results

    summary = {}

    for method in METHODS:
        summary[method] = {}

        for metric in [
            "recall", "ndcg", "arp",
            "coverage", "gini", "calibration_kl"
        ]:
            values = [
                runs[str(seed)][method][metric]
                for seed in SEEDS
            ]

            summary[method][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
            }

    return {"runs": runs, "summary": summary}


def plot_validation(results, selected):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, metric, title in zip(
        axes,
        ["recall", "arp", "calibration_kl"],
        ["Recall@10", "Average Popularity", "Calibration KL"]
    ):
        ax.axhline(
            results["baseline"]["0.0"][metric],
            color="black",
            linestyle="--",
            label="ALS"
        )

        for method in METHODS[1:]:
            values = [
                results[method][str(lam)][metric]
                for lam in LAMBDAS
            ]

            ax.plot(
                LAMBDAS, values,
                marker="o",
                label=LABELS[method]
            )

            chosen = selected[method]

            ax.scatter(
                chosen,
                results[method][str(chosen)][metric],
                s=90,
                zorder=5
            )

        ax.set_title(title)
        ax.set_xlabel("Lambda")
        ax.grid(alpha=0.2)

    axes[0].legend(fontsize=8)
    fig.suptitle("Week 10: Validation Lambda Sweep")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig7_validation.png", dpi=150)
    plt.close(fig)


def plot_final(results):
    metric_names = [
        "recall", "ndcg", "arp",
        "coverage", "gini", "calibration_kl"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for ax, metric in zip(axes.flat, metric_names):
        ax.bar(
            ["ALS", "Penalty", "xQuAD", "CP"],
            [results[m][metric] for m in METHODS]
        )

        ax.set_title(metric.replace("_", " ").upper())
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Week 10: Final Test-Set Comparison")
    fig.tight_layout()
    fig.savefig(
        RESULTS / "fig8_final_comparison.png",
        dpi=150
    )
    plt.close(fig)


def plot_robustness(robustness):
    summary = robustness["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, metric in zip(
        axes, ["recall", "arp", "calibration_kl"]
    ):
        means = [
            summary[m][metric]["mean"] for m in METHODS
        ]

        stds = [
            summary[m][metric]["std"] for m in METHODS
        ]

        ax.bar(
            ["ALS", "Penalty", "xQuAD", "CP"],
            means,
            yerr=stds,
            capsize=4
        )

        ax.set_title(metric.replace("_", " ").upper())
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Week 10: Evaluation-Sample Robustness")
    fig.tight_layout()
    fig.savefig(
        RESULTS / "fig9_robustness.png",
        dpi=150
    )
    plt.close(fig)


def main():
    data = prepare_data()

    save_json(
        "week10_split.json",
        data["split_info"]
    )

    save_json("week10_group_boundaries.json", grouping_details(data))

    primary = prepare_sample(data, seed=1)

    selected, validation_results = tune_lambda(primary)

    plot_validation(validation_results, selected)
    save_json("demo_profiles.json", demo_profiles(primary, selected))

    print("\nRunning final test evaluation...", flush=True)

    final, per_user, recommendations = final_evaluation(
        primary, selected
    )

    save_json(
        "week10_final.json",
        {
            "selected_lambdas": selected,
            "results": final
        }
    )

    plot_final(final)

    significance = significance_tests(per_user)

    save_json(
        "week10_significance.json",
        significance
    )

    groups = group_analysis(primary, recommendations)

    save_json("week10_groups.json", groups)

    robustness = robustness_analysis(
        data, selected, final
    )

    save_json(
        "week10_robustness.json",
        robustness
    )

    plot_robustness(robustness)

    print("\nFINAL TEST RESULTS")

    for method in METHODS:
        print(f"\n{LABELS[method]}")

        for metric, value in final[method].items():
            print(f"  {metric}: {value:.4f}")

    print("\nSelected lambdas:", selected)
    print("\nWEEK 10 EXPERIMENT COMPLETE!")


if __name__ == "__main__":
    main()
