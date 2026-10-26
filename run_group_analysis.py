"""Analyze recommendation performance by listener group."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import popularity, metrics
from src.experiment import prepare_experiment, generate_recommendations


# 1. Prepare the experiment
print("Preparing experiment...", flush=True)

data = prepare_experiment()

train = data["train"]
pop = data["pop"]
sample = data["sample"]


# 2. Group listeners by mainstream preference
groups = popularity.user_mainstream_groups(
    train,
    pop,
    n_groups=3
)


# 3. Define group names
group_names = {
    0: "Niche",
    1: "Moderate",
    2: "Mainstream"
}


# 4. Count evaluation users in each group
for group_id, name in group_names.items():

    count = sum(
        groups[int(u)] == group_id
        for u in sample
    )

    print(f"{name}: {count} users")


print("Listener grouping complete!")


# ---------------------------------------------------
# 5. Calculate calibration error
# ---------------------------------------------------

def calibration_error(recs, target, bins, alpha=0.01):
    """
    Measure how closely recommendations match
    a user's historical popularity preferences.

    Lower KL divergence means better calibration.
    """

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


# ---------------------------------------------------
# 6. Evaluate recommendations for one group
# ---------------------------------------------------

def evaluate_group(recommendations, user_ids, targets):
    """
    Calculate average recommendation metrics
    for a particular listener group.
    """

    recalls = []
    ndcgs = []
    arps = []
    calibration_scores = []

    for u in user_ids:

        recs = recommendations[u]

        recalls.append(
            metrics.recall_at_k(
                recs,
                data["test_dict"][u]
            )
        )

        ndcgs.append(
            metrics.ndcg_at_k(
                recs,
                data["test_dict"][u]
            )
        )

        arps.append(
            np.mean(
                pop[np.asarray(recs, dtype=int)]
            )
        )

        calibration_scores.append(
            calibration_error(
                recs,
                targets[u],
                data["bins"]
            )
        )

    return {
        "users": len(user_ids),
        "recall": round(float(np.mean(recalls)), 4),
        "ndcg": round(float(np.mean(ndcgs)), 4),
        "arp": round(float(np.mean(arps)), 1),
        "calibration_kl": round(
            float(np.mean(calibration_scores)),
            4
        )
    }

# ---------------------------------------------------
# 7. Prepare listener groups and preferences
# ---------------------------------------------------

group_users = {
    name: [
        int(u)
        for u in sample
        if groups[int(u)] == group_id
    ]
    for group_id, name in group_names.items()
}

targets = popularity.user_target_distribution(
    train,
    data["bins"],
    users=sample
)

for u in sample:
    u = int(u)

    if u not in targets:
        targets[u] = np.array([1/3, 1/3, 1/3])


# ---------------------------------------------------
# 8. Evaluate all listener groups
# ---------------------------------------------------

def evaluate_all_groups(recommendations):
    return {
        name: evaluate_group(
            recommendations,
            user_ids,
            targets
        )
        for name, user_ids in group_users.items()
    }


# ---------------------------------------------------
# 9. Run the comparison
# ---------------------------------------------------

lambdas = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

results = {
    "baseline": {},
    "penalty": {},
    "xquad": {},
    "cp": {}
}

print("\nEvaluating recommendations...", flush=True)

for lam in lambdas:

    recommendations = generate_recommendations(
        data,
        lam=lam
    )

    if lam == 0.0:
        results["baseline"] = evaluate_all_groups(
            recommendations["baseline"]
        )

    for method in ["penalty", "xquad", "cp"]:
        results[method][str(lam)] = evaluate_all_groups(
            recommendations[method]
        )

    print(f"Finished lambda={lam}", flush=True)


# ---------------------------------------------------
# 10. Save results
# ---------------------------------------------------

Path("results").mkdir(exist_ok=True)

with open("results/group_comparison.json", "w") as file:
    json.dump(results, file, indent=2)

print("Saved results/group_comparison.json")


# ---------------------------------------------------
# 11. Generate comparison figures
# ---------------------------------------------------

method_labels = {
    "penalty": "Popularity Penalty",
    "xquad": "Binary xQuAD",
    "cp": "Calibrated Popularity"
}

for metric, filename, ylabel in [
    ("recall", "fig4_group_recall.png", "Recall@10"),
    ("arp", "fig5_group_popularity.png", "Average Recommendation Popularity"),
    ("calibration_kl", "fig6_group_calibration.png", "Calibration KL (lower is better)")
]:

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, group_name in zip(
        axes,
        ["Niche", "Moderate", "Mainstream"]
    ):

        baseline_value = results["baseline"][group_name][metric]

        ax.axhline(
            baseline_value,
            color="black",
            linestyle="--",
            label="ALS Baseline"
        )

        for method, label in method_labels.items():

            values = [
                results[method][str(lam)][group_name][metric]
                for lam in lambdas
            ]

            ax.plot(
                lambdas,
                values,
                marker="o",
                label=label
            )

        ax.set_title(group_name)
        ax.set_xlabel("Lambda")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)

    axes[0].legend(fontsize=8)

    fig.suptitle(f"{ylabel} by Listener Group")
    plt.tight_layout()

    plt.savefig(
        f"results/{filename}",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

print("\nGROUP ANALYSIS COMPLETE!")