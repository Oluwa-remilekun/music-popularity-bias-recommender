"""Four-way comparison: ALS vs Penalty vs Binary xQuAD vs Calibrated Popularity."""

import time
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from implicit.nearest_neighbours import bm25_weight

from src import data_loading, popularity, model, metrics, rerank


# ---------------------------------------------------
# 1. Load data and train ALS
# ---------------------------------------------------

t0 = time.time()
Path("results").mkdir(exist_ok=True)

artists, users, plays = data_loading.load_raw()

ui = data_loading.to_user_items(plays)

train, test_dict = data_loading.train_test_split(
    ui,
    test_frac=0.2,
    seed=0
)

pop = popularity.artist_popularity(train).astype(float)

is_head = popularity.head_tail_split(
    pop,
    head_frac=0.2
)

bins = popularity.popularity_bins(pop)

n_artists = train.shape[1]

print(f"Data and split ready ({time.time()-t0:.0f}s)")


tw = bm25_weight(
    train,
    K1=100,
    B=0.8
).tocsr()

als = model.train_als(
    tw,
    factors=64,
    iterations=12,
    random_state=0
)

print(f"ALS trained ({time.time()-t0:.0f}s)")


# ---------------------------------------------------
# 2. Generate recommendations
# ---------------------------------------------------

rng = np.random.default_rng(1)

sample = rng.choice(
    np.array(sorted(test_dict.keys())),
    size=3000,
    replace=False
)

cand = model.recommend_all(
    als,
    train,
    sample,
    N=80
)


# User tail preferences for xQuAD

p_tail = {}

for u in sample:
    u = int(u)
    arts = train[u].indices

    p_tail[u] = (
        float(np.mean(~is_head[arts]))
        if len(arts)
        else 0.5
    )


# User head/mid/tail preferences for CP

targets = popularity.user_target_distribution(
    train,
    bins,
    users=sample
)

# Fallback for users without training interactions
for u in sample:
    if int(u) not in targets:
        targets[int(u)] = np.array([1/3, 1/3, 1/3])


print(f"Candidates ready ({time.time()-t0:.0f}s)")


# ---------------------------------------------------
# 3. Evaluation function
# ---------------------------------------------------

def score(recs):

    R = np.mean([
        metrics.recall_at_k(
            recs[int(u)],
            test_dict[int(u)]
        )
        for u in sample
    ])

    N_ = np.mean([
        metrics.ndcg_at_k(
            recs[int(u)],
            test_dict[int(u)]
        )
        for u in sample
    ])

    return {
        "recall": round(float(R), 4),
        "ndcg": round(float(N_), 4),
        "arp": round(
            metrics.average_recommendation_popularity(recs, pop),
            1
        ),
        "coverage": round(
            metrics.catalog_coverage(recs, n_artists),
            5
        ),
        "gini": round(
            metrics.gini_index(recs, n_artists),
            4
        )
    }


# ---------------------------------------------------
# 4. Evaluate ALS baseline
# ---------------------------------------------------

baseline_recs = {}

for u in sample:
    ids, sc = cand[int(u)]

    baseline_recs[int(u)] = list(
        np.asarray(ids)[np.argsort(-np.asarray(sc))[:10]]
    )

baseline_results = score(baseline_recs)

print("ALS baseline:", baseline_results)


# ---------------------------------------------------
# 5. Run all three mitigation methods
# ---------------------------------------------------

lams = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]

out = {
    "baseline": baseline_results,
    "penalty": {},
    "xquad": {},
    "cp": {}
}

for lam in lams:

    recs_p = {}
    recs_x = {}
    recs_cp = {}

    for u in sample:

        u = int(u)

        ids, sc = cand[u]

        recs_p[u] = list(
            rerank.rerank_popularity_penalty(
                ids, sc, pop,
                lam=lam,
                N=10
            )
        )

        recs_x[u] = list(
            rerank.rerank_binary_xquad(
                ids, sc, is_head,
                p_tail[u],
                lam=lam,
                N=10
            )
        )

        recs_cp[u] = list(
            rerank.rerank_calibrated_popularity(
                ids, sc, bins,
                targets[u],
                lam=lam,
                N=10
            )
        )

    out["penalty"][lam] = score(recs_p)
    out["xquad"][lam] = score(recs_x)
    out["cp"][lam] = score(recs_cp)

    print(
        f"lambda={lam} | "
        f"Penalty Recall={out['penalty'][lam]['recall']} "
        f"ARP={out['penalty'][lam]['arp']} | "
        f"xQuAD Recall={out['xquad'][lam]['recall']} "
        f"ARP={out['xquad'][lam]['arp']} | "
        f"CP Recall={out['cp'][lam]['recall']} "
        f"ARP={out['cp'][lam]['arp']}",
        flush=True
    )


# ---------------------------------------------------
# 6. Save results
# ---------------------------------------------------

with open("results/comparison.json", "w") as f:
    json.dump(out, f, indent=2)


# ---------------------------------------------------
# 7. Generate four-way comparison figure
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

for name, color, label in [
    ("penalty", "#1C7293", "Popularity Penalty"),
    ("xquad", "#E8A33D", "Binary xQuAD"),
    ("cp", "#6A4C93", "Calibrated Popularity")
]:

    recalls = [
        out[name][lam]["recall"]
        for lam in lams
    ]

    arps = [
        out[name][lam]["arp"]
        for lam in lams
    ]

    plt.plot(
        arps,
        recalls,
        "-o",
        color=color,
        label=label
    )

    for lam, x, y in zip(lams, arps, recalls):
        plt.annotate(
            str(lam),
            (x, y),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8
        )


plt.scatter(
    baseline_results["arp"],
    baseline_results["recall"],
    color="black",
    marker="*",
    s=180,
    label="ALS Baseline",
    zorder=5
)

plt.gca().invert_xaxis()

plt.xlabel("Average Recommendation Popularity (lower = less popular)")
plt.ylabel("Recall@10 (higher = more accurate)")

plt.title("Four-way accuracy–popularity trade-off")

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/fig3_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(
    f"DONE ({time.time()-t0:.0f}s) "
    "-> results/comparison.json "
    "+ results/fig3_comparison.png"
)