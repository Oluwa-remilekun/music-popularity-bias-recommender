# %%
# Imports and project setup

import sys
from pathlib import Path

project_root = Path.cwd()

if project_root.name == "notebooks":
    project_root = project_root.parent

sys.path.insert(0, str(project_root))

from src import data_loading, model, metrics

# %%
# Load the Last.fm dataset

artists, users, plays = data_loading.load_raw()
user_items = data_loading.to_user_items(plays)

print("Loaded:", user_items.shape)

# %%
# Create the original 80/20 train/test split

train, test_dict = data_loading.train_test_split(
    user_items,
    test_frac=0.2,
    seed=0
)

print("Users with a test set:", len(test_dict))
print("Training interactions:", train.nnz)
print("Original interactions:", user_items.nnz)

# %%
# Check for data leakage in a sample of 2,000 users

leaks = 0

for u, test_ids in list(test_dict.items())[:2000]:
    row = train[u].indices

    if any(a in row for a in test_ids):
        leaks += 1

print("Leaks found:", leaks)

# %%
# Check that sampled users still have training data

empty = sum(
    1 for u in list(test_dict.keys())[:2000]
    if train[u].nnz == 0
)

print("Users with empty training rows:", empty)

# %%
# Verify the interaction counts

hidden = sum(len(v) for v in test_dict.values())

print("Hidden interactions:", hidden)
print("Training + hidden:", train.nnz + hidden)
print("Original interactions:", user_items.nnz)

# %%
# Train the exploratory ALS baseline

als = model.train_als(
    train,
    factors=64,
    regularization=0.05,
    iterations=15
)

print("ALS trained.")

# %%
# Generate recommendations for one user

ids, scores = als.recommend(0, train[0], N=10)

print("Top-10 artist recommendations for user 0:")

for artist_id in ids:
    print(artists[artist_id])

# %%
# Verify the recall metric using a small example

recs = [2, 7, 4, 1, 8]
hidden = {2, 4, 9}

print("Recall:", metrics.recall_at_k(recs, hidden, k=5))

# Expected recall: 0.6667