
# %%
# --- Cell 1: imports ---
# First, in the VS Code terminal: pip install -r requirements.txt
import sys
sys.path.append("..")          # lets us import the code in ../src
from src import data_loading, popularity

print("imports OK")

# %%
# --- Cell 2: load the dataset (first run downloads ~176 MB, then it's cached) ---
artists, users, plays = data_loading.load_raw()
print("plays shape:", plays.shape)
print("num artists:", len(artists))
print("num users:  ", len(users))

# (plays is artists x users — we'll flip it next.)
import numpy as np
user_items = data_loading.to_user_items(plays)
listeners = popularity.artist_popularity(user_items)
top10 = np.argsort(listeners)[::-1][:10]
for i in top10:
    print(artists[i], "-", int(listeners[i]), "listeners")
# %%

print(artists[:50])
# %%
user_items = data_loading.to_user_items(plays)
listeners = popularity.artist_popularity(user_items)
from pathlib import Path

project_root = Path.cwd()

if project_root.name == "notebooks":
    project_root = project_root.parent

results_dir = project_root / "results"
results_dir.mkdir(exist_ok=True)

popularity.long_tail_plot(
    listeners,
    save_path=str(results_dir / "fig1_longtail.png")
)
# %%
