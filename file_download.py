import json
import re
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd

# 1. Download games.json only if not already present (retains per-tag user vote counts)
data_path = Path(__file__).resolve().parent / "data"
data_path.mkdir(exist_ok=True)

file = data_path / "games.json"

if not file.exists():
    kagglehub.dataset_download(
        "fronkongames/steam-games-dataset",
        path="games.json",
        output_dir=str(data_path),
    )

# 2. Load games.json and extract core fields + per-tag vote dictionaries
with open(file, encoding="utf-8") as f:
    raw_games = json.load(f)

rows = []
for app_id_str, item in raw_games.items():
    raw_tags = item.get("tags")
    if isinstance(raw_tags, dict):
        # Keep positive integer vote counts, ordered from highest to lowest votes
        clean_tag_votes = dict(
            sorted(
                ((k.strip(), int(v)) for k, v in raw_tags.items() if k and k.strip() and int(v) > 0),
                key=lambda kv: -kv[1],
            )
        )
    else:
        clean_tag_votes = {}

    raw_genres = [g.strip() for g in (item.get("genres") or []) if g and g.strip()]
    raw_categories = [c.strip() for c in (item.get("categories") or []) if c and c.strip()]
    name = (item.get("name") or "").strip()

    rows.append({
        "app_id": int(app_id_str),
        "name": name if name else None,
        "raw_genres": raw_genres,
        "categories": raw_categories,
        "release_date": (item.get("release_date") or "").strip(),
        "tag_votes_dict": clean_tag_votes,
        "price": item.get("price"),
        "initial_price": float(item.get("initial_price") or 0.0),
        "avg_hours": item.get("average_playtime_forever"),
        "median_hours": item.get("median_playtime_forever"),
        "positive": int(item.get("positive") or 0),
        "negative": int(item.get("negative") or 0),
        "estimated_owners": item.get("estimated_owners") or "",
    })

games = pd.DataFrame(rows)
print("Original shape:", games.shape)


# 3. Clean and filter dataset
def report(step, before, after):
    print(f"  {step:<52} {before:>7} -> {after:>7}  (removed {before - after})")


print("\nCleaning steps:")

n = len(games)
games = games.drop_duplicates(subset="app_id")
report("drop duplicate app_id", n, len(games))

n = len(games)
games = games.dropna(subset=["name", "price", "avg_hours"]).copy()
games = games[games["raw_genres"].map(len) > 0].copy()
report("drop missing name/genres/price/playtime", n, len(games))

n = len(games)
games = games[games["price"] >= 0].copy()
report("price >= 0", n, len(games))

n = len(games)
games = games[games["avg_hours"] > 0].copy()
report("avg playtime > 0 (has tracked playtime)", n, len(games))

# Convert playtime from minutes to hours
games["avg_hours"] = games["avg_hours"].astype(float) / 60.0
games["median_hours"] = games["median_hours"].fillna(0).astype(float) / 60.0

# Drop non-game software & desktop utilities (even when disguised with "Indie"/"Simulation")
GAME_GENRES = {
    "Action", "Adventure", "Casual", "Indie", "Massively Multiplayer",
    "RPG", "Racing", "Simulation", "Sports", "Strategy",
}
SOFTWARE_GENRES = {
    "Utilities", "Design & Illustration", "Animation & Modeling",
    "Audio Production", "Video Production", "Photo Editing",
    "Software Training", "Web Publishing", "Accounting",
    "Game Development", "Education",
}

n = len(games)
has_software_label = games["raw_genres"].apply(lambda gs: any(g in SOFTWARE_GENRES for g in gs)) | (
    games["tag_votes_dict"].apply(lambda td: "Utilities" in td)
)
games = games[~has_software_label].copy()
games["genres"] = games["raw_genres"].apply(lambda gs: ",".join(g for g in gs if g in GAME_GENRES))
games = games[games["genres"] != ""].copy()
report("real game genres & drop disguised software/utilities", n, len(games))

# Drop standalone demos, playtests, prologues, betas, SDKs, and unreleased pages
NON_FULL_GAME_RE = re.compile(
    r"(\bplaytest\b|\bdemo\b|\bprologue\b|\bdedicated server\b|\bsdk\b|\bbenchmark\b|\bbeta$|\(beta\))",
    re.IGNORECASE,
)
UNRELEASED_RE = re.compile(r"(coming soon|to be announced|\btba\b|\btbd\b)", re.IGNORECASE)

n = len(games)
is_demo_or_unreleased = (
    games["name"].apply(lambda nm: bool(NON_FULL_GAME_RE.search(nm)))
    | games["raw_genres"].apply(lambda gs: "Demo" in gs)
    | games["release_date"].apply(lambda rd: bool(UNRELEASED_RE.search(rd)))
)
games = games[~is_demo_or_unreleased].copy()
report("drop demos, playtests, prologues & unreleased", n, len(games))

# Restore initial_price if a paid game happened to be on a 100%-off temporary giveaway,
# then drop unverified/delisted $0 scrapes (e.g. GTA V Legacy, Rocket League, Horizon Zero Dawn)
giveaway_mask = (games["price"] == 0) & (games["initial_price"] > 0)
games.loc[giveaway_mask, "price"] = games.loc[giveaway_mask, "initial_price"]

is_verified_f2p = (
    games["raw_genres"].apply(lambda gs: any(g.lower() == "free to play" for g in gs))
    | games["tag_votes_dict"].apply(lambda td: any(t.lower() == "free to play" for t in td))
    | games["categories"].apply(lambda cs: any(c.lower() == "in-app purchases" for c in cs))
)

n = len(games)
games = games[(games["price"] > 0) | is_verified_f2p].copy()
games["is_free"] = games["price"] == 0
report("verify $0 games are true F2P (drops delisted $0)", n, len(games))

# Require at least one voted user tag
n = len(games)
games = games[games["tag_votes_dict"].map(len) > 0].copy()
report("has at least one user tag with votes > 0", n, len(games))

# Cull botted trading-card farms & broken SteamSpy single-sample playtime glitches,
# while preserving real marathon games (e.g. Dota 2: 1062h avg / 31.5h med, CS2: 565h avg / 104h med)
n = len(games)
avg_to_med_ratio = games["avg_hours"] / np.maximum(games["median_hours"], 1.0 / 60.0)
is_playtime_anomaly = (
    (games["avg_hours"] > 1200.0)
    | (games["median_hours"] > 300.0)
    | ((games["avg_hours"] > 100.0) & (avg_to_med_ratio > 100.0))
)
games = games[~is_playtime_anomaly].copy()
report("drop botted & glitched playtime outliers", n, len(games))

# Serialize tag_votes (JSON dict) and tags (vote-ordered comma string) for clean CSV storage
games["tag_votes"] = games["tag_votes_dict"].apply(json.dumps)
games["tags"] = games["tag_votes_dict"].apply(lambda td: ",".join(td.keys()))

keep_cols = [
    "app_id",
    "name",
    "genres",
    "tags",
    "tag_votes",
    "price",
    "is_free",
    "avg_hours",
    "median_hours",
    "positive",
    "negative",
    "estimated_owners",
]
games = games[keep_cols].reset_index(drop=True)

# 4. Save the cleaned dataset
out_csv = data_path / "steam_games_clean.csv"
games.to_csv(out_csv, index=False, header=True)

print("\nCleaned shape:", games.shape)
print(f"Paid games: {(~games['is_free']).sum():,} | Verified Free-to-Play: {games['is_free'].sum():,}")
print("\nSample rows (with tag_votes):")
print(games[["app_id", "name", "price", "is_free", "avg_hours", "tag_votes"]].head(5).to_string(index=False))

print("\nSummary statistics:")
print(games[["price", "avg_hours", "median_hours"]].describe())

print("\nTop 10 games by average playtime (after outlier culling):")
print(
    games.nlargest(10, "avg_hours")[
        ["name", "price", "is_free", "avg_hours", "median_hours", "positive", "negative"]
    ].to_string(index=False)
)
