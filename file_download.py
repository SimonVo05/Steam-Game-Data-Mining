import json
import re
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd

# 1. Download games.json only if not already present.
# Unlike games.csv (which flattens tags into plain names and drops vote counts),
# games.json from the same Kaggle dataset preserves {"Tag Name": vote_count}.
data_path = Path(__file__).resolve().parent / "data"
data_path.mkdir(exist_ok=True)

file = data_path / "games.json"

if not file.exists():
    kagglehub.dataset_download(
        "fronkongames/steam-games-dataset",
        path="games.json",
        output_dir=str(data_path),
    )

# 2. Load games.json and extract core fields + per-tag user vote dictionaries
with open(file, encoding="utf-8") as f:
    raw_games = json.load(f)

rows = []
for app_id_str, item in raw_games.items():
    raw_tags = item.get("tags")
    if isinstance(raw_tags, dict):
        # Keep tags with positive vote counts, sorted from most votes to fewest votes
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
    devs = [d.strip() for d in (item.get("developers") or []) if d and d.strip()]
    name = (item.get("name") or "").strip()

    pos = int(item.get("positive") or 0)
    neg = int(item.get("negative") or 0)
    avg_min = item.get("average_playtime_forever")
    med_min = item.get("median_playtime_forever")

    # In SteamSpy data, 0 minutes means "unobserved/missing playtime" (not 0 minutes played),
    # so convert 0 to NaN rather than throwing out real games or treating missing data as 0 hours.
    avg_hours = (float(avg_min) / 60.0) if (avg_min is not None and avg_min > 0) else np.nan
    median_hours = (float(med_min) / 60.0) if (med_min is not None and med_min > 0) else np.nan

    rows.append({
        "app_id": int(app_id_str),
        "name": name if name else None,
        "primary_developer": devs[0].lower() if devs else "",
        "raw_genres": raw_genres,
        "categories": raw_categories,
        "release_date": (item.get("release_date") or "").strip(),
        "tag_votes_dict": clean_tag_votes,
        "n_tags": len(clean_tag_votes),
        "total_tag_votes": sum(clean_tag_votes.values()),
        "price": item.get("price"),
        "initial_price": float(item.get("initial_price") or 0.0),
        "avg_hours": avg_hours,
        "median_hours": median_hours,
        "positive": pos,
        "negative": neg,
        "total_reviews": pos + neg,
        "estimated_owners": item.get("estimated_owners") or "",
    })

games = pd.DataFrame(rows)
print("Original shape:", games.shape)


# 3. Clean and filter dataset
def report(step, before, after):
    print(f"  {step:<55} {before:>7} -> {after:>7}  (removed {before - after})")


print("\nCleaning steps:")

# Cut 1: Remove duplicate Steam AppIDs so each store ID appears at most once.
n = len(games)
games = games.drop_duplicates(subset="app_id")
report("drop duplicate app_id", n, len(games))

# Cut 2: Remove incomplete store stubs missing a title, store genre list, or price.
n = len(games)
games = games.dropna(subset=["name", "price"]).copy()
games = games[games["raw_genres"].map(len) > 0].copy()
report("drop missing name/genres/price", n, len(games))

# Cut 3: Sanity check against negative prices (keeps $0.00 games for verification below).
n = len(games)
games = games[games["price"] >= 0].copy()
report("price >= 0", n, len(games))

# Cut 4: Remove non-game desktop software and utilities.
# Apps like Wallpaper Engine, Krita, Crosshair X, VTube Studio, and RPG Maker also tag
# themselves "Indie" or "Simulation", so we check for software labels BEFORE keeping game genres.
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

# Cut 5: Remove demos, playtests, free teaser prologues, betas, SDKs, and unreleased pages
# so we only compare full released games (not 30-minute teaser slices like "Riftbreaker: Prologue").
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

# Cut 6: Remove delisted or bundle-only paid games that scraped as $0.00.
# When Steam removes a standalone buy button (e.g. GTA V Legacy, Rocket League, Yakuza 0,
# Horizon Zero Dawn Complete Edition), the scraper records price = 0.0 instead of NaN.
# First restore initial_price if a game is on a temporary 100%-off giveaway; then require
# $0 games to carry an explicit "Free to Play" genre/tag or "In-App Purchases" store category.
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

# Cut 7: Deduplicate regional/edition sub-AppIDs sharing the same title and developer
# (e.g. Rainbow Six Siege, Portal 2, Civ V, and Tomb Raider have extra regional/edition AppIDs).
# Sort so we always keep the canonical main AppID (with tracked playtime and highest reviews).
n = len(games)
games["_has_playtime"] = games["avg_hours"].notna()
games["_name_lower"] = games["name"].str.lower()
games = games.sort_values(
    by=["_has_playtime", "total_reviews", "total_tag_votes"],
    ascending=[False, False, False],
)
games = games.drop_duplicates(subset=["_name_lower", "primary_developer"], keep="first").copy()
report("deduplicate regional/edition sub-AppIDs", n, len(games))

# Cut 8: Filter by actual community engagement (Steam user reviews & community tag votes)
# instead of third-party SteamSpy playtime > 0.
# Requiring >= 50 reviews, >= 50 total tag votes, and >= 3 distinct tags matches Steam's own
# threshold for established ratings, ensuring tags come from real players rather than default
# developer tags while rescuing 2025-2026 releases and pure freeware hits (e.g. HoloCure).
MIN_REVIEWS = 50
MIN_TAG_VOTES = 50
MIN_TAGS = 3

n = len(games)
has_community_signal = (
    (games["total_reviews"] >= MIN_REVIEWS)
    & (games["total_tag_votes"] >= MIN_TAG_VOTES)
    & (games["n_tags"] >= MIN_TAGS)
)
games = games[has_community_signal].copy()
report(
    f"reviews >= {MIN_REVIEWS}, tag_votes >= {MIN_TAG_VOTES}, n_tags >= {MIN_TAGS}",
    n,
    len(games),
)

# Cut 9: Among games with observed playtime, drop outrageous botted or glitched playtime records
# while keeping real marathon games (e.g. Dota 2 = 1062h avg / 31.5h med; CS2 = 565h avg / 104h med)
# and keeping valid games whose playtime is simply unobserved (NaN).
# Specifically drops:
#   - avg_hours > 1200: impossible global averages across all owners (e.g. Avem33 at 57,159h = 6.5 yrs)
#   - median_hours > 300: broken 1-profile SteamSpy samples (e.g. 3-hour visual novels reporting 1,500h median)
#   - avg_hours > 100 with avg/median > 100x: trading-card bot farms idling cheap games (e.g. KAMI: 3279h avg vs 1.6h med)
n = len(games)
avg_to_med_ratio = games["avg_hours"] / np.maximum(games["median_hours"].fillna(0), 1.0 / 60.0)
is_playtime_anomaly = games["avg_hours"].notna() & (
    (games["avg_hours"] > 1200.0)
    | (games["median_hours"].fillna(0) > 300.0)
    | ((games["avg_hours"] > 100.0) & (avg_to_med_ratio > 100.0))
)
games = games[~is_playtime_anomaly].copy()
report("drop botted & glitched playtime outliers", n, len(games))

# Compute clean, hack-free evaluation & value columns:
#   - review_score: player approval rate in [0, 1] (every kept game has >= 50 reviews)
#   - hours_per_dollar: exact avg_hours / price for Paid games (NaN for Free games to avoid dividing by $0 or adding +$1)
#   - value_percentile: within-regime percentile rank in (0, 1] so Paid and Free games can be compared on one scale
#       * Paid games ranked against Paid peers by (avg_hours / price)
#       * Free games ranked against Free peers by retention (avg_hours)
games = games.sort_values("app_id").reset_index(drop=True)
games["review_score"] = games["positive"] / games["total_reviews"]
games["hours_per_dollar"] = np.where(~games["is_free"], games["avg_hours"] / games["price"], np.nan)

games["value_percentile"] = np.nan
paid_play_mask = (~games["is_free"]) & games["avg_hours"].notna()
free_play_mask = games["is_free"] & games["avg_hours"].notna()
games.loc[paid_play_mask, "value_percentile"] = games.loc[paid_play_mask, "hours_per_dollar"].rank(pct=True)
games.loc[free_play_mask, "value_percentile"] = games.loc[free_play_mask, "avg_hours"].rank(pct=True)

# Serialize tag_votes (JSON dict) and tags (vote-ordered comma string) for clean CSV storage
games["tag_votes"] = games["tag_votes_dict"].apply(json.dumps)
games["tags"] = games["tag_votes_dict"].apply(lambda td: ",".join(td.keys()))

keep_cols = [
    "app_id",
    "name",
    "genres",
    "tags",
    "tag_votes",
    "n_tags",
    "total_tag_votes",
    "price",
    "is_free",
    "avg_hours",
    "median_hours",
    "hours_per_dollar",
    "value_percentile",
    "positive",
    "negative",
    "total_reviews",
    "review_score",
    "estimated_owners",
]
games = games[keep_cols]

# 4. Save combined dataset AND split Paid / Free-to-Play datasets
games_paid = games[~games["is_free"]].reset_index(drop=True)
games_free = games[games["is_free"]].reset_index(drop=True)

games.to_csv(data_path / "steam_games_clean.csv", index=False, header=True)
games_paid.to_csv(data_path / "steam_games_paid.csv", index=False, header=True)
games_free.to_csv(data_path / "steam_games_free.csv", index=False, header=True)

print("\nSaved datasets:")
print(f"  Combined (steam_games_clean.csv): {len(games):,} games (tracked playtime on {games['avg_hours'].notna().sum():,})")
print(f"  Paid     (steam_games_paid.csv):  {len(games_paid):,} games (tracked playtime on {games_paid['avg_hours'].notna().sum():,})")
print(f"  Free     (steam_games_free.csv):  {len(games_free):,} games (tracked playtime on {games_free['avg_hours'].notna().sum():,})")

print("\nSummary statistics (Paid games):")
print(games_paid[["price", "avg_hours", "hours_per_dollar", "value_percentile", "review_score"]].describe())

print("\nSummary statistics (Free-to-Play games):")
print(games_free[["avg_hours", "value_percentile", "review_score", "total_reviews", "total_tag_votes"]].describe())

print("\nTop 10 games by average playtime (observed):")
print(
    games.dropna(subset=["avg_hours"]).nlargest(10, "avg_hours")[
        ["name", "price", "is_free", "avg_hours", "median_hours", "total_reviews"]
    ].to_string(index=False)
)
