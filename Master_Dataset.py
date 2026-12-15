import numpy as np
import pandas as pd

# ==========================================
# STEP 1: LOAD DATASETS
# ==========================================
tracks_df = pd.read_csv("dataset.csv")
hot100_df = pd.read_csv("hot100.csv", low_memory=False)
print(f"Original Tracks Dataset Shape: {tracks_df.shape}")

# ==========================================
# STEP 2: DEDUPLICATE BY TRACK_ID & DROP POPULARITY
# ==========================================
# Keep one row per unique track_id so repeated tracks across genres
# do not leak across train and test splits.
tracks_df = tracks_df.drop_duplicates(subset=["track_id"], keep="first").copy()
print(f"Deduplicated Tracks Shape (by track_id): {tracks_df.shape}")

# Remove 'popularity' because it is not a pre-release audio characteristic.
if "popularity" in tracks_df.columns:
    tracks_df = tracks_df.drop(columns=["popularity"])

# ==========================================
# STEP 3: CREATE CLASSIFICATION TARGET (is_hit)
# ==========================================
# Note: Matching on song title alone can introduce label noise when
# different artists, covers, or remixes share the same track name.
hit_songs = set(hot100_df["Song"].dropna().str.strip().str.lower())
tracks_df["is_hit"] = (
    tracks_df["track_name"]
    .fillna("")
    .str.strip()
    .str.lower()
    .isin(hit_songs)
    .astype(int)
)
print(
    f"Target Variable Created. Hits: {tracks_df['is_hit'].sum()} / {len(tracks_df)} "
    f"({tracks_df['is_hit'].mean() * 100:.2f}%)"
)

# ==========================================
# STEP 4: CATEGORICAL ENCODING (DUMMY VARIABLES)
# ==========================================
df_expanded = pd.get_dummies(
    tracks_df,
    columns=["key", "time_signature", "mode"],
    drop_first=False,
    dtype=int,
)

# ==========================================
# STEP 5: LOGARITHMIC TRANSFORMATIONS
# ==========================================
df_expanded["log_duration"] = np.log1p(df_expanded["duration_ms"])
df_expanded["log_speechiness"] = np.log1p(df_expanded["speechiness"])
df_expanded["log_acousticness"] = np.log1p(df_expanded["acousticness"])
df_expanded["log_instrumentalness"] = np.log1p(df_expanded["instrumentalness"])
df_expanded["log_liveness"] = np.log1p(df_expanded["liveness"])

# ==========================================
# STEP 6: INTERACTION FEATURES
# ==========================================
df_expanded["energy_danceability"] = (
    df_expanded["energy"] * df_expanded["danceability"]
)
df_expanded["valence_energy"] = df_expanded["valence"] * df_expanded["energy"]
df_expanded["acousticness_instrumentalness"] = (
    df_expanded["acousticness"] * df_expanded["instrumentalness"]
)
df_expanded["loudness_tempo"] = df_expanded["loudness"] * df_expanded["tempo"]
df_expanded["speechiness_energy"] = (
    df_expanded["speechiness"] * df_expanded["energy"]
)
df_expanded["liveness_danceability"] = (
    df_expanded["liveness"] * df_expanded["danceability"]
)
df_expanded["acousticness_energy"] = (
    df_expanded["acousticness"] * df_expanded["energy"]
)
df_expanded["valence_danceability"] = (
    df_expanded["valence"] * df_expanded["danceability"]
)

# ==========================================
# STEP 7: POLYNOMIAL FEATURES (NON-LINEARITY)
# ==========================================
continuous_cols = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "loudness",
]

for col in continuous_cols:
    df_expanded[f"{col}_sq"] = df_expanded[col] ** 2
    df_expanded[f"{col}_cubed"] = df_expanded[col] ** 3

# ==========================================
# STEP 8: EXPORT MASTER DATASETS
# ==========================================
print(f"\nFinal Expanded Dataset Shape: {df_expanded.shape}")
df_expanded.to_csv("Master_Spotify_Hit_Prediction_Dataset.csv", index=False)
print("Saved: Master_Spotify_Hit_Prediction_Dataset.csv")

df_expanded.to_excel(
    "Master_Spotify_Hit_Prediction_Excel.xlsx",
    index=False,
    sheet_name="Engineered Features",
)
print("Saved: Master_Spotify_Hit_Prediction_Excel.xlsx")