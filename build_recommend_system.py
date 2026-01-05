import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Merge datasets
merged = pd.merge(movies, ratings, on="movieId", how="inner")

# Drop unused column
if "timestamp" in merged.columns:
    merged = merged.drop(columns=["timestamp"])

# --------------------------------------------------
# 2. Encode userId and movieId as indices
# --------------------------------------------------

user_cat = merged["userId"].astype("category")
movie_cat = merged["movieId"].astype("category")

user_ids = user_cat.cat.codes
movie_ids = movie_cat.cat.codes

# --------------------------------------------------
# 3. Build sparse user-movie matrix
# --------------------------------------------------

user_movie_sparse = csr_matrix(
    (merged["rating"], (user_ids, movie_ids))
)

# --------------------------------------------------
# 4. Compute item-item (movie) similarity
# --------------------------------------------------

movie_sim = cosine_similarity(user_movie_sparse.T, dense_output=False)

from joblib import dump


# --------------------------------------------------
# 5. Create index mappings
# --------------------------------------------------

movie_idx_to_id = dict(enumerate(movie_cat.cat.categories))
movie_id_to_idx = {v: k for k, v in movie_idx_to_id.items()}

movie_titles = movies.set_index("movieId")["title"].to_dict()

dump(movie_sim, "movie_similarity.joblib")
dump(movie_id_to_idx, "movie_id_to_idx.joblib")
dump(movie_idx_to_id, "movie_idx_to_id.joblib")
dump(movie_titles, "movie_titles.joblib")

input()
