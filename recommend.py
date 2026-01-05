from joblib import load
import pandas as pd

movie_sim = load("movie_similarity.joblib")
movie_id_to_idx = load("movie_id_to_idx.joblib")
movie_idx_to_id = load("movie_idx_to_id.joblib")
movie_titles = load("movie_titles.joblib")

# --------------------------------------------------
# 6. Recommendation function
# --------------------------------------------------

def recommend_movies(
    movie_title,
    movies,
    movie_sim,
    movie_id_to_idx,
    movie_idx_to_id,
    movie_titles,
    top_n=5
):
    """
    Recommend movies similar to a given movie title
    using item-based collaborative filtering.
    """

    # Get movieId from title
    movie_row = movies[movies["title"] == movie_title]
    if movie_row.empty:
        raise ValueError("Movie title not found in dataset")

    movie_id = movie_row.iloc[0]["movieId"]
    movie_idx = movie_id_to_idx[movie_id]

    # Get similarity row (sparse)
    sim_row = movie_sim[movie_idx]

    # Extract similarities
    sim_scores = list(zip(sim_row.indices, sim_row.data))

    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Remove the movie itself
    sim_scores = [s for s in sim_scores if s[0] != movie_idx]

    # Take top N
    sim_scores = sim_scores[:top_n]

    # Map indices to titles
    recommendations = []
    for idx, score in sim_scores:
        rec_movie_id = movie_idx_to_id[idx]
        rec_title = movie_titles.get(rec_movie_id, "Unknown")
        recommendations.append((rec_title, score))

    return recommendations

# --------------------------------------------------
# 7. Test example
# --------------------------------------------------

if __name__ == "__main__":

    movies = pd.read_csv("movies.csv")

    test_movie = "Fast and the Furious: Tokyo Drift, The (Fast and the Furious 3, The) (2006)"

    print(f"\nRecommendations for '{test_movie}':\n")

    recs = recommend_movies(
        movie_title=test_movie,
        movies=movies,
        movie_sim=movie_sim,
        movie_id_to_idx=movie_id_to_idx,
        movie_idx_to_id=movie_idx_to_id,
        movie_titles=movie_titles,
        top_n=5
    )

    for title, score in recs:
        print(f"{title}  (similarity: {score:.4f})")
