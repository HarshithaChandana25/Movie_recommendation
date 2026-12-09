
"""
Movie Recommendation System - Member 3
MLflow Experiment Tracking and Model Evaluation

Uses:
- TF-IDF Vectorization
- Cosine Similarity
- MLflow Experiment Tracking
- Catalog Coverage
- Intra-list Diversity
- Recommendation Similarity
- Evaluation Time
"""

import os
import time
from pathlib import Path
from itertools import combinations

import mlflow
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_movies.csv"

TRACKING_PATH = PROJECT_ROOT / "mlruns"


# --------------------------------------------------
# LOAD MOVIE DATASET
# --------------------------------------------------

def load_movies(data_path=DEFAULT_DATA_PATH):

    movies = pd.read_csv(data_path)

    required_columns = {
        "movie_id",
        "title",
        "genres",
        "overview"
    }

    missing = required_columns - set(movies.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    movies = movies.dropna(
        subset=["title", "genres", "overview"]
    ).copy()

    movies["content"] = (
        movies["genres"].astype(str)
        + " "
        + movies["overview"].astype(str)
    )

    return movies.reset_index(drop=True)


# --------------------------------------------------
# TF-IDF AND COSINE SIMILARITY
# --------------------------------------------------

def build_similarity_matrix(
    movies,
    max_features=1000,
    ngram_max=1
):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        ngram_range=(1, ngram_max)
    )

    tfidf_matrix = vectorizer.fit_transform(
        movies["content"]
    )

    similarity_matrix = cosine_similarity(
        tfidf_matrix
    )

    return similarity_matrix


# --------------------------------------------------
# MOVIE RECOMMENDATION
# --------------------------------------------------

def recommend_indices(
    similarity_matrix,
    movie_index,
    top_n=5
):

    scores = similarity_matrix[movie_index].copy()

    # Exclude the selected movie itself
    scores[movie_index] = -1

    ranked_indices = np.argsort(scores)[::-1]

    return ranked_indices[:min(
        top_n,
        len(ranked_indices) - 1
    )].tolist()


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate_recommender(
    movies,
    similarity_matrix,
    top_n=5
):

    start_time = time.perf_counter()

    recommended_items = set()

    diversity_scores = []

    similarity_scores = []

    for movie_index in range(len(movies)):

        recommendations = recommend_indices(
            similarity_matrix,
            movie_index,
            top_n
        )

        recommended_items.update(recommendations)

        # Average similarity to the selected movie
        for rec_index in recommendations:

            similarity_scores.append(
                similarity_matrix[movie_index][rec_index]
            )

        # Calculate intra-list diversity
        if len(recommendations) >= 2:

            pair_scores = [
                similarity_matrix[a][b]
                for a, b in combinations(
                    recommendations, 2
                )
            ]

            diversity = 1 - np.mean(pair_scores)

            diversity_scores.append(diversity)

    evaluation_time = time.perf_counter() - start_time

    catalog_coverage = (
        len(recommended_items) / len(movies)
        if len(movies) > 0 else 0
    )

    intra_list_diversity = (
        float(np.mean(diversity_scores))
        if diversity_scores else 0
    )

    mean_similarity = (
        float(np.mean(similarity_scores))
        if similarity_scores else 0
    )

    return {
        "catalog_coverage": float(catalog_coverage),
        "intra_list_diversity": float(intra_list_diversity),
        "mean_recommendation_similarity": float(mean_similarity),
        "evaluation_time_seconds": float(evaluation_time)
    }


# --------------------------------------------------
# RUN ONE MLflow EXPERIMENT
# --------------------------------------------------

def run_experiment(
    movies,
    max_features,
    ngram_max,
    top_n,
    run_name
):

    with mlflow.start_run(run_name=run_name):

        # Log experiment parameters
        mlflow.log_params({

            "max_features": max_features,

            "ngram_range": f"(1, {ngram_max})",

            "top_n": top_n,

            "vectorizer": "TF-IDF",

            "similarity_metric": "Cosine Similarity",

            "dataset_size": len(movies)

        })

        # Build recommendation model
        similarity_matrix = build_similarity_matrix(
            movies,
            max_features,
            ngram_max
        )

        # Evaluate model
        metrics = evaluate_recommender(
            movies,
            similarity_matrix,
            top_n
        )

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Add experiment information
        mlflow.set_tags({

            "project": "Movie Recommendation System",

            "member": "Member 3",

            "approach": "Content Based Filtering"

        })

        print("\nExperiment:", run_name)

        print("--------------------------------")

        for name, value in metrics.items():

            print(f"{name}: {value:.4f}")

        return metrics


# --------------------------------------------------
# RUN MULTIPLE EXPERIMENTS
# --------------------------------------------------

def run_all_experiments(
    data_path=DEFAULT_DATA_PATH
):

    print("Loading movie dataset...")

    movies = load_movies(data_path)

    print("Total movies:", len(movies))

    # Allow the local MLflow file store for this process
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    mlflow.set_tracking_uri(
        TRACKING_PATH.as_uri()
    )

    mlflow.set_experiment(
        "Movie-Recommendation-Experiments"
    )

    # Three different experiment configurations
    configurations = [

        {
            "max_features": 500,
            "ngram_max": 1,
            "top_n": 5,
            "run_name": "baseline_unigrams"
        },

        {
            "max_features": 1000,
            "ngram_max": 2,
            "top_n": 5,
            "run_name": "unigrams_and_bigrams"
        },

        {
            "max_features": 1500,
            "ngram_max": 2,
            "top_n": 3,
            "run_name": "top_3_recommendations"
        }

    ]

    for config in configurations:

        run_experiment(
            movies,
            **config
        )

    print("\n================================")
    print("ALL EXPERIMENTS COMPLETED!")
    print("================================")

    print("MLflow tracking location:")
    print(TRACKING_PATH)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    run_all_experiments()
