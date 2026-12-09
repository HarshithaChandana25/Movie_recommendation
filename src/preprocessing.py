
import pandas as pd
import numpy as np
from pathlib import Path

# Load dataset
data_path = Path(__file__).resolve().parent.parent / "data" / "movies.csv"
movies = pd.read_csv(data_path)

print("Original Dataset Shape:", movies.shape)

# Step 1: Handle missing values
movies = movies.dropna(subset=["movieId", "title", "genres"])

# Step 2: Remove duplicate movie IDs
movies = movies.drop_duplicates(subset=["movieId"])

# Step 3: Clean movie titles
movies["title"] = movies["title"].str.strip()
movies["title"] = movies["title"].str.replace(r"\s+", " ", regex=True)

# Step 4: Clean movie genres
movies["genres"] = movies["genres"].apply(
    lambda x: "|".join(
        genre.strip() for genre in x.split("|")
    )
)

# Display cleaned records
print("\nMovie Titles and Genres After Cleaning:")
print(movies.head(10))

print("\nTotal Movies:", len(movies))

print("\nUnique Genres:")
unique_genres = set()

for genre_list in movies["genres"]:
    unique_genres.update(genre_list.split("|"))

print(sorted(unique_genres))

# Step 5: Save the processed dataset

output_path = Path(__file__).resolve().parent.parent / "data" / "processed_movies.csv"

movies.to_csv(output_path, index=False)

print("\nProcessed dataset saved successfully!")
print("File location:", output_path)

# Verify saved dataset
processed_movies = pd.read_csv(output_path)

print("\nFinal Dataset Shape:", processed_movies.shape)
print("\nFinal Dataset Preview:")
print(processed_movies.head())

