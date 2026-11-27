import os
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

DATA_DIR = "ml-latest-small"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def load_data():
    if not os.path.exists(DATA_DIR):
        urllib.request.urlretrieve(DATA_URL, "ml-latest-small.zip")
        zipfile.ZipFile("ml-latest-small.zip").extractall()
    ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")
    movies = pd.read_csv(f"{DATA_DIR}/movies.csv").set_index("movieId")
    ratings_matrix = ratings.pivot(index="userId", columns="movieId", values="rating")
    return ratings, movies, ratings_matrix


def analyze(ratings, ratings_matrix):
    per_user = ratings_matrix.notna().sum(axis=1)
    per_movie = ratings_matrix.notna().sum(axis=0)
    print(f"Ratings: {len(ratings)}, users: {ratings_matrix.shape[0]}, movies: {ratings_matrix.shape[1]}")
    print(f"Filled cells: {ratings_matrix.notna().values.mean():.2%}")
    print(f"Ratings per user: min {per_user.min()}, median {per_user.median():.0f}, max {per_user.max()}")
    print(f"Ratings per movie: min {per_movie.min()}, median {per_movie.median():.0f}, max {per_movie.max()}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ratings["rating"].value_counts().sort_index().plot.bar(ax=axes[0], title="Rating distribution")
    per_user.plot.hist(bins=50, ax=axes[1], title="Ratings per user")
    per_movie.plot.hist(bins=50, ax=axes[2], log=True, title="Ratings per movie (log)")
    plt.tight_layout()
    plt.show()


def svd_ratings(ratings_matrix, k, fill=2.5):
    R = ratings_matrix.values
    if fill == "mean":
        fill = np.nanmean(R, axis=1, keepdims=True)
    R = np.where(np.isnan(R), fill, R)
    means = R.mean(axis=1, keepdims=True)
    U, sigma, Vt = svds(R - means, k=k, random_state=0)
    return U, sigma, Vt, means


def plot3d(points, labels, title):
    ax = plt.figure(figsize=(9, 7)).add_subplot(projection="3d")
    ax.scatter(*points.T, c=points[:, 0], cmap="viridis", s=40)
    for (x, y, z), label in zip(points, labels):
        ax.text(x, y, z, str(label), fontsize=8)
    ax.set_title(title)
    plt.show()


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60, "display.float_format", "{:.3f}".format)

    ratings, movies, ratings_matrix = load_data()
    print(ratings.head())
    analyze(ratings, ratings_matrix)

    rm = ratings_matrix.dropna(thresh=100, axis=0).dropna(thresh=50, axis=1)
    print("After filtering:", rm.shape)

    U, sigma, Vt, _ = svd_ratings(rm, k=3)
    print("Singular values:", sigma)
    print(f"U (users):\n{pd.DataFrame(U, index=rm.index).head(10)}")
    plot3d(U[:20], rm.index[:20], "Users")

    V = Vt.T
    names = movies.loc[rm.columns, "title"]
    print(f"V (movies):\n{pd.DataFrame(V, index=names).head(10)}")
    plot3d(V[:20], names.iloc[:20].str[:25], "Films")
