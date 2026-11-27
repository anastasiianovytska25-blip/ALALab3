import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task2_part1 import load_data, svd_ratings


def predict(ratings_matrix, k, fill=2.5):
    U, sigma, Vt, means = svd_ratings(ratings_matrix, k, fill)
    all_user_predicted_ratings = U @ np.diag(sigma) @ Vt + means
    return pd.DataFrame(all_user_predicted_ratings, index=ratings_matrix.index, columns=ratings_matrix.columns)


def rmse_known(preds_df, ratings_matrix):
    known = ratings_matrix.notna().values
    return np.sqrt(np.mean((preds_df.values[known] - ratings_matrix.values[known]) ** 2))


def compare_k(ratings_matrix, ks):
    unknown = ratings_matrix.isna().values
    rows = []
    for k in ks:
        preds = predict(ratings_matrix, k)
        rows.append({"k": k,
                     "RMSE on known ratings": rmse_known(preds, ratings_matrix),
                     "std of new predictions": preds.values[unknown].std()})
    results = pd.DataFrame(rows).set_index("k")
    print(results.round(3))
    results.plot(subplots=True, marker="o", logx=True, grid=True, figsize=(10, 6))
    plt.show()


def recommend(user_id, preds_only, movies, n=10):
    top = preds_only.loc[user_id].nlargest(n)
    return movies.loc[top.index, ["title", "genres"]].assign(predicted=top.values.round(2))


def compare_fill(ratings_matrix, movies, k, user_id):
    table = {}
    for fill in [0, 2.5, "mean"]:
        preds = predict(ratings_matrix, k, fill)
        column = f"fill={fill} (RMSE {rmse_known(preds, ratings_matrix):.2f})"
        table[column] = recommend(user_id, preds.where(ratings_matrix.isna()), movies, n=5)["title"].values
    print(pd.DataFrame(table))


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60, "display.float_format", "{:.3f}".format)

    _, movies, ratings_matrix = load_data()
    rm = ratings_matrix.dropna(thresh=50, axis=0).dropna(thresh=50, axis=1)
    print("Matrix size:", rm.shape)
    print(f"Before prediction:\n{rm.iloc[:10, :12]}\n")

    compare_k(rm, [1, 2, 3, 5, 10, 20, 50, 100, 200, min(rm.shape) - 1])

    K = 10
    preds_df = predict(rm, K)
    print(f"\nAfter prediction (k={K}):\n{preds_df.iloc[:10, :12]}")
    print(f"RMSE on known ratings: {rmse_known(preds_df, rm):.3f}")

    preds_only = preds_df.where(rm.isna())
    print(f"\nOnly predicted:\n{preds_only.iloc[:10, :12]}")

    rec = recommend(1, preds_only, movies)
    print("\nRecommended movie IDs:", list(rec.index))
    print(rec)

    for user_id in rm.index[1:4]:
        print(f"\nUser {user_id}:\n{recommend(user_id, preds_only, movies)}")

    print("\nTop-5 for user 1 with different fill values:")
    compare_fill(rm, movies, K, user_id=1)
