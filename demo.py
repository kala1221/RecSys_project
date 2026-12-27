"""Fit the project's Cython kernel to a tiny synthetic bookshelf."""

import numpy as np
import pyximport
from scipy.sparse import csr_matrix

pyximport.install(language_level=3)
from Algorithms.SLIM_WARP import do_some_training_WARP


def fit(interactions, steps=500):
    """Train on a small binary user-by-book matrix."""
    train = csr_matrix(interactions, dtype=np.float64, copy=True)
    train.eliminate_zeros()
    loss, weights = do_some_training_WARP(
        train, initial_learning_rate=0.1, regularization=0.0, decay_rate=1.0,
        num_iterations=steps, existing_item_item_S=None, gamma=1.0,
    )
    return loss, np.asarray(weights)


def recommend(profile, weights, k=2):
    """Rank only unread books, breaking score ties by book index."""
    profile = np.asarray(profile)
    scores = profile @ weights
    unread = np.flatnonzero(profile == 0)
    return unread[np.argsort(-scores[unread], kind="stable")[:k]]


def main():
    titles = ["Orbits", "Moonrise", "Starlight", "Herbs", "Bread", "Soup"]
    # Six readers, with two clusters of books that tend to be read together.
    interactions = [
        [1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1, 1],
    ]
    np.random.seed(42)  # Controls the shuffle. Negative sampling uses C rand().
    _, weights = fit(interactions)
    profile = [1, 0, 0, 0, 0, 0]
    ranked = recommend(profile, weights)
    print("Already read:", titles[0])
    print("Recommended:", ", ".join(titles[i] for i in ranked))


if __name__ == "__main__":
    main()
