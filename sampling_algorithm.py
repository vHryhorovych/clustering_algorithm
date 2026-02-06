from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.neighbors import NearestNeighbors
import numpy as np
from joblib import Parallel, delayed, cpu_count
from tqdm import tqdm
from dc_dist import get_reach_dists, get_dc_dist_matrix
from scipy import stats


def sample_single_mst(X_realization, subset_size, min_points, random_state=None):
    """
    Runs a single iteration of MST clustering on a data subset.

    random_state: int or None. If int, used for reproducible subset sampling
    (required when running in parallel, since worker processes don't inherit
    the main process RNG state).
    """
    n_total = X_realization.shape[0]
    rng = np.random.default_rng(random_state)
    subset_indices = rng.choice(n_total, size=subset_size, replace=False)

    mask = np.ones(n_total, dtype=bool)
    mask[subset_indices] = False
    remaining_indices = np.where(mask)[0]

    X_subset = X_realization[subset_indices]
    X_remaining = X_realization[remaining_indices]

    dist_matrix = get_reach_dists(squareform(pdist(X_subset, metric="euclidean")))
    mst_matrix = minimum_spanning_tree(dist_matrix)

    knn = NearestNeighbors(n_neighbors=1)
    knn.fit(X_subset)

    dc_dist_matrix = get_dc_dist_matrix(
        X_subset, min_points=min_points, use_parallel=False
    )

    return {
        "X_subset": X_subset,
        "X_remaining": X_remaining,
        "mst_matrix": mst_matrix,
        "dist_matrix": dist_matrix,
        "knn_model": knn,
        "dc_dist_matrix": dc_dist_matrix,
    }


def sample_msts_parallel(X, subset_size, min_points, m_samples, random_state=None):
    n_jobs = max(1, cpu_count() - 1)

    print(f"Running {m_samples} MST iterations on {n_jobs} cores...")

    # Per-iteration seed so each parallel worker gets reproducible RNG
    def _seed_for_k(k):
        return (random_state + k) if random_state is not None else None

    results = Parallel(n_jobs=n_jobs)(
        delayed(sample_single_mst)(
            X[:, k, :], subset_size, min_points, random_state=_seed_for_k(k)
        )
        for k in tqdm(range(m_samples))
    )

    return results


def compute_deterministic_mutual_reach_matrix(
    X_all_samples, results, agg_method="mean", show_progress=True
):
    """
    Compute a deterministic mutual reachability distance matrix by aggregating
    m MST samples using the specified aggregation method.

    For each pair of points (i, j), this function:
    1. Maps both points to their nearest proxy in each sample's subset
    2. Computes the bottleneck distance as max of:
       - dc_dist between the proxies
       - Euclidean distance from point i to its proxy
       - Euclidean distance from point j to its proxy
    3. Aggregates distances across all samples using the specified method

    Args:
        X_all_samples: Array of shape (n_points, m_samples, n_features)
        results: List of dictionaries from sample_msts_parallel
        agg_method: Aggregation method - one of 'min', 'max', 'mean', 'median', 'mode'
        show_progress: Whether to show a progress bar

    Returns:
        dist_matrix: Array of shape (n_points, n_points) with aggregated distances.
    """

    valid_methods = ["min", "max", "mean", "median", "mode"]
    if agg_method not in valid_methods:
        raise ValueError(
            f"agg_method must be one of {valid_methods}, got '{agg_method}'"
        )

    n_points = X_all_samples.shape[0]
    m_samples = len(results)

    if agg_method == "min":
        dist_matrix = np.full((n_points, n_points), np.inf, dtype=np.float64)
        agg_func = np.minimum
    elif agg_method == "max":
        dist_matrix = np.full((n_points, n_points), -np.inf, dtype=np.float64)
        agg_func = np.maximum
    else:
        all_sample_dists = np.zeros((m_samples, n_points, n_points), dtype=np.float64)
        agg_func = None

    iterator = enumerate(results)
    if show_progress:
        iterator = tqdm(
            iterator,
            total=m_samples,
            desc=f"Computing deterministic matrix ({agg_method})",
        )

    for k, res in iterator:
        X_curr = X_all_samples[:, k, :]  # (n_points, n_features)

        # Map all original points to their nearest proxy in the subset (vectorized)
        # Returns both distances and indices of shape (n_points,)
        proxy_distances, proxy_indices = res["knn_model"].kneighbors(
            X_curr, return_distance=True
        )
        proxy_distances = proxy_distances.ravel()  # (n_points,)
        proxy_indices = proxy_indices.ravel()  # (n_points,)

        dc_dist = res["dc_dist_matrix"]

        # For each pair (i, j), the bottleneck distance is:
        # max(dc_dist[proxy_i, proxy_j], dist(i, proxy_i), dist(j, proxy_j))
        proxy_dc_dist = dc_dist[np.ix_(proxy_indices, proxy_indices)]

        # Create matrices for the proxy distances:
        # - dist_to_proxy_i[i, j] = distance from point i to its proxy
        # - dist_to_proxy_j[i, j] = distance from point j to its proxy
        dist_to_proxy_i = proxy_distances[
            :, np.newaxis
        ]  # (n_points, 1) broadcasts to (n_points, n_points)
        dist_to_proxy_j = proxy_distances[
            np.newaxis, :
        ]  # (1, n_points) broadcasts to (n_points, n_points)

        sample_dist = np.maximum(
            np.maximum(proxy_dc_dist, dist_to_proxy_i), dist_to_proxy_j
        )

        if agg_func is not None:
            agg_func(dist_matrix, sample_dist, out=dist_matrix)
        else:
            all_sample_dists[k] = sample_dist

    if agg_method == "mean":
        dist_matrix = np.mean(all_sample_dists, axis=0)
    elif agg_method == "median":
        dist_matrix = np.median(all_sample_dists, axis=0)
    elif agg_method == "mode":
        dist_matrix = stats.mode(all_sample_dists, axis=0, keepdims=False).mode

    return dist_matrix
