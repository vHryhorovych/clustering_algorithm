from joblib import Parallel, delayed, cpu_count
import numpy as np
from tqdm.notebook import tqdm
from scipy import stats


def get_pairs(X_means, y_true, n_pairs=500):
    """
    Generate pairs of points for validation.

    Returns balanced sets of same-cluster and different-cluster pairs,
    with deduplication and efficient cluster index precomputation.
    """
    target_per_type = n_pairs // 2
    n_samples = X_means.shape[0]
    unique_labels = np.unique(y_true[y_true >= 0])
    cluster_indices = {label: np.where(y_true == label)[0] for label in unique_labels}

    same_pairs = set()
    while len(same_pairs) < target_per_type:
        cluster_id = np.random.choice(unique_labels)
        indices = cluster_indices[cluster_id]
        if len(indices) >= 2:
            a, b = np.random.choice(indices, 2, replace=False)
            pair = (min(a, b), max(a, b))
            same_pairs.add(pair)

    diff_pairs = set()
    while len(diff_pairs) < target_per_type:
        idx_a, idx_b = np.random.choice(n_samples, 2, replace=False)
        if y_true[idx_a] != y_true[idx_b]:
            pair = (min(idx_a, idx_b), max(idx_a, idx_b))
            diff_pairs.add(pair)

    return list(same_pairs), list(diff_pairs)


def _analyze_chunk_of_pairs(pair_chunk, X_sampled, results):
    """
    Process a chunk of pairs.
    Defined at module level for proper pickling with joblib.
    """
    chunk_data = []
    for pA, pB in pair_chunk:
        mean_val, median_val, mode_val, min_val = analyze_pair_connectivity(
            pA, pB, X_sampled, results
        )
        chunk_data.append((pA, pB, mean_val, median_val, mode_val, min_val))
    return chunk_data


def validate(
    X_means,
    y_true,
    true_distances,
    X_sampled,
    results,
    n_pairs=500,
    same_pairs=None,
    diff_pairs=None,
):
    """
    Validate the PMST algorithm by computing errors between estimated and true distances.

    Optimized version that avoids allocating large (n_points x n_points) matrices
    and computes errors directly from pair results.
    """
    if same_pairs is None or diff_pairs is None:
        same_pairs, diff_pairs = get_pairs(X_means, y_true, n_pairs=n_pairs)

    all_pairs = same_pairs + diff_pairs

    n_jobs = cpu_count() - 1
    n_chunks = n_jobs * 4
    pair_chunks = np.array_split(all_pairs, n_chunks)

    print(f"Splitting {len(all_pairs)} pairs into {n_chunks} chunks...")

    chunk_results = Parallel(n_jobs=n_jobs)(
        delayed(_analyze_chunk_of_pairs)(chunk, X_sampled, results)
        for chunk in tqdm(pair_chunks, desc="Processing Chunks")
    )

    flat_results = [item for sublist in chunk_results for item in sublist]

    errors = {"mean": [], "median": [], "mode": [], "min": []}

    for pA, pB, mean_val, median_val, mode_val, min_val in flat_results:
        true_dist = true_distances[pA, pB]
        errors["mean"].append(abs(mean_val - true_dist))
        errors["median"].append(abs(median_val - true_dist))
        errors["mode"].append(abs(mode_val - true_dist))
        errors["min"].append(abs(min_val - true_dist))

    mean_error = np.mean(errors["mean"])
    median_error = np.mean(errors["median"])
    mode_error = np.mean(errors["mode"])
    min_error = np.mean(errors["min"])

    print(f"Mean error: {mean_error:.4f}")
    print(f"Median error: {median_error:.4f}")
    print(f"Mode error: {mode_error:.4f}")
    print(f"Min error: {min_error:.4f}")

    return {
        "mean": mean_error,
        "median": median_error,
        "mode": mode_error,
        "min": min_error,
    }


def analyze_pair_connectivity(idx_a, idx_b, X_all_samples, results):
    """
    Iterates over all 'm' samples to analyze the relationship between point A and point B.

    Returns:
        tuple: (mean_threshold, median_threshold, mode_threshold, min_threshold)
    """
    m_samples = len(results)
    bottleneck_thresholds = np.empty(m_samples)

    for k, res in enumerate(results):
        X_curr = X_all_samples[:, k, :]

        pA = X_curr[idx_a].reshape(1, -1)
        pB = X_curr[idx_b].reshape(1, -1)

        # Map original points to their nearest proxy in the subset
        a_idx_repr = res["knn_model"].kneighbors(pA, return_distance=False)[0, 0]
        b_idx_repr = res["knn_model"].kneighbors(pB, return_distance=False)[0, 0]

        # Compute distances using direct computation (avoids np.linalg.norm overhead)
        dist_a = np.sqrt(np.sum((res["X_subset"][a_idx_repr] - X_curr[idx_a]) ** 2))
        dist_b = np.sqrt(np.sum((res["X_subset"][b_idx_repr] - X_curr[idx_b]) ** 2))

        bottleneck_thresholds[k] = max(
            res["dc_dist_matrix"][a_idx_repr, b_idx_repr], dist_a, dist_b
        )

    mean_bottleneck = np.mean(bottleneck_thresholds)
    median_bottleneck = np.median(bottleneck_thresholds)
    mode_bottleneck = stats.mode(bottleneck_thresholds, keepdims=True)[0][0]
    min_bottleneck = np.min(bottleneck_thresholds)

    return (
        mean_bottleneck,
        median_bottleneck,
        mode_bottleneck,
        min_bottleneck,
    )
