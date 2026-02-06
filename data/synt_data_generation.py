import numpy as np
from sklearn.datasets import make_blobs


def generate_ground_truth(
    n_samples,
    n_features,
    n_clusters,
    cluster_std,
    n_noise=0,
    relabel_threshold_std=3.0,
    random_state=None,
):
    rng = np.random.default_rng(random_state)
    X_blobs, y_blobs, centers = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state,
        return_centers=True,
    )
    if n_noise == 0:
        return X_blobs, y_blobs
    min_val = X_blobs.min(axis=0)
    max_val = X_blobs.max(axis=0)

    noise_points_generated = 0
    X_noise_list = []

    while noise_points_generated < n_noise:
        remaining_needed = n_noise - noise_points_generated
        X_candidates = rng.uniform(
            low=min_val, high=max_val, size=(remaining_needed * 2, n_features)
        )

        dists = np.linalg.norm(X_candidates[:, np.newaxis] - centers, axis=2)
        min_dists = np.min(dists, axis=1)

        if np.isscalar(cluster_std):
            thresholds = np.full(n_clusters, cluster_std * relabel_threshold_std)
        else:
            thresholds = np.array(cluster_std) * relabel_threshold_std

        nearest_center_idx = np.argmin(dists, axis=1)
        specific_thresholds = thresholds[nearest_center_idx]

        outside_mask = min_dists >= specific_thresholds
        X_valid_noise = X_candidates[outside_mask]

        X_noise_list.append(X_valid_noise)
        noise_points_generated += len(X_valid_noise)

    X_noise = np.vstack(X_noise_list)[:n_noise]
    y_noise = -np.arange(1, len(X_noise) + 1)

    X_combined = np.vstack((X_blobs, X_noise))
    y_combined = np.hstack((y_blobs, y_noise))
    return X_combined, y_combined


def generate_m_samples(
    X_means, y, m, cluster_std_dev, noise_std_dev, random_state=None
):
    """
    Generates m samples for each point based on uncertainty.
    """
    n_samples, n_features = X_means.shape
    rng = np.random.default_rng(random_state)

    scales = np.full(n_samples, cluster_std_dev)

    scales[y < 0] = noise_std_dev

    scales = scales[:, np.newaxis, np.newaxis]

    base_noise = rng.normal(loc=0.0, scale=1.0, size=(n_samples, m, n_features))
    weighted_noise = base_noise * scales

    X_samples = X_means[:, np.newaxis, :] + weighted_noise

    return X_samples
