import numpy as np
from sklearn.cluster import KMeans, DBSCAN


def ground_points(xws, yws, coo2meter):
    """Ground plane positions (in meters) of the bottom-middle bbox points.

    xws, yws are bottom-middle points of bounding boxes already projected to
    the ground plane with per-camera homographies.
    Dividing by coo2meter (MAX_DIST in config) converts them to meters.
    """
    return np.stack([xws, yws], axis=1).astype(np.float64) / coo2meter


def num_clusters(cam_ids, labels=None, mode='max_per_camera'):
    """Number of clusters for methods which require it (KMeans).

    'max_per_camera': maximum number of detections in any single camera
    'gt': oracle number of identities in the scene
    """
    if mode == 'gt':
        return len(np.unique(labels))
    _, cam_counts = np.unique(cam_ids, return_counts=True)
    return int(np.max(cam_counts))


def kmeans(points, n_clusters, init='k-means++', n_init=10, seed=0):
    """init='random' for plain KMeans, init='k-means++' for KMeans++."""
    n_clusters = min(n_clusters, len(points))
    model = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, random_state=seed)
    return model.fit_predict(points)


def dbscan(points, eps=0.7, min_samples=2):
    pred = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points)
    # Noise points (-1) become singleton clusters
    noise = pred == -1
    pred[noise] = pred.max() + 1 + np.arange(noise.sum())
    return pred
