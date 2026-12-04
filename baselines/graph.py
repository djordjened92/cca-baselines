import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist


def build_radius_graph(points, cam_ids, radius=0.7, cross_camera_only=False):
    """Undirected graph with an edge between every two nodes closer than radius (meters).

    If cross_camera_only, nodes from the same camera are never connected
    (a person appears at most once per camera view).
    """
    dists = cdist(points, points)
    adj = dists < radius
    np.fill_diagonal(adj, False)
    if cross_camera_only:
        adj &= cam_ids[:, None] != cam_ids[None, :]

    g = nx.Graph()
    g.add_nodes_from(range(len(points)))
    g.add_edges_from(zip(*np.nonzero(np.triu(adj))))
    return g


def connected_components(g):
    """Each connected component of the graph is one cluster."""
    pred = np.zeros(g.number_of_nodes(), dtype=np.int64)
    for label, comp in enumerate(nx.connected_components(g)):
        pred[list(comp)] = label
    return pred


def clique_cover(g, strategy='smallest_last', interchange=True):
    """Clique cover via greedy coloring of the complement graph (Lima et al., 2021).

    Nodes with the same color in the complement graph are pairwise
    non-adjacent there, hence pairwise adjacent in g, so every color
    class is a clique of g and becomes one cluster.
    """
    coloring = nx.coloring.greedy_color(nx.complement(g),
                                        strategy=strategy,
                                        interchange=interchange)
    return np.array([coloring[n] for n in range(g.number_of_nodes())])
