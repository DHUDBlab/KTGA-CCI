import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer


def convert_adjacencylist2edgelist(adj_list):
    edge_list = []
    for node, neighbors in enumerate(adj_list):
        for neighbor in neighbors:
            edge_list.append([node, neighbor])
    return np.array(edge_list).T


def convert_adjacencylist2adjacencymatrix(adj_list):
    num_vertices = len(adj_list)
    adj_matrix = np.zeros(shape=(num_vertices, num_vertices))
    for i in range(num_vertices):
        for j in adj_list[i]:
            adj_matrix[i, j] = 1
            adj_matrix[j, i] = 1
    return adj_matrix


def select_all_genes_pca(data_df, n_components, random_state=42):
    """Apply log1p and PCA to all original gene-expression columns."""
    metadata_columns = ["Cell_ID", "X", "Y", "Cell_Type"]
    gene_expr = data_df.drop(metadata_columns, axis=1).to_numpy(dtype=float)
    if np.nanmin(gene_expr) >= 0:
        gene_expr = np.log1p(gene_expr)

    valid_columns = ~np.isnan(gene_expr).all(axis=0)
    gene_expr = gene_expr[:, valid_columns]
    if gene_expr.shape[1] == 0:
        raise ValueError("No valid gene columns are available for PCA")

    if np.isnan(gene_expr).any():
        gene_expr = SimpleImputer(strategy="mean").fit_transform(gene_expr)

    max_components = min(gene_expr.shape[0], gene_expr.shape[1])
    if not 1 <= n_components <= max_components:
        raise ValueError(
            f"PCA components must be in [1, {max_components}], got {n_components}"
        )

    pca = PCA(n_components=n_components, random_state=random_state)
    components = pca.fit_transform(gene_expr)
    pca_columns = [f"PC{i}" for i in range(n_components)]

    selected_df = data_df[metadata_columns].copy()
    selected_df = pd.concat(
        [
            selected_df.reset_index(drop=True),
            pd.DataFrame(components, columns=pca_columns),
        ],
        axis=1,
    )
    return selected_df, pca.explained_variance_ratio_.sum()


def construct_celllevel_graph(data_df, k, get_edges=False):
    adjacency = np.zeros(shape=(len(data_df), k), dtype=int)
    coords = np.vstack([data_df["X"].values, data_df["Y"].values]).T

    edges = None
    edge_x = []
    edge_y = []

    for i in range(len(data_df)):
        x0, y0 = data_df["X"].values[i], data_df["Y"].values[i]
        candidate_cell = coords[i]
        candidate_neighbors = coords
        euclidean_distances = np.linalg.norm(candidate_neighbors - candidate_cell, axis=1)
        neighbors = np.argsort(euclidean_distances)[1:k + 1]
        adjacency[i] = neighbors
        assert i not in adjacency[i]

        if get_edges:
            for ncell in adjacency[i]:
                x1, y1 = data_df["X"].values[ncell], data_df["Y"].values[ncell]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

    if get_edges:
        edges = [edge_x, edge_y]

    return adjacency, edges
