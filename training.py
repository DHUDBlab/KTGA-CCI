import os
import hashlib
import warnings
os.environ['CUDA_VISIBLE_DEVICES'] = "0"

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn import metrics
from sklearn.metrics import roc_auc_score, auc
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import normalize

import numpy as np
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_neg_from_nodes(num_neg, num_vertices, allowed_nodes, exclude_sets, rng):
    """Sample negative undirected edges only among allowed nodes."""
    excluded = set()
    for s in exclude_sets:
        excluded.update(s)

    if allowed_nodes is None:
        nodes = np.arange(num_vertices)
    else:
        nodes = np.asarray(allowed_nodes, dtype=int)

    candidates = []
    for idx_i in range(len(nodes)):
        i = int(nodes[idx_i])
        for idx_j in range(idx_i + 1, len(nodes)):
            j = int(nodes[idx_j])
            edge = (i, j) if i < j else (j, i)
            if edge not in excluded:
                candidates.append(edge)

    if len(candidates) < num_neg:
        num_neg = len(candidates)
    sampled = rng.choice(len(candidates), size=num_neg, replace=False)
    return np.asarray([candidates[s] for s in sampled], dtype=int).reshape(-1, 2)


def create_pyg_data(preprocessing_output_folderpath, split=0.3, false_edges=None,
                    disjoint_train_ratio=0.2, seed=42):
    if not os.path.exists(preprocessing_output_folderpath) or not {
        "celllevel_adjacencylist.npy", "celllevel_adjacencymatrix.npy",
        "celllevel_edgelist.npy", "celllevel_features.npy"
    }.issubset(set(os.listdir(preprocessing_output_folderpath))):
        raise Exception("Proper preprocessing files not found. Please run the 'preprocessing' step.")

    celllevel_adjacencymatrix = np.load(
        os.path.join(preprocessing_output_folderpath, "celllevel_adjacencymatrix.npy")
    )
    celllevel_features = torch.from_numpy(
        normalize(np.load(os.path.join(preprocessing_output_folderpath, "celllevel_features.npy")))
    ).type(torch.float32)
    celllevel_edgelist = torch.from_numpy(
        np.load(os.path.join(preprocessing_output_folderpath, "celllevel_edgelist.npy"))
    ).type(torch.LongTensor)

    coords_path = os.path.join(preprocessing_output_folderpath, "celllevel_coords.npy")
    coords = None
    if os.path.exists(coords_path):
        coords = torch.from_numpy(np.load(coords_path)).type(torch.float32)

    num_vertices = celllevel_features.shape[0]
    rng = np.random.default_rng(seed)

    core_mask_path = os.path.join(preprocessing_output_folderpath, "celllevel_core_mask.npy")
    core_mask = None
    core_nodes = None
    if os.path.exists(core_mask_path):
        core_mask = np.load(core_mask_path).astype(bool)
        if core_mask.shape[0] != num_vertices:
            raise ValueError(
                f"celllevel_core_mask length {core_mask.shape[0]} does not match "
                f"number of cells {num_vertices}"
            )
        core_nodes = np.flatnonzero(core_mask)
        if len(core_nodes) < 2:
            raise ValueError("Strict core-buffer mode requires at least two core cells")
        print(
            f"Core-buffer strict mode | core_cells={len(core_nodes)} | "
            f"buffer_cells={num_vertices - len(core_nodes)}"
        )

    def edge_array_to_undirected_index(edge_array):
        if len(edge_array) == 0:
            return torch.empty((2, 0), dtype=torch.long)
        edge_index = torch.from_numpy(edge_array).T.long()
        return torch.cat([edge_index, edge_index[[1, 0]]], dim=1)

    if split is not None:
        if not 0 <= disjoint_train_ratio <= 1:
            raise ValueError("disjoint_train_ratio must be in the interval [0, 1]")

        adj = celllevel_adjacencymatrix
        upper_idx = np.triu_indices(num_vertices, k=1)
        upper_edges = np.stack(upper_idx, axis=0).T
        graph_edges = upper_edges[adj[upper_idx] == 1]

        if core_mask is not None:
            core_edge_mask = core_mask[graph_edges[:, 0]] & core_mask[graph_edges[:, 1]]
            all_edges = graph_edges[core_edge_mask]
            context_edges = graph_edges[~core_edge_mask]
        else:
            all_edges = graph_edges
            context_edges = np.empty((0, 2), dtype=int)

        if len(all_edges) == 0:
            raise ValueError("No supervised positive edges available after applying core mask")

        rng.shuffle(all_edges)

        n_test = int(len(all_edges) * split)
        n_val = int(len(all_edges) * 0.05)

        test_edges = all_edges[:n_test]
        val_edges = all_edges[n_test:n_test + n_val]
        train_edges_all = all_edges[n_test + n_val:]
        all_positive_set = set(map(tuple, all_edges))

        num_disjoint = int(len(train_edges_all) * disjoint_train_ratio)
        train_label_edges = train_edges_all[:num_disjoint]
        train_message_edges = train_edges_all[num_disjoint:]

        train_graph_edges = (
            np.concatenate([train_message_edges, context_edges], axis=0)
            if len(context_edges) > 0 else train_message_edges
        )
        train_msg_idx = edge_array_to_undirected_index(train_graph_edges)

        train_pos_label = torch.from_numpy(train_edges_all).T.long()
        train_neg_edges = sample_neg_from_nodes(
            len(train_edges_all), num_vertices, core_nodes, [all_positive_set], rng
        )
        train_neg_set = set(map(tuple, train_neg_edges))
        train_neg_label = torch.from_numpy(train_neg_edges).T.long()
        train_label_idx = torch.cat([train_pos_label, train_neg_label], dim=1)
        train_label = torch.cat([torch.ones(train_pos_label.size(1)), torch.zeros(train_neg_label.size(1))])

        train_data = Data(x=celllevel_features, coords=coords)
        train_data.edge_index = train_msg_idx
        train_data.edge_label_index = train_label_idx
        train_data.edge_label = train_label
        train_data.adj_train = torch.from_numpy(adj)

        full_train_idx = torch.from_numpy(train_edges_all).T.long()
        full_train_edges = (
            np.concatenate([train_edges_all, context_edges], axis=0)
            if len(context_edges) > 0 else train_edges_all
        )
        full_train_idx = edge_array_to_undirected_index(full_train_edges)

        val_neg = sample_neg_from_nodes(
            len(val_edges), num_vertices, core_nodes, [all_positive_set, train_neg_set], rng
        )
        val_neg_set = set(map(tuple, val_neg))
        val_neg = torch.from_numpy(val_neg).T.long()
        val_pos = torch.from_numpy(val_edges).T.long()
        val_label_idx = torch.cat([val_pos, val_neg], dim=1)
        val_label = torch.cat([torch.ones(val_pos.size(1)), torch.zeros(val_neg.size(1))])

        val_data = Data(x=celllevel_features, coords=coords)
        val_data.edge_index = full_train_idx
        val_data.edge_label_index = val_label_idx
        val_data.edge_label = val_label

        test_neg = sample_neg_from_nodes(
            len(test_edges), num_vertices, core_nodes,
            [all_positive_set, train_neg_set, val_neg_set], rng
        )
        test_neg_set = set(map(tuple, test_neg))
        assert all_positive_set.isdisjoint(train_neg_set)
        assert all_positive_set.isdisjoint(val_neg_set)
        assert all_positive_set.isdisjoint(test_neg_set)
        assert train_neg_set.isdisjoint(val_neg_set)
        assert train_neg_set.isdisjoint(test_neg_set)
        assert val_neg_set.isdisjoint(test_neg_set)

        test_neg = torch.from_numpy(test_neg).T.long()
        test_pos = torch.from_numpy(test_edges).T.long()
        test_label_idx = torch.cat([test_pos, test_neg], dim=1)
        test_label = torch.cat([torch.ones(test_pos.size(1)), torch.zeros(test_neg.size(1))])

        test_data = Data(x=celllevel_features, coords=coords)
        test_data.edge_index = full_train_idx
        test_data.edge_label_index = test_label_idx
        test_data.edge_label = test_label

        cell_level_data = (train_data, val_data, test_data)

        print(
            f"Data split | train={len(train_edges_all)} | val={len(val_edges)} | "
            f"test={len(test_edges)} | supervised_edges={len(train_edges_all)} | "
            f"message_edges={len(train_graph_edges)} | hidden_from_message={num_disjoint}"
        )

        if false_edges is not None:
            fp = false_edges["fp"]
            fn = false_edges["fn"]

            if fn != 0:
                label_pos_mask = train_data.edge_label == 1
                num_remove = int(label_pos_mask.sum().item() * fn)
                remove_idx = rng.choice(
                    label_pos_mask.nonzero().squeeze().cpu().numpy(),
                    size=num_remove, replace=False
                )
                new_label = train_data.edge_label.clone()
                new_label[remove_idx] = 0
                train_data.edge_label = new_label

            if fp != 0:
                all_neg_edges = np.asarray(
                    list({tuple(sorted(e)) for e in train_neg_edges}
                         | {tuple(sorted(e)) for e in val_neg}
                         | {tuple(sorted(e)) for e in test_neg}),
                    dtype=int
                )
                num_fake = int(train_pos_label.size(1) * fp)
                num_fake = min(num_fake, len(all_neg_edges))
                fake_idx = rng.choice(len(all_neg_edges), size=num_fake, replace=False)
                fake_edges = torch.from_numpy(all_neg_edges[fake_idx]).T.long()
                train_data.edge_label = torch.cat([train_data.edge_label, torch.ones(num_fake)])
                train_data.edge_label_index = torch.cat([train_data.edge_label_index, fake_edges], dim=1)

        return cell_level_data


def create_nonzero_feature_mask(x, mask_rate):
    """Randomly mask non-zero input features for denoising reconstruction."""
    if not 0 < mask_rate <= 1:
        raise ValueError("feature_mask_rate must be in the interval (0, 1]")

    nonzero = x != 0
    mask = nonzero & (torch.rand_like(x) < mask_rate)

    if not mask.any() and nonzero.any():
        candidates = nonzero.nonzero(as_tuple=False)
        selected = candidates[torch.randint(candidates.size(0), (1,), device=x.device)]
        mask[selected[0, 0], selected[0, 1]] = True
    return mask


def train_gae(data, model, hyperparameters):
    num_epochs = hyperparameters["num_epochs"]
    optimizer = hyperparameters["optimizer"]
    criterion = hyperparameters["criterion"]
    split = hyperparameters["split"]
    use_denoise_recon = hyperparameters.get("use_denoise_recon", False)
    feature_mask_rate = hyperparameters.get("feature_mask_rate", 0.1)
    expression_loss_weight = hyperparameters.get("expression_loss_weight", 0.1)

    cell_train_data = data[0]
    cell_val_data = data[1]
    cell_test_data = data[2]

    test_roc_scores = []
    test_ap_scores = []
    test_auprc_scores = []
    train_auroc_scores = []
    train_ap_scores = []
    val_roc_scores = []
    val_ap_scores = []
    test_f1_scores = []
    test_ACC_scores = []
    test_precision_scores = []
    test_recall_scores = []
    edge_loss_scores = []
    expression_loss_scores = []
    total_loss_scores = []

    patience = hyperparameters.get("patience", 50)
    best_val_auc = 0
    best_model_state = None
    best_epoch = 0
    best_test_metrics = {}
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.train()
            optimizer.zero_grad()

            x_original = cell_train_data.x.to(device)
            if use_denoise_recon:
                feature_mask = create_nonzero_feature_mask(x_original, feature_mask_rate)
                x_model_input = x_original.masked_fill(feature_mask, 0)
            else:
                feature_mask = None
                x_model_input = x_original

            z = model.encode(x_model_input, cell_train_data.edge_index.to(device))

            pos_idx = cell_train_data.edge_label_index[:, cell_train_data.edge_label == 1]
            neg_idx = cell_train_data.edge_label_index[:, cell_train_data.edge_label == 0]
            recon_loss = model.recon_loss(z, pos_idx.to(device), neg_idx.to(device))

            if use_denoise_recon:
                x_reconstructed = model.get_expression_reconstruction()
                if feature_mask.any():
                    expression_loss = F.mse_loss(
                        x_reconstructed[feature_mask],
                        x_original[feature_mask]
                    )
                else:
                    expression_loss = recon_loss.new_zeros(())
            else:
                expression_loss = recon_loss.new_zeros(())

            total_loss = recon_loss + expression_loss_weight * expression_loss
            total_loss.backward()
            optimizer.step()

            edge_loss_scores.append(recon_loss.item())
            expression_loss_scores.append(expression_loss.item())
            total_loss_scores.append(total_loss.item())

            train_pos_label = cell_train_data.edge_label_index[:, cell_train_data.edge_label == 1]
            train_neg_label = cell_train_data.edge_label_index[:, cell_train_data.edge_label == 0]
            auroc, ap, best_threshold = traintrain(
                model, z, train_pos_label.to(device), train_neg_label.to(device)
            )

            model.eval()
            with torch.no_grad():
                if cell_val_data is not None:
                    z_val = model.encode(
                        cell_val_data.x.to(device), cell_val_data.edge_index.to(device)
                    )
                    val_pos = cell_val_data.edge_label_index[:, cell_val_data.edge_label == 1]
                    val_neg = cell_val_data.edge_label_index[:, cell_val_data.edge_label == 0]
                    val_rocauc, val_ap = model.test(z_val, val_pos.to(device), val_neg.to(device))
                    val_roc_scores.append(val_rocauc)
                    val_ap_scores.append(val_ap)

                if cell_test_data is not None:
                    z_test = model.encode(
                        cell_test_data.x.to(device), cell_test_data.edge_index.to(device)
                    )
                    test_pos = cell_test_data.edge_label_index[:, cell_test_data.edge_label == 1]
                    test_neg = cell_test_data.edge_label_index[:, cell_test_data.edge_label == 0]
                    test_rocauc, test_ap = model.test(z_test, test_pos.to(device), test_neg.to(device))
                    test_precision, test_recall, _ = precision_recall(
                        model, z_test, test_pos.to(device), test_neg.to(device)
                    )
                    test_auprc = auc(test_recall, test_precision)
                    test_acc, test_precision, test_recall, test_f1_score = class_report(
                        model, z_test, test_pos.to(device), test_neg.to(device), best_threshold
                    )

                    test_roc_scores.append(test_rocauc)
                    test_ap_scores.append(test_ap)
                    test_auprc_scores.append(test_auprc)
                    test_f1_scores.append(test_f1_score)
                    test_ACC_scores.append(test_acc)
                    test_recall_scores.append(test_recall)
                    test_precision_scores.append(test_precision)

            train_auroc_scores.append(auroc)
            train_ap_scores.append(ap)

            if cell_val_data is not None:
                if val_rocauc > best_val_auc:
                    best_val_auc = val_rocauc
                    best_epoch = epoch
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    if cell_test_data is not None:
                        best_test_metrics = {
                            "Test ROC": test_rocauc,
                            "Test AP": test_ap,
                            "Test AUPRC": test_auprc,
                            "Test ACC": test_acc,
                            "Test Recall": test_recall,
                            "Test F1": test_f1_score,
                            "Test Precision": test_precision
                        }
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

            if epoch == 0 or (epoch + 1) % 50 == 0:
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | "
                    f"loss={total_loss.item():.4f} | "
                    f"edge={recon_loss.item():.4f} | "
                    f"expr={expression_loss.item():.4f} | "
                    f"val_auc={best_val_auc:.4f} | "
                    f"patience={epochs_no_improve}/{patience}"
                )

            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}. Best val AUC: {best_val_auc:.4f}")
                if best_test_metrics:
                    print(f"Best epoch: {best_epoch + 1}")
                    for k, v in best_test_metrics.items():
                        print(f"  {k}: {v:.4f}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.to(device)

    num_recorded_epochs = len(train_auroc_scores)
    cols = {
        "Epoch": range(num_recorded_epochs),
        "Seed": [hyperparameters.get("seed", 42)] * num_recorded_epochs,
        "Split Seed": [hyperparameters.get("split_seed", 42)] * num_recorded_epochs,
        "Train AUROC": train_auroc_scores,
        "Train AP": train_ap_scores,
        "Edge Loss": edge_loss_scores,
        "Expression Reconstruction Loss": expression_loss_scores,
        "Total Loss": total_loss_scores
    }
    if cell_val_data is not None:
        cols.update({"Val ROC": val_roc_scores, "Val AP": val_ap_scores})
    if cell_test_data is not None:
        cols.update({
            "Test AP": test_ap_scores, "Test ROC": test_roc_scores,
            "Test AUPRC": test_auprc_scores, "Test ACC": test_ACC_scores,
            "Test Recall": test_recall_scores, "Test f1-score": test_f1_scores,
            "Test Precision": test_precision_scores
        })
    metrics_df = pd.DataFrame(cols)

    return model, metrics_df


def evaluate_restored_gae(data, model):
    """Evaluate a restored checkpoint with one deterministic inference embedding.

    The training labels select the F1 cutoff. Validation and test labels only
    provide metrics after that cutoff has been fixed. The returned embedding
    can also be used to score all cell pairs with the original decoder.
    """
    if data[0] is None:
        raise ValueError("Final threshold selection requires the original training split")
    split_names = ("training", "validation", "test")
    inference_index = next(index for index in (2, 1, 0) if data[index] is not None)
    inference_data = data[inference_index]
    parameter = next(model.parameters(), None)
    evaluation_device = parameter.device if parameter is not None else inference_data.x.device
    previous_mode = model.training
    model.eval()
    try:
        with torch.no_grad():
            embedding = model.encode(
                inference_data.x.to(evaluation_device),
                inference_data.edge_index.to(evaluation_device),
            )
            labels_by_split, scores_by_split = {}, {}
            # Score the training labels first, before consulting held-out labels.
            for name, split_data in zip(split_names, data):
                if split_data is None:
                    continue
                labels = split_data.edge_label.detach().cpu().numpy()
                if not np.isin(labels, [0, 1]).all():
                    raise ValueError("Final evaluation requires binary edge labels")
                labels = labels.astype(np.int8)
                scores = model.decoder(
                    embedding, split_data.edge_label_index.to(evaluation_device), sigmoid=True
                ).detach().cpu().numpy()
                if labels.shape != scores.shape or not np.isfinite(scores).all():
                    raise ValueError("Final evaluation produced invalid edge scores")
                labels_by_split[name], scores_by_split[name] = labels, scores
                if name == "training":
                    if not len(labels):
                        raise ValueError("The training split has no labels for threshold selection")
                    precision, recall, thresholds = precision_recall_curve(labels, scores)
                    precision, recall = precision[:-1], recall[:-1]
                    f1 = np.divide(
                        2 * precision * recall, precision + recall,
                        out=np.zeros_like(precision), where=(precision + recall) > 0,
                    )
                    threshold = float(thresholds[int(np.argmax(f1))])

            results = {}
            for name, labels in labels_by_split.items():
                if not len(labels):
                    continue
                scores = scores_by_split[name]
                predicted = scores >= np.asarray(threshold, dtype=scores.dtype)
                positive_count = int(np.count_nonzero(labels))
                negative_count = int(len(labels) - positive_count)
                precision, recall, _ = precision_recall_curve(labels, scores)
                results[name] = {
                    "n_pairs": int(len(labels)),
                    "n_positive": positive_count,
                    "n_negative": negative_count,
                    "auroc": float(roc_auc_score(labels, scores))
                    if positive_count and negative_count else None,
                    "average_precision": float(average_precision_score(labels, scores))
                    if positive_count else None,
                    "auprc": float(auc(recall, precision)),
                    "accuracy": float(metrics.accuracy_score(labels, predicted)),
                    "precision": float(metrics.precision_score(labels, predicted, zero_division=0)),
                    "recall": float(metrics.recall_score(labels, predicted, zero_division=0)),
                    "f1": float(metrics.f1_score(labels, predicted, zero_division=0)),
                    "tp": int(np.count_nonzero(predicted & (labels == 1))),
                    "fp": int(np.count_nonzero(predicted & (labels == 0))),
                    "tn": int(np.count_nonzero(~predicted & (labels == 0))),
                    "fn": int(np.count_nonzero(~predicted & (labels == 1))),
                }

            graph = inference_data.edge_index.detach().cpu().numpy().astype(np.int64)
            features = inference_data.x.detach().cpu().numpy()
            report = {
                "threshold": threshold,
                "threshold_source": "training_f1_after_checkpoint_restore_eval",
                "threshold_criterion": "maximum training F1; first maximum in ascending score order",
                "comparison": "score >= threshold, compared in the score dtype",
                "scoring": "original decoder sigmoid with supplied edge order, model.eval(), no_grad()",
                "historical_training_threshold_reproduced": False,
                "heldout_labels_used_for_threshold_selection": False,
                "inference_graph": {
                    "source": f"data[{inference_index}].edge_index ({split_names[inference_index]} inference graph)",
                    "shared_by_all_evaluated_splits": True,
                    "n_cells": int(inference_data.x.shape[0]),
                    "directed_message_entries": int(graph.shape[1]),
                    "sha256": hashlib.sha256(graph.tobytes()).hexdigest(),
                    "normalized_features_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
                },
                "metrics": results,
            }
    finally:
        model.train(previous_mode)
    return report, embedding.detach()


def evaluate_gae_transfer(data, model, hyperparameters=None):
    if hyperparameters is None:
        hyperparameters = {}

    cell_val_data = data[1]
    cell_test_data = data[2]

    model.eval()
    with torch.no_grad():
        z_val = model.encode(
            cell_val_data.x.to(device), cell_val_data.edge_index.to(device)
        )
        val_pos = cell_val_data.edge_label_index[:, cell_val_data.edge_label == 1]
        val_neg = cell_val_data.edge_label_index[:, cell_val_data.edge_label == 0]
        val_rocauc, val_ap, best_threshold = traintrain(
            model, z_val, val_pos.to(device), val_neg.to(device)
        )

        z_test = model.encode(
            cell_test_data.x.to(device), cell_test_data.edge_index.to(device)
        )
        test_pos = cell_test_data.edge_label_index[:, cell_test_data.edge_label == 1]
        test_neg = cell_test_data.edge_label_index[:, cell_test_data.edge_label == 0]
        test_rocauc, test_ap = model.test(z_test, test_pos.to(device), test_neg.to(device))
        test_precision_curve, test_recall_curve, _ = precision_recall(
            model, z_test, test_pos.to(device), test_neg.to(device)
        )
        test_auprc = auc(test_recall_curve, test_precision_curve)
        test_acc, test_precision, test_recall, test_f1_score = class_report(
            model, z_test, test_pos.to(device), test_neg.to(device), best_threshold
        )

    metrics_df = pd.DataFrame({
        "Epoch": [0],
        "Seed": [hyperparameters.get("seed", 42)],
        "Split Seed": [hyperparameters.get("split_seed", 42)],
        "Val ROC": [val_rocauc],
        "Val AP": [val_ap],
        "Test ROC": [test_rocauc],
        "Test AP": [test_ap],
        "Test AUPRC": [test_auprc],
        "Test ACC": [test_acc],
        "Test Recall": [test_recall],
        "Test f1-score": [test_f1_score],
        "Test Precision": [test_precision],
        "Threshold From Val": [best_threshold],
    })

    print("Transfer test results")
    for key in ["Val ROC", "Test ROC", "Test AP", "Test AUPRC", "Test ACC",
                "Test Recall", "Test f1-score", "Test Precision"]:
        print(f"  {key}: {metrics_df.loc[0, key]:.4f}")

    return metrics_df


def traintrain(model, z, pos_edge_index, neg_edge_index):
    pos_y = z.new_ones(pos_edge_index.size(1))
    neg_y = z.new_zeros(neg_edge_index.size(1))
    y = torch.cat([pos_y, neg_y], dim=0)

    pos_pred = model.decoder(z, pos_edge_index, sigmoid=True)
    neg_pred = model.decoder(z, neg_edge_index, sigmoid=True)
    pred = torch.cat([pos_pred, neg_pred], dim=0)

    y, pred = y.detach().cpu().numpy(), pred.detach().cpu().numpy()
    precision, recall, thresholds = precision_recall_curve(y, pred)
    denominator = precision + recall
    f1_scores = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )
    best_threshold_index = np.argmax(f1_scores)
    best_threshold = thresholds[min(best_threshold_index, len(thresholds) - 1)] if len(thresholds) else 0.5

    try:
        auroc = roc_auc_score(y, pred)
        ap = average_precision_score(y, pred)
    except ValueError:
        auroc, ap = np.nan, np.nan
    return auroc, ap, best_threshold


def precision_recall(model, z, pos_edge_index, neg_edge_index):
    pos_y = z.new_ones(pos_edge_index.size(1))
    neg_y = z.new_zeros(neg_edge_index.size(1))
    y = torch.cat([pos_y, neg_y], dim=0)

    pos_pred = model.decoder(z, pos_edge_index, sigmoid=True)
    neg_pred = model.decoder(z, neg_edge_index, sigmoid=True)
    pred = torch.cat([pos_pred, neg_pred], dim=0)

    y, pred = y.detach().cpu().numpy(), pred.detach().cpu().numpy()
    return precision_recall_curve(y, pred)


def class_report(model, z, pos_edge_index, neg_edge_index, best_threshold):
    pos_y = z.new_ones(pos_edge_index.size(1))
    neg_y = z.new_zeros(neg_edge_index.size(1))
    y = torch.cat([pos_y, neg_y], dim=0)

    pos_pred = model.decoder(z, pos_edge_index, sigmoid=True)
    neg_pred = model.decoder(z, neg_edge_index, sigmoid=True)
    pred = torch.cat([pos_pred, neg_pred], dim=0)

    y, pred = y.detach().cpu().numpy(), pred.detach().cpu().numpy()
    pred_labels = (pred >= best_threshold).astype(int)
    Acc = metrics.accuracy_score(y, pred_labels)
    precision = metrics.precision_score(y, pred_labels, zero_division=0)
    recall = metrics.recall_score(y, pred_labels, zero_division=0)
    f1_score = metrics.f1_score(y, pred_labels, zero_division=0)

    return Acc, precision, recall, f1_score
