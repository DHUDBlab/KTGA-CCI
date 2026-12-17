import os
import random
import hashlib
import json
import numpy as np
import pandas as pd
import argparse
import tempfile
from rich.console import Console

import torch
import time

import preprocessing as preprocessing
import training as training
import models as models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("using {} device.".format(device))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_model_checkpoint(state_dict, model_path):
    """Use a Python file handle for Windows Unicode paths and replace atomically."""
    parent = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(parent, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=parent,
                                         prefix=".checkpoint-", suffix=".tmp",
                                         delete=False) as handle:
            temporary_path = handle.name
            torch.save(state_dict, handle)
        os.replace(temporary_path, model_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.remove(temporary_path)


def save_region_core_mask_if_available(st_data, input_dir_path, preprocess_output_path):
    core_mask_path = os.path.join(preprocess_output_path, "celllevel_core_mask.npy")
    membership_path = os.path.join(os.path.dirname(input_dir_path), "region_membership.csv")
    region_name = os.path.splitext(os.path.basename(input_dir_path))[0]

    def remove_stale_mask():
        if os.path.exists(core_mask_path):
            os.remove(core_mask_path)

    if not os.path.exists(membership_path):
        remove_stale_mask()
        return

    membership = pd.read_csv(membership_path)
    required_cols = {"region", "Cell_ID", "role"}
    if not required_cols.issubset(membership.columns):
        remove_stale_mask()
        print(f"Region membership ignored: missing columns in {membership_path}")
        return

    region_membership = membership[membership["region"].astype(str) == region_name].copy()
    if region_membership.empty:
        remove_stale_mask()
        return

    cell_ids = st_data["Cell_ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    member_ids = region_membership["Cell_ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    core_ids = set(
        region_membership.loc[
            region_membership["role"].astype(str).str.lower() == "core", "Cell_ID"
        ].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    included_ids = set(member_ids)

    core_mask = cell_ids.isin(core_ids).to_numpy(dtype=bool)
    missing = int((~cell_ids.isin(included_ids)).sum())
    if core_mask.sum() == 0:
        remove_stale_mask()
        print(f"Region membership ignored: no core cells matched for {region_name}")
        return

    np.save(core_mask_path, core_mask)
    print(
        f"Core-buffer mask saved | region={region_name} | "
        f"core_cells={int(core_mask.sum())} | "
        f"buffer_cells={int(len(core_mask) - core_mask.sum())} | "
        f"unmatched_cells={missing}"
    )


def parse_arguments():
    parser = argparse.ArgumentParser(description='KTGACCI arguments')
    parser.add_argument("-m", "--mode", type=str, default="preprocess,train,test",
                        help="KTGACCI mode: preprocess,train,test")
    parser.add_argument("-i", "--inputdirpath", type=str, default="./data/seqfish/seqfish_dataframe.csv",
                        help="Input directory path where ST data is stored")
    parser.add_argument("-o", "--outputdirpath", type=str, default="./out/seqfish/ceshi/",
                        help="Output directory path where result will be stored")
    parser.add_argument("-s", "--studyname", type=str, default="seqFISH", help="KTGACCI study name")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for model initialization and training randomness.")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Seed for edge splitting and negative sampling.")
    parser.add_argument("-t", "--split", type=float, default=0.3, help="Test edge ratio [0,1)")
    parser.add_argument("-k", "--nearestneighbors", type=int, default=5,
                        help="Number of nearest neighbors for each cell")
    parser.add_argument("--use_pca", action="store_true",
                        help="Apply log1p + PCA to all gene columns.")
    parser.add_argument("--pca_n_components", type=int, default=None,
                        help="Number of PCA components. Default: auto.")
    parser.add_argument("--no_lr", action="store_true",
                        help="Disable LR-database usage; use all genes.")
    parser.add_argument("--feature_names_path", type=str, default=None,
                        help="Use a fixed feature-name list saved as .npy for transfer learning.")
    parser.add_argument("-fp", type=float, default=0,
                        help="Inject false-positive edges into training labels [0,1).")
    parser.add_argument("-fn", type=float, default=0,
                        help="Remove real edges from training labels [0,1).")
    parser.add_argument("--dropout", type=float, default=0.25,
                        help="Dropout rate for transformer and GCN layers [0,1)")
    parser.add_argument("--l2", type=float, default=1e-5,
                        help="L2 weight decay for optimizer.")
    parser.add_argument("--disjoint_train_ratio", type=float, default=0.3,
                        help="Fraction of training edges hidden from message passing (default: 0.3).")
    parser.add_argument("--no_cfem", action="store_true",
                        help="Disable CFEM block after Transformer.")
    parser.add_argument("--no_cecb", dest="no_cfem", action="store_true", help=argparse.SUPPRESS)
    ffn_group = parser.add_mutually_exclusive_group()
    ffn_group.add_argument("--pure_kan_ffn", action="store_true", default=True,
                           help="Use pure KAN-FFN in the Transformer (default).")
    ffn_group.add_argument("--no_pure_kan_ffn", dest="pure_kan_ffn", action="store_false",
                           help="Use a standard MLP FFN for the KAN ablation.")
    parser.add_argument("--kan_num", type=int, default=5,
                        help="Number of grid intervals for KAN B-spline (default: 5)")
    parser.add_argument("--kan_k", type=int, default=3,
                        help="Order of B-spline polynomial for KAN (default: 3)")
    parser.add_argument("--decoder", type=str, default="mlp",
                        choices=["innerproduct", "mlp"],
                        help="Link decoder (default: mlp).")
    parser.add_argument("--decoder_layers", type=int, default=2,
                        help="Number of MLP decoder layers (default: 2).")
    denoise_group = parser.add_mutually_exclusive_group()
    denoise_group.add_argument("--denoise_recon", action="store_true", default=True,
                               help="Train with masked feature reconstruction (default).")
    denoise_group.add_argument("--no_denoise_recon", dest="denoise_recon", action="store_false",
                               help="Disable masked feature reconstruction for ablation.")
    parser.add_argument("--feature_mask_rate", type=float, default=0.3,
                        help="Fraction of non-zero features masked during denoising (default: 0.3).")
    parser.add_argument("--expression_loss_weight", type=float, default=0.1,
                        help="Weight of masked feature reconstruction MSE.")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate for Adam optimizer (default: 0.001).")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early-stop after this many epochs without validation AUROC improvement (default: 50).")
    parser.add_argument("--transfer_test", action="store_true",
                        help="Load a trained model and evaluate without training.")
    parser.add_argument("--load_model_path", type=str, default=None,
                        help="Path to model .pth used with --transfer_test.")
    args = parser.parse_args()
    if args.patience < 1:
        parser.error("--patience must be a positive integer")
    return args


def build_KTGACCI_pytorch(data, hyperparams=None, use_cfem=True,
                          use_pure_kan_ffn=False, kan_num=5, kan_k=3,
                          decoder_type="innerproduct", decoder_num_layers=2):
    _, num_cellfeatures = data[0].x.shape[0], data[0].x.shape[1]
    hidden_dim = hyperparams["concat_hidden_dim"] // 2

    cellEncoder = models.GraphTrans_Encoder(
        num_features=num_cellfeatures,
        hidden_dim=hidden_dim,
        nhead=hyperparams.get("nhead", 4),
        num_layers=hyperparams.get("num_transformer_layers", 2),
        dropout=hyperparams.get("transformer_dropout", 0.25),
        use_cfem=use_cfem,
        use_pure_kan_ffn=use_pure_kan_ffn,
        kan_num=kan_num,
        kan_k=kan_k,
        use_denoise_recon=hyperparams.get("use_denoise_recon", False)
    )

    if hasattr(data[0], 'coords'):
        cellEncoder.coords = data[0].coords

    cellTEncoder = models.CellTEncoder(GraphTrans_Encoder=cellEncoder)
    gae = models.KTGACCI(
        encoder=cellTEncoder,
        decoder_type=decoder_type,
        embedding_dim=hidden_dim,
        decoder_num_layers=decoder_num_layers,
        decoder_dropout=hyperparams.get("transformer_dropout", 0.25)
    )

    return gae


def main():
    console = Console()
    with console.status("KTGACCI booting up...") as status:
        status.update(spinner="aesthetic", spinner_style="cyan")
        time.sleep(4)
        status.update(status="[cyan] Parsing arguments...")
        args = parse_arguments()
        set_random_seed(args.seed)
        print(f"Random seeds: training={args.seed}, split={args.split_seed}")

        mode = args.mode
        input_dir_path = args.inputdirpath
        output_dir_path = args.outputdirpath
        num_nearestneighbors = args.nearestneighbors
        studyname = args.studyname

        if os.path.exists(output_dir_path):
            prep_check = os.path.join(output_dir_path, "1_preprocessing_output")
            required_files = {"celllevel_adjacencylist.npy", "celllevel_adjacencymatrix.npy",
                              "celllevel_edgelist.npy", "celllevel_features.npy"}
            if not (os.path.exists(prep_check) and required_files.issubset(set(os.listdir(prep_check)))):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                output_dir_path = os.path.join(output_dir_path.rstrip("/\\"), f"cellchat_{timestamp}")

        preprocess_output_path = os.path.join(output_dir_path, "1_preprocessing_output")
        training_output_path = os.path.join(output_dir_path, "2_training_output")
        evaluation_output_path = os.path.join(output_dir_path, "3_evaluation_output")
        embedding_output_path = os.path.join(output_dir_path, "4_embedding_output")

        if not os.path.exists(output_dir_path):
            os.makedirs(output_dir_path, exist_ok=True)
        time.sleep(4)
        status.update(status="Done")
        time.sleep(2)

    if "preprocess" in mode:
        if not os.path.exists(preprocess_output_path):
            os.mkdir(preprocess_output_path)
        start_time = time.time()
        print("\n#------------------------------------ Loading in data ---------------------------------#\n")
        st_data = pd.read_csv(input_dir_path, index_col=None)
        assert {"Cell_ID", "X", "Y", "Cell_Type"}.issubset(set(st_data.columns.to_list()))

        numcells, totalnumgenes = st_data.shape[0], st_data.shape[1] - 4
        print(f"{numcells} Cell & {totalnumgenes} Total Genes\n")

        metadata_cols = ["Cell_ID", "X", "Y", "Cell_Type"]

        if args.feature_names_path is not None:
            fixed_feature_names = np.load(args.feature_names_path, allow_pickle=True).astype(str).tolist()
            missing_features = [name for name in fixed_feature_names if name not in st_data.columns]
            if missing_features:
                preview = ", ".join(missing_features[:10])
                raise ValueError(
                    f"{len(missing_features)} fixed features are missing from target data. "
                    f"Examples: {preview}"
                )
            selected_st_data = pd.concat(
                [st_data[metadata_cols], st_data[fixed_feature_names]],
                axis=1
            )
            print(
                f"Fixed feature list loaded | features={len(fixed_feature_names)} | "
                f"path={args.feature_names_path}"
            )
        elif args.no_lr and args.use_pca:
            pca_components = (
                args.pca_n_components
                if args.pca_n_components is not None
                else 300
            )
            selected_st_data, explained_variance = preprocessing.select_all_genes_pca(
                st_data,
                n_components=pca_components,
                random_state=args.seed,
            )
            print(
                f"No-LR full-gene PCA | components={pca_components} | "
                f"explained_variance={explained_variance:.2%}"
            )
        else:
            selected_st_data = st_data

        print("\n#------------------------------------ Preprocessing ----------------------------------#\n")

        if not os.path.exists(preprocess_output_path):
            os.mkdir(preprocess_output_path)

        celllevel_adj, _ = preprocessing.construct_celllevel_graph(
            selected_st_data, num_nearestneighbors, get_edges=False
        )
        celllevel_edgelist = preprocessing.convert_adjacencylist2edgelist(celllevel_adj)

        assert celllevel_edgelist.shape == (2, celllevel_adj.shape[0] * celllevel_adj.shape[1])

        np.save(os.path.join(preprocess_output_path, "celllevel_adjacencylist.npy"), celllevel_adj)
        np.save(os.path.join(preprocess_output_path, "celllevel_adjacencymatrix.npy"),
                preprocessing.convert_adjacencylist2adjacencymatrix(celllevel_adj))
        np.save(os.path.join(preprocess_output_path, "celllevel_edgelist.npy"), celllevel_edgelist)

        selected_feature_df = selected_st_data.drop(["Cell_ID", "Cell_Type", "X", "Y"], axis=1)
        celllevel_features = selected_feature_df.values
        np.save(os.path.join(preprocess_output_path, "celllevel_features.npy"), celllevel_features)
        np.save(
            os.path.join(preprocess_output_path, "celllevel_feature_names.npy"),
            selected_feature_df.columns.to_numpy(dtype=str)
        )

        coords = st_data[["X", "Y"]].values
        np.save(os.path.join(preprocess_output_path, "celllevel_coords.npy"), coords)
        save_region_core_mask_if_available(st_data, input_dir_path, preprocess_output_path)

        print(f"Finished preprocessing in {(time.time() - start_time) / 60:.1f} mins.\n")

    if "train" in mode and not args.transfer_test:
        hyperparameters = {
            "concat_hidden_dim": 128,
            "optimizer": "adam",
            "criterion": torch.nn.BCELoss(),
            "num_epochs": 1500,
            "patience": args.patience,
            "split": args.split,
            "output_path": output_dir_path,
            "num_transformer_layers": 2,
            "nhead": 4,
            "transformer_dropout": args.dropout,
            "l2_weight_decay": args.l2,
            "disjoint_train_ratio": args.disjoint_train_ratio,
            "use_denoise_recon": args.denoise_recon,
            "feature_mask_rate": args.feature_mask_rate,
            "expression_loss_weight": args.expression_loss_weight,
            "seed": args.seed,
            "split_seed": args.split_seed,
        }

        false_edges = None if args.fp == 0 and args.fn == 0 else {"fp": args.fp, "fn": args.fn}
        celllevel_data = training.create_pyg_data(
            preprocess_output_path,
            hyperparameters["split"],
            false_edges,
            hyperparameters["disjoint_train_ratio"],
            seed=args.split_seed
        )

        if not os.path.exists(training_output_path):
            os.mkdir(training_output_path)
        if not os.path.exists(evaluation_output_path):
            os.mkdir(evaluation_output_path)
        if not os.path.exists(embedding_output_path):
            os.mkdir(embedding_output_path)

        # Check the actual output filesystem before spending time on training.
        with tempfile.TemporaryFile(mode="w+b", dir=training_output_path) as handle:
            torch.save({"probe": torch.zeros(1)}, handle)
            handle.seek(0)
            torch.load(handle, map_location="cpu")
        print("Checkpoint output write/read check passed")

        print("\nTraining started")
        model = build_KTGACCI_pytorch(
            celllevel_data,
            hyperparameters,
            use_cfem=not args.no_cfem,
            use_pure_kan_ffn=args.pure_kan_ffn,
            kan_num=args.kan_num,
            kan_k=args.kan_k,
            decoder_type=args.decoder,
            decoder_num_layers=args.decoder_layers,
        ).to(device)

        if hyperparameters["optimizer"] == "adam":
            hyperparameters["optimizer"] = torch.optim.Adam(
                model.parameters(), lr=args.lr, weight_decay=hyperparameters["l2_weight_decay"]
            )

        trained_model, metrics_df = training.train_gae(
            model=model,
            data=celllevel_data,
            hyperparameters=hyperparameters
        )

        config_for_hash = {
            key: value
            for key, value in vars(args).items()
            if key not in {"inputdirpath", "outputdirpath", "mode"}
        }
        config_hash = hashlib.sha1(
            json.dumps(config_for_hash, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:8]
        run_id = f"{studyname}_s{args.seed}_ss{args.split_seed}_{config_hash}"

        model_path = os.path.join(training_output_path, f"model_{run_id}.pth")
        metrics_path = os.path.join(evaluation_output_path, f"metrics_{run_id}.csv")
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Saved metrics: {metrics_path}")
        save_model_checkpoint(trained_model.state_dict(), model_path)
        print(f"Saved run: {run_id}")

        final_evaluation, _ = training.evaluate_restored_gae(celllevel_data, trained_model)
        best_epoch_index = int(metrics_df["Val ROC"].idxmax()) if "Val ROC" in metrics_df else None
        with open(model_path, "rb") as handle:
            checkpoint_sha256 = hashlib.sha256(handle.read()).hexdigest()
        final_evaluation.update({
            "run_id": run_id,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "checkpoint": os.path.abspath(model_path),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_selection": "maximum validation AUROC" if best_epoch_index is not None
            else "final training epoch",
            "best_epoch_index": best_epoch_index,
            "preprocess_dir": os.path.abspath(preprocess_output_path),
            "disjoint_train_ratio": args.disjoint_train_ratio,
        })
        final_path = os.path.join(evaluation_output_path, f"final_evaluation_{run_id}.json")
        with open(final_path, "w", encoding="utf-8") as handle:
            json.dump(final_evaluation, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        final_rows = [{
            "seed": args.seed, "split_seed": args.split_seed, "split": name,
            "threshold": final_evaluation["threshold"],
            "threshold_source": final_evaluation["threshold_source"],
            **values,
        } for name, values in final_evaluation["metrics"].items()]
        pd.DataFrame(final_rows).to_csv(
            os.path.splitext(final_path)[0] + ".csv", index=False
        )
        print(f"Saved deterministic final evaluation: {final_path}")
        print(f"Final training-F1 threshold: {final_evaluation['threshold']:.9f}")

    if args.transfer_test:
        if args.load_model_path is None:
            raise ValueError("--transfer_test requires --load_model_path")
        if not os.path.exists(args.load_model_path):
            raise FileNotFoundError(f"Model file not found: {args.load_model_path}")

        hyperparameters = {
            "concat_hidden_dim": 128,
            "criterion": torch.nn.BCELoss(),
            "num_epochs": 0,
            "patience": 0,
            "split": args.split,
            "output_path": output_dir_path,
            "num_transformer_layers": 2,
            "nhead": 4,
            "transformer_dropout": args.dropout,
            "l2_weight_decay": args.l2,
            "disjoint_train_ratio": args.disjoint_train_ratio,
            "use_denoise_recon": args.denoise_recon,
            "feature_mask_rate": args.feature_mask_rate,
            "expression_loss_weight": args.expression_loss_weight,
            "seed": args.seed,
            "split_seed": args.split_seed,
        }

        false_edges = None if args.fp == 0 and args.fn == 0 else {"fp": args.fp, "fn": args.fn}
        celllevel_data = training.create_pyg_data(
            preprocess_output_path,
            hyperparameters["split"],
            false_edges,
            hyperparameters["disjoint_train_ratio"],
            seed=args.split_seed
        )

        if not os.path.exists(evaluation_output_path):
            os.mkdir(evaluation_output_path)

        model = build_KTGACCI_pytorch(
            celllevel_data,
            hyperparameters,
            use_cfem=not args.no_cfem,
            use_pure_kan_ffn=args.pure_kan_ffn,
            kan_num=args.kan_num,
            kan_k=args.kan_k,
            decoder_type=args.decoder,
            decoder_num_layers=args.decoder_layers,
        ).to(device)
        model.load_state_dict(torch.load(args.load_model_path, map_location=device))
        model.to(device)

        print("\nTransfer testing started")
        metrics_df = training.evaluate_gae_transfer(
            data=celllevel_data,
            model=model,
            hyperparameters=hyperparameters
        )

        config_for_hash = {
            key: value
            for key, value in vars(args).items()
            if key not in {"inputdirpath", "outputdirpath", "mode"}
        }
        config_hash = hashlib.sha1(
            json.dumps(config_for_hash, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:8]
        run_id = f"{studyname}_transfer_s{args.seed}_ss{args.split_seed}_{config_hash}"
        metrics_path = os.path.join(evaluation_output_path, f"metrics_{run_id}.csv")
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Saved transfer run: {run_id}")


if __name__ == "__main__":
    main()
