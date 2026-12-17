# KTGACCI

本目录包含 KTGACCI 核心训练代码和四个数据集的输入表。`models.py` 实现两层 Transformer 编码器、纯 KAN-FFN、CFEM、两层 GAT，以及 MLP 链接解码器和掩码重建分支。`preprocessing.py` 负责基因表达 PCA 和空间近邻图，`training.py` 负责数据划分、训练和评估，`main.py` 组装模型并保存输出。`kan/` 提供 KAN 层及其样条运算。

KAN 实现包含 pykan 代码，许可见 [`kan/LICENSE`](kan/LICENSE)。 [pykan 源码](https://github.com/KindXiaoming/pykan)

## 环境要求

实验环境使用 Python 3.8.18、PyTorch 1.13.1（CUDA 11.6）和 PyTorch Geometric 2.3.1。GPU 运行需要支持 CUDA 11.6 的 NVIDIA 驱动。具体版本和安装源见 [`environment.yml`](environment.yml) 与 [`requirements.txt`](requirements.txt)。

## 安装

在仓库根目录执行以下命令。

```powershell
conda env create -f environment.yml
conda activate ktgacci
```

若 Windows 的系统代理导致 pip 连接重置，并且网络允许直连软件包源，可在当前 PowerShell 会话中运行以下命令续装。

```powershell
$env:NO_PROXY = "$env:NO_PROXY,pypi.org,files.pythonhosted.org,download.pytorch.org,download-r2.pytorch.org,data.pyg.org".TrimStart(',')
conda env update -f environment.yml
```

## 数据

| 数据集 | 输入文件 |
| --- | --- |
| MERFISH | [`data/merfish/merfish_dataframe.csv`](data/merfish/merfish_dataframe.csv) |
| seqFISH | [`data/seqfish/seqfish_dataframe.csv`](data/seqfish/seqfish_dataframe.csv) |
| Seq-Scope | [`data/seqscope/seqscope_dataframe.csv`](data/seqscope/seqscope_dataframe.csv) |
| Breast CID4535 | [`data/breast/CID4535_dataframe.csv`](data/breast/CID4535_dataframe.csv) |

`CID4535_dataframe.csv` 由 Git LFS 管理。安装 Git LFS 后，若克隆得到的是指针文件，在仓库根目录运行 `git lfs pull` 下载完整 CSV。 [GitHub Git LFS 说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

## 运行示例 · Breast CID4535

在仓库根目录运行以下命令，对基因表达做 300 维 PCA，然后训练并评估 KTGACCI。

```powershell
python main.py --inputdirpath data/breast/CID4535_dataframe.csv --studyname breast --no_lr --use_pca --pca_n_components 300 -o out/breast
```

该命令使用默认的纯 KAN、CFEM、MLP 解码和掩码重建，模型种子和划分种子均为 `42`。验证集 AUROC 连续 50 轮未提高时早停，并恢复验证集 AUROC 最高的权重。预处理结果、权重和评估报告保存在 `out/breast/`。
