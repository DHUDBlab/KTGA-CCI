import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

try:
    from kan.KANLayer import KANLayer
    KAN_AVAILABLE = True
except ImportError:
    KAN_AVAILABLE = False
    print("[Warning] KAN module not available, KAN-FFN will be disabled")


class InnerProductDecoder(nn.Module):
    """Inner product decoder: score = sigmoid(z_i · z_j)"""
    def __init__(self):
        super().__init__()

    def forward(self, z, edge_index, sigmoid=True):
        src, dst = edge_index[0], edge_index[1]
        out = (z[src] * z[dst]).sum(dim=-1)
        return torch.sigmoid(out) if sigmoid else out


class MLPDecoder(nn.Module):
    """
    MLP decoder: concat([z_i, z_j]) -> MLP -> sigmoid
    Takes a pair of node embeddings and predicts edge probability.
    """
    def __init__(self, embedding_dim, hidden_dim=None, num_layers=2, dropout=0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embedding_dim * 2
        dims = [embedding_dim * 2] + [hidden_dim] * (num_layers - 1) + [1]
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z, edge_index, sigmoid=True):
        src, dst = edge_index[0], edge_index[1]
        pair = torch.cat([z[src], z[dst]], dim=-1)
        out = self.mlp(pair).squeeze(-1)
        return torch.sigmoid(out) if sigmoid else out


class CFEMBlock(nn.Module):
    """
    Channel-wise feature enhancement for node features.
    Enhances node features by modeling channel-wise importance through
    a compensation branch and a difference branch with channel attention.
    """
    def __init__(self, hidden_dim, cfem_hidden=None, dropout=0.1):
        super(CFEMBlock, self).__init__()

        if cfem_hidden is None:
            cfem_hidden = min(32, hidden_dim)
            cfem_hidden = max(8, cfem_hidden)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, cfem_hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(cfem_hidden, hidden_dim)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        Fv = self.norm1(x)
        Mv = x - Fv
        Mv_pool = Mv.mean(dim=0, keepdim=True)
        attn = self.fc1(Mv_pool)
        attn = self.relu(attn)
        attn = self.fc2(attn)
        attn = self.sigmoid(attn)
        Mv_x = Mv * attn
        out = Fv + Mv_x
        out = self.norm2(out)
        return out


class Add_And_LayerNorm(nn.Module):
    """Fused residual connection and layer normalization"""
    def __init__(self, embedding_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x1, x2):
        return self.norm(x1 + x2)


class KAN_FFN(nn.Module):
    """
    Residual KAN-FFN: Combines standard MLP with KAN in a residual fashion.

    out = MLP(x) + λ * KAN(x)  (hybrid mode)
    out = KAN(x)                (pure mode, when pure_kan=True)

    where MLP(x) = Linear -> SiLU -> Dropout -> Linear
    and   KAN(x) = KANLayer(D -> 4D) -> SiLU -> Dropout -> KANLayer(4D -> D)

    Args:
        dim: input/output feature dimension
        expand_dim: hidden dimension (default: 4 * dim)
        kan_num: number of grid intervals for B-spline (default: 5)
        kan_k: order of B-spline polynomial (default: 3)
        dropout: dropout rate (default: 0.1)
        pure_kan: if True, use only KAN (no MLP residual)
    """
    def __init__(self, dim, expand_dim=None, kan_num=5, kan_k=3, dropout=0.1,
                 lambda_init=1.0, pure_kan=False):
        super().__init__()
        if expand_dim is None:
            expand_dim = dim * 4

        self.dim = dim
        self.expand_dim = expand_dim
        self.pure_kan = pure_kan

        if pure_kan:
            self.mlp = None
        else:
            self.mlp = nn.Sequential(
                nn.Linear(dim, expand_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(expand_dim, dim)
            )

        if not KAN_AVAILABLE:
            if pure_kan:
                raise RuntimeError("Pure KAN-FFN requires kan.KANLayer to be available")
            self.use_kan = False
            self.lambda_kan = nn.Parameter(torch.tensor(lambda_init))
            return

        self.use_kan = True
        self.lambda_kan = nn.Parameter(torch.tensor(lambda_init))

        self.kan1 = KANLayer(
            in_dim=dim,
            out_dim=expand_dim,
            num=kan_num,
            k=kan_k,
            base_fun=nn.SiLU(),
            grid_eps=0.02,
            grid_range=[-1, 1],
            sp_trainable=True,
            sb_trainable=True,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        self.kan2 = KANLayer(
            in_dim=expand_dim,
            out_dim=dim,
            num=kan_num,
            k=kan_k,
            base_fun=nn.SiLU(),
            grid_eps=0.02,
            grid_range=[-1, 1],
            sp_trainable=True,
            sb_trainable=True,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x_flat = x.reshape(-1, x.size(-1))
        elif x.dim() == 2:
            x_flat = x
        else:
            x_flat = x

        if not self.use_kan:
            result = self.mlp(x_flat)
        else:
            h1, _, _, _ = self.kan1(x_flat)
            h1 = F.silu(h1)
            h1 = self.dropout(h1)
            h2, _, _, _ = self.kan2(h1)
            lambda_val = F.softplus(self.lambda_kan)

            if self.pure_kan:
                result = h2
            else:
                result = self.mlp(x_flat) + lambda_val * h2

        if len(orig_shape) == 3:
            result = result.reshape(orig_shape[0], orig_shape[1], -1)
        elif len(orig_shape) == 2:
            result = result.reshape(orig_shape[0], -1)

        return result


class EncoderLayer(nn.Module):
    """
    Standard Transformer Encoder Layer (Q=K=V self-attention).
    Manual QKV implementation for flexibility.
    """
    def __init__(self, embedding_dim, head_num=4, qkv_dim=None, dropout=0.1, ff_hidden_dim=None,
                 use_kan_ffn=False, use_pure_kan_ffn=False, kan_num=5, kan_k=3):
        super().__init__()
        if qkv_dim is None:
            qkv_dim = embedding_dim // head_num
        if ff_hidden_dim is None:
            ff_hidden_dim = embedding_dim * 4

        self.head_num = head_num
        self.qkv_dim = qkv_dim
        self.embedding_dim = embedding_dim

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.use_kan_ffn = use_kan_ffn or use_pure_kan_ffn
        self.use_pure_kan_ffn = use_pure_kan_ffn
        if self.use_kan_ffn:
            self.feed_forward = KAN_FFN(
                dim=embedding_dim,
                expand_dim=ff_hidden_dim,
                kan_num=kan_num,
                kan_k=kan_k,
                dropout=dropout,
                pure_kan=use_pure_kan_ffn
            )
        else:
            self.feed_forward = nn.Sequential(
                nn.Linear(embedding_dim, ff_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(ff_hidden_dim, embedding_dim)
            )

        self.add_norm1 = Add_And_LayerNorm(embedding_dim)
        self.add_norm2 = Add_And_LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(0)

        batch_size, node_count, _ = x.shape

        q = self._reshape_heads(self.Wq(x))
        k = self._reshape_heads(self.Wk(x))
        v = self._reshape_heads(self.Wv(x))

        scores = torch.matmul(q, k.transpose(2, 3)) / (self.qkv_dim ** 0.5)
        if attn_mask is not None:
            if attn_mask.shape != (node_count, node_count):
                raise ValueError(
                    f"attn_mask must have shape ({node_count}, {node_count}), "
                    f"got {tuple(attn_mask.shape)}"
                )
            attn_mask = attn_mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(
                attn_mask.unsqueeze(0).unsqueeze(0),
                float("-inf")
            )
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, node_count, -1)
        mh_out = self.multi_head_combine(attn_output)

        x = self.add_norm1(x, self.dropout(mh_out))
        ff_out = self.feed_forward(x)
        x = self.add_norm2(x, ff_out)

        if is_2d:
            x = x.squeeze(0)

        return x

    def _reshape_heads(self, x):
        B, N, _ = x.shape
        return x.reshape(B, N, self.head_num, self.qkv_dim).transpose(1, 2)


class NodeEncoder(nn.Module):
    """
    Node feature encoder using stacked Transformer Encoder Layers.
    Processes node features through self-attention to capture node-node relationships.
    """
    def __init__(self, input_dim, embedding_dim, num_layers=2, head_num=4, dropout=0.1,
                 use_kan_ffn=False, use_pure_kan_ffn=False, kan_num=5, kan_k=3):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        self.input_proj = nn.Linear(input_dim, embedding_dim)

        self.layers = nn.ModuleList([
            EncoderLayer(
                embedding_dim=embedding_dim,
                head_num=head_num,
                dropout=dropout,
                use_kan_ffn=use_kan_ffn,
                use_pure_kan_ffn=use_pure_kan_ffn,
                kan_num=kan_num,
                kan_k=kan_k
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, coords=None, attn_mask=None):
        h = self.input_proj(x)
        h = F.relu(h)
        h = self.dropout(h)

        for layer in self.layers:
            h = layer(h, attn_mask=attn_mask)

        return h


class GraphTrans_Encoder(torch.nn.Module):
    def __init__(self, num_features, hidden_dim, nhead=4, num_layers=2, dropout=0.2,
                 use_cfem=True, use_pure_kan_ffn=False, kan_num=5, kan_k=3,
                 use_denoise_recon=False):
        super(GraphTrans_Encoder, self).__init__()

        gat_heads = 4
        gat_out_heads = 4

        self.conv1 = GATConv(hidden_dim, hidden_dim, heads=gat_heads, concat=True, dropout=dropout)
        self.conv2 = GATConv(gat_heads * hidden_dim, hidden_dim, heads=gat_out_heads, concat=False, dropout=dropout)

        self.node_encoder = NodeEncoder(
            input_dim=num_features,
            embedding_dim=hidden_dim,
            num_layers=num_layers,
            head_num=nhead,
            dropout=dropout,
            use_pure_kan_ffn=use_pure_kan_ffn,
            kan_num=kan_num,
            kan_k=kan_k
        )

        self.use_denoise_recon = use_denoise_recon
        self.last_x_reconstructed = None
        if use_denoise_recon:
            self.expression_decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, num_features)
            )

        self.training_mode = True
        self.dropout_rate = dropout
        self.coords = None

        self.use_cfem = use_cfem
        if use_cfem:
            self.cfem = CFEMBlock(hidden_dim, dropout=dropout)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Normalize the module path used by existing checkpoints.
        legacy_prefix = prefix + "cecb."
        current_prefix = prefix + "cfem."
        for key in tuple(state_dict):
            if key.startswith(legacy_prefix):
                current_key = current_prefix + key[len(legacy_prefix):]
                if current_key not in state_dict:
                    state_dict[current_key] = state_dict.pop(key)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x, edge_index):
        x_res = x
        is_training = self.training

        h_global = self.node_encoder(x, coords=self.coords)
        if self.use_denoise_recon:
            self.last_x_reconstructed = self.expression_decoder(h_global)
        else:
            self.last_x_reconstructed = None

        if self.use_cfem:
            h_local = self.cfem(h_global)
        else:
            h_local = h_global

        h_local = F.dropout(h_local, p=self.dropout_rate, training=is_training)
        h_local = F.elu(self.conv1(h_local, edge_index))

        h_local = F.dropout(h_local, p=self.dropout_rate, training=is_training)
        h_local = self.conv2(h_local, edge_index)

        x_res_proj = self.node_encoder.input_proj(x_res)
        x = h_local + F.relu(x_res_proj)

        return F.dropout(x, p=self.dropout_rate, training=is_training)


class KTGACCI(torch.nn.Module):
    """
    GAE wrapper with pluggable decoder.
    decoder_type: "innerproduct" or "mlp"
    """
    def __init__(self, encoder, decoder_type="innerproduct",
                 embedding_dim=None, decoder_num_layers=2, decoder_dropout=0.0):
        super().__init__()
        self.encoder = encoder
        self.decoder_type = decoder_type
        if decoder_type == "mlp":
            self.decoder = MLPDecoder(
                embedding_dim=embedding_dim,
                num_layers=decoder_num_layers,
                dropout=decoder_dropout
            )
        else:
            self.decoder = InnerProductDecoder()

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def get_expression_reconstruction(self):
        return self.encoder.encoder_c.last_x_reconstructed

    def recon_loss(self, z, pos_edge_index, neg_edge_index):
        pos_score = self.decoder(z, pos_edge_index, sigmoid=False)
        neg_score = self.decoder(z, neg_edge_index, sigmoid=False)
        return F.binary_cross_entropy_with_logits(
            torch.cat([pos_score, neg_score]),
            torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        )

    def test(self, z, pos_edge_index, neg_edge_index):
        """Compute ROC-AUC and Average Precision on given edges."""
        from sklearn.metrics import roc_auc_score, average_precision_score
        pos_pred = self.decoder(z, pos_edge_index, sigmoid=True)
        neg_pred = self.decoder(z, neg_edge_index, sigmoid=True)
        pred = torch.cat([pos_pred, neg_pred], dim=0)
        pos_y = torch.ones(pos_pred.size(0))
        neg_y = torch.zeros(neg_pred.size(0))
        y = torch.cat([pos_y, neg_y], dim=0)
        try:
            rocauc = roc_auc_score(y.cpu().numpy(), pred.detach().cpu().numpy())
            ap = average_precision_score(y.cpu().numpy(), pred.detach().cpu().numpy())
        except ValueError:
            rocauc, ap = float("nan"), float("nan")
        return rocauc, ap


class CellTEncoder(torch.nn.Module):
    def __init__(self, GraphTrans_Encoder):
        super(CellTEncoder, self).__init__()
        self.encoder_c = GraphTrans_Encoder

    def forward(self, x_c, edge_index_c):
        Z_c = self.encoder_c(x_c, edge_index_c)
        return Z_c
