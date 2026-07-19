import torch
import torch.nn as nn
from utils.GCNPredictor import GCNPredictor
from utils.Geometriclearning_utils import GCPEncoder
from utils.flow_matching import RepresentationFMModule


class HyCliffFlowMMP(nn.Module):

    def __init__(self, args):
        super().__init__()

        number_atom_features = 32
        graph_conv_layers: list = [128, 256, 512]  # 3 layers as per paper
        activation = None
        residual: bool = True
        batchnorm: bool = True
        dropout: float = args['DROP_OUT']  # 0.5 ###
        num_gnn_layers = len(graph_conv_layers)
        fusion_dim = 256

        # GCN layer: 32 → 128 → 256 → 512 → Readout → 256-d per molecule
        self.gcn_layer = GCNPredictor(in_feats=number_atom_features,
                                    hidden_feats=graph_conv_layers,
                                    activation=activation,
                                    residual=[residual] * num_gnn_layers,
                                    batchnorm=[batchnorm] * num_gnn_layers,
                                    dropout=[dropout] * num_gnn_layers,
                                    n_tasks=1)  # n_tasks not used now
        self.geo_encoder = GCPEncoder(node_dim=number_atom_features, hidden_dim=fusion_dim, dropout=args['DROP_OUT'])
        self.use_fm = args.get('USE_FM', False)
        if self.use_fm:
            self.fm_module = RepresentationFMModule(
                fusion_dim,
                cond_dim=fusion_dim,
                dropout=args['DROP_OUT'],
                geometry="abp" if args.get('USE_ABP', False) else ("hyperbolic" if args.get('USE_HRCFM', False) else "euclidean"),
            )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']),
        )

        # Combined FC layers: 4 * fusion_dim → 1024 → 1
        self.combined_fc = nn.Sequential(
            nn.Linear(4 * fusion_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']),  # ###
            nn.Linear(1024, 1)  # 1024 → 1
        )

    def forward(self, batch_smiles1, batch_smiles2):
        if 'pos' not in batch_smiles1.ndata or 'pos' not in batch_smiles2.ndata:
            raise KeyError("Missing 3D coordinates in graph.ndata['pos']")

        z2d_1 = self.gcn_layer(batch_smiles1, batch_smiles1.ndata['x'].float())
        z2d_2 = self.gcn_layer(batch_smiles2, batch_smiles2.ndata['x'].float())

        z3d_1 = self.geo_encoder(batch_smiles1, batch_smiles1.ndata['x'].float(), batch_smiles1.ndata['pos'])
        z3d_2 = self.geo_encoder(batch_smiles2, batch_smiles2.ndata['x'].float(), batch_smiles2.ndata['pos'])

        u1 = self.fusion_mlp(torch.cat([z2d_1, z3d_1], dim=1))
        u2 = self.fusion_mlp(torch.cat([z2d_2, z3d_2], dim=1))
        combined = torch.cat([u1, u2, u1 - u2, torch.abs(u1 - u2)], dim=1)

        out = self.combined_fc(combined)
        out = torch.sigmoid(out)
        out = out.squeeze(-1)

        fm_loss = None
        if self.use_fm:
            fm_loss_1 = self.fm_module(z2d_1, z3d_1)
            fm_loss_2 = self.fm_module(z2d_2, z3d_2)
            fm_loss = (fm_loss_1 + fm_loss_2) / 2

        return out, u1, u2, fm_loss
