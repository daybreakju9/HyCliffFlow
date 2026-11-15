import torch
import torch.nn as nn
from utils.GCNPredictor import GCNPredictor
from utils.Geometriclearning_utils import build_geometry_encoder
from utils.flow_matching import (
    RepresentationFMModule,
    merge_transport_diagnostics,
    should_compute_transport,
    transport_mode_from_args,
)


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
        self.representation_mode = args.get('REPRESENTATION_MODE', 'fused')
        if self.representation_mode not in ('fused', 'pure2d', 'pure3d'):
            raise ValueError('Unsupported representation mode: {}'.format(self.representation_mode))
        self.transport_mode = transport_mode_from_args(args)
        if self.representation_mode != 'fused' and (
            self.transport_mode != 'none' or args.get('FM_LAMDA', 0.0) != 0.0
        ):
            raise ValueError('{} requires no transport and zero transport weight'.format(self.representation_mode))

        # GCN layer: 32 → 128 → 256 → 512 → Readout → 256-d per molecule
        if self.representation_mode != 'pure3d':
            self.gcn_layer = GCNPredictor(in_feats=number_atom_features,
                                        hidden_feats=graph_conv_layers,
                                        activation=activation,
                                        residual=[residual] * num_gnn_layers,
                                        batchnorm=[batchnorm] * num_gnn_layers,
                                        dropout=[dropout] * num_gnn_layers,
                                        n_tasks=1)  # n_tasks not used now
        if self.representation_mode != 'pure2d':
            self.geo_encoder = build_geometry_encoder(
                kind=args.get('GEOMETRY_ENCODER', 'legacy'),
                node_dim=number_atom_features,
                hidden_dim=fusion_dim,
                vector_dim=16,
                num_layers=args.get('GCP_NUM_LAYERS', 3),
                dropout=args['DROP_OUT'],
                knn_k=args.get('GCP_KNN_K', 8),
                frame_eps=args.get('GCP_FRAME_EPS', 1e-8),
            )
        self.transport_latent_dim = fusion_dim
        self.last_transport_diagnostics = {}
        self.use_fm = self.transport_mode != 'none'
        if self.use_fm:
            self.fm_module = RepresentationFMModule(
                fusion_dim,
                cond_dim=fusion_dim,
                dropout=args['DROP_OUT'],
                mode=self.transport_mode,
                condition_mode=args.get('TRANSPORT_CONDITION', 'z2d'),
                endpoint_scale_mode=args.get('ENDPOINT_SCALE_MODE', 'legacy'),
                endpoint_alpha=args.get('ENDPOINT_ALPHA', 1.0),
                flow_t_eps=args.get('FLOW_T_EPS', 1e-4),
                metric_eps=args.get('METRIC_EPS', 1e-6),
                hyperbolic_c=args.get('HYPERBOLIC_CURVATURE', 1.0),
                hyperbolic_noise_scale=args.get('HYPERBOLIC_NOISE_SCALE', 0.1),
                hyperbolic_clip_norm=args.get('HYPERBOLIC_CLIP_NORM', 5.0),
            )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim if self.representation_mode != 'fused' else fusion_dim * 2, fusion_dim),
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
        representation_mode = getattr(self, 'representation_mode', 'fused')
        if representation_mode != 'pure2d' and ('pos' not in batch_smiles1.ndata or 'pos' not in batch_smiles2.ndata):
            raise KeyError("Missing 3D coordinates in graph.ndata['pos']")

        if representation_mode != 'pure2d':
            z3d_1 = self.geo_encoder(batch_smiles1, batch_smiles1.ndata['x'].float(), batch_smiles1.ndata['pos'])
            z3d_2 = self.geo_encoder(batch_smiles2, batch_smiles2.ndata['x'].float(), batch_smiles2.ndata['pos'])
        if representation_mode == 'pure3d':
            u1 = self.fusion_mlp(z3d_1)
            u2 = self.fusion_mlp(z3d_2)
        else:
            z2d_1 = self.gcn_layer(batch_smiles1, batch_smiles1.ndata['x'].float())
            z2d_2 = self.gcn_layer(batch_smiles2, batch_smiles2.ndata['x'].float())
            if representation_mode == 'pure2d':
                u1 = self.fusion_mlp(z2d_1)
                u2 = self.fusion_mlp(z2d_2)
            else:
                u1 = self.fusion_mlp(torch.cat([z2d_1, z3d_1], dim=1))
                u2 = self.fusion_mlp(torch.cat([z2d_2, z3d_2], dim=1))
        combined = torch.cat([u1, u2, u1 - u2, torch.abs(u1 - u2)], dim=1)

        out = self.combined_fc(combined)
        out = out.squeeze(-1)

        fm_loss = None
        self.last_transport_diagnostics = {}
        if getattr(self, 'representation_mode', 'fused') == 'fused' and should_compute_transport(self.training, self.transport_mode):
            fm_loss_1, diag_1 = self.fm_module(z2d_1, z3d_1)
            fm_loss_2, diag_2 = self.fm_module(z2d_2, z3d_2)
            fm_loss = (fm_loss_1 + fm_loss_2) / 2
            self.last_transport_diagnostics = merge_transport_diagnostics([diag_1, diag_2])

        return out, u1, u2, fm_loss
