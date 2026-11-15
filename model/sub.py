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


class HyCliffFlowSUB(nn.Module):

    def __init__(self, args):
        super().__init__()
        
        number_atom_features = 32
        # Update to 3 layers as per Figure 3
        graph_conv_layers_core: list = [256, 512, 1024]
        graph_conv_layers_sub: list = [64, 128, 256]
        activation = None
        residual: bool = True
        batchnorm: bool = True
        dropout: float = args['DROP_OUT']
        
        # Output sizes based on Figure 3
        out_size_core = 256  # Core features output size
        out_size_sub = 64    # Substituent features output size
        predictor_hidden_feats_core: int = 256
        predictor_hidden_feats_sub: int = 64
        predictor_dropout: float = args['DROP_OUT']
        num_gnn_layers = len(graph_conv_layers_core)  # Now 3 layers
        fused_sub_dim = out_size_sub
        self.representation_mode = args.get('REPRESENTATION_MODE', 'fused')
        if self.representation_mode not in ('fused', 'pure2d', 'pure3d'):
            raise ValueError('Unsupported representation mode: {}'.format(self.representation_mode))
        self.transport_mode = transport_mode_from_args(args)
        if self.representation_mode != 'fused' and (
            self.transport_mode != 'none' or args.get('FM_LAMDA', 0.0) != 0.0
        ):
            raise ValueError('{} requires no transport and zero transport weight'.format(self.representation_mode))

        # Fused representation keeps the original 2D core and substituent encoders.
        if self.representation_mode != 'pure3d':
            self.gcn_layer_core = GCNPredictor(
                            in_feats=number_atom_features,
                            hidden_feats=graph_conv_layers_core,
                            activation=activation,
                            residual=[residual] * num_gnn_layers,
                            batchnorm=[batchnorm] * num_gnn_layers,
                            dropout=[dropout] * num_gnn_layers,
                            n_tasks=out_size_core,
                            predictor_hidden_feats=predictor_hidden_feats_core,
                            predictor_dropout=predictor_dropout)
        
            # Substituent GCN layer: 32 → 64 → 128 → 256 → Readout → 64
            self.gcn_layer_sub = GCNPredictor(
                            in_feats=number_atom_features,
                            hidden_feats=graph_conv_layers_sub,
                            activation=activation,
                            residual=[residual] * num_gnn_layers,
                            batchnorm=[batchnorm] * num_gnn_layers,
                            dropout=[dropout] * num_gnn_layers,
                            n_tasks=out_size_sub,
                            predictor_hidden_feats=predictor_hidden_feats_sub,
                            predictor_dropout=predictor_dropout)
        if self.representation_mode != 'pure2d':
            self.geo_encoder_sub = build_geometry_encoder(
                kind=args.get('GEOMETRY_ENCODER', 'legacy'),
                node_dim=number_atom_features,
                hidden_dim=out_size_sub,
                vector_dim=8,
                num_layers=args.get('GCP_NUM_LAYERS', 3),
                dropout=args['DROP_OUT'],
                knn_k=args.get('GCP_KNN_K', 8),
                frame_eps=args.get('GCP_FRAME_EPS', 1e-8),
            )
        self.transport_latent_dim = out_size_sub
        self.last_transport_diagnostics = {}
        self.use_fm = self.transport_mode != 'none'
        if self.use_fm:
            self.fm_module = RepresentationFMModule(
                out_size_sub,
                cond_dim=out_size_sub,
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
        self.sub_fusion_mlp = nn.Sequential(
            nn.Linear(out_size_sub if self.representation_mode != 'fused' else out_size_sub * 2, fused_sub_dim),
            nn.BatchNorm1d(fused_sub_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']),
        )

        combined_input_size = (0 if self.representation_mode == 'pure3d' else out_size_core) + fused_sub_dim * 4
        self.fc_layer2 = nn.Sequential(
            nn.Linear(combined_input_size, combined_input_size * 2),
            nn.BatchNorm1d(combined_input_size * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']))

        self.out_layer = nn.Linear(combined_input_size * 2, 1)

    def forward(self, batch_core, batch_sub1, batch_sub2):
        representation_mode = getattr(self, 'representation_mode', 'fused')
        if representation_mode != 'pure2d' and ('pos' not in batch_sub1.ndata or 'pos' not in batch_sub2.ndata):
            raise KeyError("Missing 3D coordinates in graph.ndata['pos']")

        if representation_mode != 'pure2d':
            sub1_3d = self.geo_encoder_sub(batch_sub1, batch_sub1.ndata['x'].float(), batch_sub1.ndata['pos'])
            sub2_3d = self.geo_encoder_sub(batch_sub2, batch_sub2.ndata['x'].float(), batch_sub2.ndata['pos'])
        if representation_mode == 'pure3d':
            sub1 = self.sub_fusion_mlp(sub1_3d)
            sub2 = self.sub_fusion_mlp(sub2_3d)
            out = torch.cat([sub1, sub2, sub1 - sub2, torch.abs(sub1 - sub2)], dim=1)
        else:
            core_2d = self.gcn_layer_core(batch_core, batch_core.ndata['x'].float())
            sub1_2d = self.gcn_layer_sub(batch_sub1, batch_sub1.ndata['x'].float())
            sub2_2d = self.gcn_layer_sub(batch_sub2, batch_sub2.ndata['x'].float())
            if representation_mode == 'pure2d':
                sub1 = self.sub_fusion_mlp(sub1_2d)
                sub2 = self.sub_fusion_mlp(sub2_2d)
            else:
                sub1 = self.sub_fusion_mlp(torch.cat([sub1_2d, sub1_3d], dim=1))
                sub2 = self.sub_fusion_mlp(torch.cat([sub2_2d, sub2_3d], dim=1))
            out = torch.cat([core_2d, sub1, sub2, sub1 - sub2, torch.abs(sub1 - sub2)], dim=1)
        out = self.fc_layer2(out)
        out = self.out_layer(out)
        out = out.squeeze(-1)

        fm_loss = None
        self.last_transport_diagnostics = {}
        if getattr(self, 'representation_mode', 'fused') == 'fused' and should_compute_transport(self.training, self.transport_mode):
            fm_loss_1, diag_1 = self.fm_module(sub1_2d, sub1_3d)
            fm_loss_2, diag_2 = self.fm_module(sub2_2d, sub2_3d)
            fm_loss = (fm_loss_1 + fm_loss_2) / 2
            self.last_transport_diagnostics = merge_transport_diagnostics([diag_1, diag_2])

        return out, sub1, sub2, fm_loss
