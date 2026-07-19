import torch
import torch.nn as nn
from utils.GCNPredictor import GCNPredictor
from utils.Geometriclearning_utils import GCPEncoder
from utils.flow_matching import RepresentationFMModule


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

        # Core GCN layer: 32 → 256 → 512 → 1024 → Readout → 256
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
        self.geo_encoder_sub = GCPEncoder(node_dim=number_atom_features, hidden_dim=out_size_sub, dropout=args['DROP_OUT'])
        self.use_fm = args.get('USE_FM', False)
        if self.use_fm:
            self.fm_module = RepresentationFMModule(
                out_size_sub,
                cond_dim=out_size_sub,
                dropout=args['DROP_OUT'],
                geometry="abp" if args.get('USE_ABP', False) else ("hyperbolic" if args.get('USE_HRCFM', False) else "euclidean"),
            )
        self.sub_fusion_mlp = nn.Sequential(
            nn.Linear(out_size_sub * 2, fused_sub_dim),
            nn.BatchNorm1d(fused_sub_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']),
        )

        combined_input_size = out_size_core + fused_sub_dim * 2 + fused_sub_dim * 2
        self.fc_layer2 = nn.Sequential(
            nn.Linear(combined_input_size, combined_input_size * 2),
            nn.BatchNorm1d(combined_input_size * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']))

        self.out_layer = nn.Linear(combined_input_size * 2, 1)

    def forward(self, batch_core, batch_sub1, batch_sub2):
        if 'pos' not in batch_sub1.ndata or 'pos' not in batch_sub2.ndata:
            raise KeyError("Missing 3D coordinates in graph.ndata['pos']")

        core_2d = self.gcn_layer_core(batch_core, batch_core.ndata['x'].float())
        sub1_2d = self.gcn_layer_sub(batch_sub1, batch_sub1.ndata['x'].float())
        sub2_2d = self.gcn_layer_sub(batch_sub2, batch_sub2.ndata['x'].float())

        sub1_3d = self.geo_encoder_sub(batch_sub1, batch_sub1.ndata['x'].float(), batch_sub1.ndata['pos'])
        sub2_3d = self.geo_encoder_sub(batch_sub2, batch_sub2.ndata['x'].float(), batch_sub2.ndata['pos'])

        sub1 = self.sub_fusion_mlp(torch.cat([sub1_2d, sub1_3d], dim=1))
        sub2 = self.sub_fusion_mlp(torch.cat([sub2_2d, sub2_3d], dim=1))

        out = torch.cat([core_2d, sub1, sub2, sub1 - sub2, torch.abs(sub1 - sub2)], dim=1)
        out = self.fc_layer2(out)
        out = self.out_layer(out)
        out = torch.sigmoid(out)
        out = out.squeeze(-1)

        fm_loss = None
        if self.use_fm:
            fm_loss_1 = self.fm_module(sub1_2d, sub1_3d)
            fm_loss_2 = self.fm_module(sub2_2d, sub2_3d)
            fm_loss = (fm_loss_1 + fm_loss_2) / 2

        return out, sub1, sub2, fm_loss
