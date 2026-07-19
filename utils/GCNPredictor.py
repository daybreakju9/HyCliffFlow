import torch.nn as nn
from dgllife.model.model_zoo.gcn_predictor import MLPPredictor
from dgllife.model.gnn.gcn import GCN
from dgllife.model.readout.weighted_sum_and_max import WeightedSumAndMax


class GCNPredictor(nn.Module):

    def __init__(self, in_feats, hidden_feats=None, gnn_norm=None, activation=None,
                 residual=None, batchnorm=None, dropout=None, classifier_hidden_feats=128,
                 classifier_dropout=0., n_tasks=1, predictor_hidden_feats=128,
                 predictor_dropout=0.):
        super(GCNPredictor, self).__init__()
        
        # Handle deprecated parameters for backward compatibility
        if predictor_hidden_feats == 128 and classifier_hidden_feats != 128:
            predictor_hidden_feats = classifier_hidden_feats

        if predictor_dropout == 0. and classifier_dropout != 0.:
            predictor_dropout = classifier_dropout
        
        # Check configurations
        is_mmp_variant = len(hidden_feats) == 3 and hidden_feats == [128, 256, 512]
        is_sub_variant = len(hidden_feats) == 3  # HyCliffFlowSUB uses 3 layers
        
        if is_mmp_variant or is_sub_variant:
            # Both HyCliffFlow variants use a single GCN with 3 layers
            self.gnn = GCN(in_feats=in_feats,
                           hidden_feats=hidden_feats,
                           activation=activation,
                           residual=residual,
                           batchnorm=batchnorm,
                           dropout=dropout)
            
            # Readout layer: WeightedSumAndMax (required by paper)
            gnn_out_feats = hidden_feats[-1]
            self.readout = WeightedSumAndMax(gnn_out_feats)
            
            if is_mmp_variant:
                # HyCliffFlowMMP: 1024 → 256 → 256
                self.fc = nn.Sequential(
                    nn.Linear(2 * gnn_out_feats, 256),  # 2*512=1024 → 256
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout[-1]),
                    nn.Linear(256, 256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout[-1])
                )
            else:
                # HyCliffFlowSUB: Readout → MLPPredictor (adjust output size based on hidden_feats)
                self.fc = MLPPredictor(2 * gnn_out_feats, predictor_hidden_feats,
                                      n_tasks, predictor_dropout)
            
            self.is_single_gcn = True
        else:
            # Fallback for any other configuration (should not be used now)
            self.gnn = GCN(in_feats=in_feats,
                           hidden_feats=[int(num_feats) for num_feats in hidden_feats],
                           activation=activation,
                           residual=residual,
                           batchnorm=batchnorm,
                           dropout=dropout)

            self.gnn1 = GCN(in_feats=int(hidden_feats[0]),
                            hidden_feats=[int(num_feats) * 2 for num_feats in hidden_feats],
                            activation=activation,
                            residual=residual,
                            batchnorm=batchnorm,
                            dropout=dropout)

            self.gnn2 = GCN(in_feats=int(hidden_feats[0]) * 2,
                            hidden_feats=[int(num_feats) * 4 for num_feats in hidden_feats],
                            activation=activation,
                            residual=residual,
                            batchnorm=batchnorm,
                            dropout=dropout)

            gnn_out_feats = self.gnn2.hidden_feats[-1]
            self.readout = WeightedSumAndMax(gnn_out_feats)
            self.fc = MLPPredictor(2 * gnn_out_feats, predictor_hidden_feats,
                                  n_tasks, predictor_dropout)
            
            self.is_single_gcn = False

    def forward(self, bg, feats):
        if self.is_single_gcn:
            # Single GCN forward pass for both HyCliffFlow variants
            node_feats = self.gnn(bg, feats)
            graph_feats = self.readout(bg, node_feats)
            return self.fc(graph_feats)
        else:
            # Fallback forward pass
            node_feats = self.gnn(bg, feats)
            bg.ndata['x'] = node_feats.double()
            node_feats1 = self.gnn1(bg, node_feats)
            bg.ndata['x'] = node_feats1.double()
            node_feats2 = self.gnn2(bg, node_feats1)
            graph_feats = self.readout(bg, node_feats2)
            return self.fc(graph_feats)
