import torch
import torch.nn as nn
from utils.GCNPredictor import GCNPredictor


class ACGCN_MMP(nn.Module):

    def __init__(self, args):
        super(ACGCN_MMP, self).__init__()

        number_atom_features = 32
        graph_conv_layers: list = [128, 256, 512]  # 3 layers as per paper
        activation = None
        residual: bool = True
        batchnorm: bool = True
        dropout: float = args['DROP_OUT']  # 0.5 ###
        num_gnn_layers = len(graph_conv_layers)

        # GCN layer: 32 → 128 → 256 → 512 → Readout → 256-d per molecule
        self.gcn_layer = GCNPredictor(in_feats=number_atom_features,
                                    hidden_feats=graph_conv_layers,
                                    activation=activation,
                                    residual=[residual] * num_gnn_layers,
                                    batchnorm=[batchnorm] * num_gnn_layers,
                                    dropout=[dropout] * num_gnn_layers,
                                    n_tasks=1)  # n_tasks not used now

        # Combined FC layers: 512 → 1024 → 1
        self.combined_fc = nn.Sequential(
            nn.Linear(256 * 2, 1024),  # 256 + 256 = 512 → 1024
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(args['DROP_OUT']),  # ###
            nn.Linear(1024, 1)  # 1024 → 1
        )

    def forward(self, batch_smiles1, batch_smiles2):
        # Get 256-d features for each molecule
        smiles1 = self.gcn_layer(batch_smiles1, batch_smiles1.ndata['x'].float())
        smiles2 = self.gcn_layer(batch_smiles2, batch_smiles2.ndata['x'].float())
        
        # Concatenate features: 256 + 256 = 512
        combined = torch.cat((smiles1, smiles2), axis=1)
        
        # Combined FC layers
        out = self.combined_fc(combined)
        
        # Sigmoid activation for binary classification
        out = torch.sigmoid(out)
        out = out.squeeze(-1)
        
        return out, smiles1, smiles2