"""DGNN-DDI encoder adapted to symmetric molecular-pair classification."""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool
from .layers import CoAttention, GlobalAttentionPool, SADMPNN

class DGNNDDI(nn.Module):
    def __init__(self, node_dim, edge_dim=6, hidden_dim=64, message_steps=3, num_blocks=3, dropout=0.2):
        super().__init__()
        self.model_config = dict(model_type="mmp", node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
                                 message_steps=message_steps, num_blocks=num_blocks, dropout=dropout)
        self.node_input = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.PReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_input = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.blocks = nn.ModuleList([SADMPNN(hidden_dim, message_steps) for _ in range(num_blocks)])
        self.readouts = nn.ModuleList([GlobalAttentionPool(hidden_dim) for _ in range(num_blocks)])
        self.co_attention = CoAttention(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.PReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
    def encode(self, data):
        if data.edge_index.size(1) == 0:
            raise ValueError("DGNN-DDI requires molecules containing at least one bond")
        nodes, edges, levels = self.node_input(data.x), self.edge_input(data.edge_attr), []
        for block, readout in zip(self.blocks, self.readouts):
            nodes = block(data, nodes, edges); levels.append(readout(nodes, data.edge_index, data.batch))
        return torch.stack(levels, dim=1)
    def forward(self, left, right):
        left_levels, right_levels = self.encode(left), self.encode(right)
        attention = self.co_attention(left_levels, right_levels)
        left_emb = (left_levels * attention.sum(dim=2).unsqueeze(-1)).sum(dim=1)
        right_emb = (right_levels * attention.sum(dim=1).unsqueeze(-1)).sum(dim=1)
        pair = torch.cat([left_emb + right_emb, torch.abs(left_emb - right_emb), left_emb * right_emb], dim=-1)
        return self.classifier(pair).squeeze(-1)

class DGNNDDISUB(DGNNDDI):
    """Core/substituent variant for matched molecular-pair datasets."""
    def __init__(self, node_dim, edge_dim=6, hidden_dim=64, message_steps=3, num_blocks=3, dropout=0.2):
        super().__init__(node_dim, edge_dim, hidden_dim, message_steps, num_blocks, dropout)
        self.model_config["model_type"] = "sub"
        self.core_sub_fusion = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.PReLU(), nn.Dropout(dropout))

    def forward(self, core, substituent1, substituent2):
        core_levels = self.encode(core)
        left_levels = self.core_sub_fusion(torch.cat([core_levels, self.encode(substituent1)], dim=-1))
        right_levels = self.core_sub_fusion(torch.cat([core_levels, self.encode(substituent2)], dim=-1))
        attention = self.co_attention(left_levels, right_levels)
        left_emb = (left_levels * attention.sum(dim=2).unsqueeze(-1)).sum(dim=1)
        right_emb = (right_levels * attention.sum(dim=1).unsqueeze(-1)).sum(dim=1)
        pair = torch.cat([left_emb + right_emb, torch.abs(left_emb - right_emb), left_emb * right_emb], dim=-1)
        return self.classifier(pair).squeeze(-1)

def build_model(model_type="mmp", **kwargs):
    kind = str(model_type).lower()
    if kind == "mmp": return DGNNDDI(**kwargs)
    if kind == "sub": return DGNNDDISUB(**kwargs)
    raise ValueError(f"unknown model type: {model_type!r}; expected MMP or SUB")
