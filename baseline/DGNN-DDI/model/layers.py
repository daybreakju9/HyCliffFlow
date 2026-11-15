"""SA-DMPNN and hierarchical co-attention layers."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GraphConv, global_add_pool
from torch_geometric.utils import degree, softmax
from torch_scatter import scatter

class GlobalAttentionPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__(); self.score = GraphConv(hidden_dim, 1)
    def forward(self, x, edge_index, batch):
        weights = softmax(self.score(x, edge_index), batch, dim=0)
        return global_add_pool(x * weights, batch)

class ResidualMLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__(); width = 6 * hidden_dim
        self.first = nn.Sequential(nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, width))
        self.middle1 = nn.Sequential(nn.BatchNorm1d(width), nn.PReLU(), nn.Linear(width, width))
        self.middle2 = nn.Sequential(nn.BatchNorm1d(width), nn.PReLU(), nn.Linear(width, width))
        self.last = nn.Sequential(nn.BatchNorm1d(width), nn.PReLU(), nn.Linear(width, hidden_dim))
    def forward(self, x):
        x = self.first(x); x = (self.middle1(x) + x) / 2; x = (self.middle2(x) + x) / 2
        return self.last(x)

class SADMPNN(nn.Module):
    def __init__(self, hidden_dim, message_steps=3):
        super().__init__(); self.message_steps = message_steps
        self.source = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.target = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.step_pool = GlobalAttentionPool(hidden_dim)
        self.step_projection = nn.Linear(hidden_dim, hidden_dim)
        self.step_query = nn.Parameter(torch.empty(1, hidden_dim, message_steps))
        self.step_bias = nn.Parameter(torch.zeros(1, 1, message_steps))
        self.node_update = ResidualMLP(hidden_dim)
        nn.init.xavier_uniform_(self.step_query)
    def forward(self, data, node_x, edge_attr):
        edge_index = data.edge_index
        initial = (self.source(node_x)[edge_index[0]] + self.target(node_x)[edge_index[1]] + self.edge(edge_attr)) / 3
        state = initial; states, graphs = [], []
        for _ in range(self.message_steps):
            if data.line_graph_edge_index.numel():
                state = initial + scatter(state[data.line_graph_edge_index[0]], data.line_graph_edge_index[1],
                                          dim=0, dim_size=initial.size(0), reduce="add")
            else:
                state = initial
            graph = self.step_pool(state, data.line_graph_edge_index, data.edge_index_batch)
            states.append(state); graphs.append(torch.tanh(self.step_projection(graph)))
        graph_steps = torch.stack(graphs, dim=-1); edge_steps = torch.stack(states, dim=-1)
        scores = torch.softmax((graph_steps * self.step_query).sum(1, keepdim=True) + self.step_bias, dim=-1)
        counts = degree(data.edge_index_batch, num_nodes=graph_steps.size(0), dtype=torch.long)
        edge_scores = torch.repeat_interleave(scores, counts, dim=0)
        combined = (edge_steps * edge_scores).sum(-1)
        incoming = scatter(combined, edge_index[1], dim=0, dim_size=node_x.size(0), reduce="add")
        return self.node_update(node_x + incoming)

class CoAttention(nn.Module):
    """Symmetric co-attention over hierarchy levels."""
    def __init__(self, hidden_dim):
        super().__init__(); half = max(1, hidden_dim // 2)
        self.projection = nn.Linear(hidden_dim, half, bias=False)
        self.bias = nn.Parameter(torch.zeros(half)); self.score = nn.Linear(half, 1, bias=False)
    def forward(self, left, right):
        energy = self.score(torch.tanh(self.projection(left).unsqueeze(2) + self.projection(right).unsqueeze(1) + self.bias)).squeeze(-1)
        return torch.softmax(energy.flatten(1), dim=-1).view_as(energy)
