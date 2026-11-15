import dgl
import dgl.function as fn
import torch
import torch.nn as nn

from utils.geometry import normalize_vector, pairwise_distance, relative_vector
from utils.gcp_geometry import (
    batch_center_coordinates,
    build_3d_edges,
    edge_geometry,
    validate_coordinates,
)
from utils.gcp_layers import GCPConv, VectorNorm


def get_edge_geometry(graph, coords):
    src, dst = graph.edges(order='eid')
    rel_vec = relative_vector(coords[src], coords[dst])
    dist = pairwise_distance(rel_vec)
    direction = normalize_vector(rel_vec)
    return src, dst, rel_vec, direction, dist


def aggregate_edge_messages(graph, edge_messages):
    if graph.num_edges() == 0:
        num_nodes = graph.num_nodes()
        return edge_messages.new_zeros((num_nodes, edge_messages.shape[-1]))

    with graph.local_scope():
        graph.edata['geo_m'] = edge_messages
        graph.update_all(fn.copy_e('geo_m', 'm'), fn.sum('m', 'geo_agg'))
        return graph.ndata['geo_agg']


def gated_graph_readout(graph, node_repr, gate_network):
    with graph.local_scope():
        gate = torch.sigmoid(gate_network(node_repr))
        graph.ndata['gated_h'] = gate * node_repr
        graph.ndata['h'] = node_repr
        pooled_sum = dgl.sum_nodes(graph, 'gated_h')
        pooled_max = dgl.max_nodes(graph, 'h')
    return pooled_sum, pooled_max


class LegacyGCPEncoder(nn.Module):
    def __init__(self, node_dim=32, hidden_dim=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2 + 4, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_layers)
        ])
        self.node_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])
        self.readout_gate = nn.Linear(hidden_dim, 1)
        self.readout_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, graph, node_feats, coords):
        if coords is None:
            raise KeyError("Missing 3D coordinates in graph.ndata['pos']")

        h = self.node_proj(node_feats.float())
        coords = coords.float()

        for edge_mlp, node_mlp in zip(self.edge_mlps, self.node_mlps):
            src, dst, rel_vec, direction, dist = get_edge_geometry(graph, coords)
            if graph.num_edges() == 0:
                agg = h.new_zeros(h.shape)
            else:
                edge_input = torch.cat([h[src], h[dst], dist, rel_vec], dim=-1)
                edge_msg = edge_mlp(edge_input)
                agg = aggregate_edge_messages(graph, edge_msg)
            h = h + node_mlp(torch.cat([h, agg], dim=-1))

        pooled_sum, pooled_max = gated_graph_readout(graph, h, self.readout_gate)
        return self.readout_proj(torch.cat([pooled_sum, pooled_max], dim=-1))


class GCPEncoder(nn.Module):
    """SE(3)-invariant graph encoder with geometry-complete local frames."""

    def __init__(
        self,
        node_dim=32,
        hidden_dim=256,
        vector_dim=None,
        num_layers=3,
        dropout=0.2,
        knn_k=8,
        frame_eps=1e-8,
        radial_dim=16,
    ):
        super().__init__()
        if knn_k < 0:
            raise ValueError("gcp_knn_k must be non-negative")
        if num_layers < 2:
            raise ValueError("gcp_num_layers must be at least 2")
        if frame_eps <= 0:
            raise ValueError("gcp_frame_eps must be positive")

        self.hidden_dim = hidden_dim
        self.vector_dim = vector_dim or max(8, hidden_dim // 16)
        self.knn_k = knn_k
        self.frame_eps = frame_eps
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.radial = nn.Sequential(
            nn.Linear(1, radial_dim),
            nn.SiLU(),
            nn.Linear(radial_dim, radial_dim),
        )
        self.layers = nn.ModuleList([
            GCPConv(hidden_dim, self.vector_dim, radial_dim, dropout)
            for _ in range(num_layers)
        ])
        readout_dim = hidden_dim + self.vector_dim
        self.vector_norm = VectorNorm(frame_eps)
        self.readout_gate = nn.Linear(readout_dim, 1)
        self.readout_proj = nn.Sequential(
            nn.Linear(readout_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, graph, node_feats, coords):
        validate_coordinates(graph, coords)
        coords = coords.float()
        scalars = self.node_proj(node_feats.float())
        vectors = scalars.new_zeros(
            (scalars.shape[0], self.vector_dim, 3)
        )

        centered = batch_center_coordinates(graph, coords)
        src, dst = build_3d_edges(graph, centered, self.knn_k)
        _, directions, distances, frames, frame_mask = edge_geometry(
            centered, src, dst, self.frame_eps
        )
        radial = self.radial(distances)

        for layer in self.layers:
            scalars, vectors = layer(
                scalars,
                vectors,
                src,
                dst,
                radial,
                directions,
                frames,
                frame_mask,
            )

        node_repr = torch.cat(
            [scalars, self.vector_norm(vectors)], dim=-1
        )
        pooled_sum, pooled_max = gated_graph_readout(
            graph, node_repr, self.readout_gate
        )
        return self.readout_proj(
            torch.cat([pooled_sum, pooled_max], dim=-1)
        )


def build_geometry_encoder(kind='legacy', **kwargs):
    if kind == 'gcp_complete':
        return GCPEncoder(**kwargs)
    if kind == 'legacy':
        legacy_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in {'node_dim', 'hidden_dim', 'dropout'}
        }
        return LegacyGCPEncoder(**legacy_kwargs)
    raise ValueError(
        "geometry_encoder must be 'gcp_complete' or 'legacy'"
    )
