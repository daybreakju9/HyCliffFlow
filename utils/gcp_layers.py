import torch
import torch.nn as nn


class VectorLinear(nn.Module):
    """Linear channel mixing that leaves the Cartesian axis untouched."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, vectors):
        return torch.einsum('oi,nic->noc', self.weight, vectors)


class VectorNorm(nn.Module):
    """Rotation-invariant norm for each vector channel."""

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, vectors):
        squared_norm = torch.sum(vectors * vectors, dim=-1)
        return torch.sqrt(squared_norm.clamp_min(self.eps * self.eps))


class GCP(nn.Module):
    """Invariant scalar update plus scalar-gated equivariant vector update."""

    def __init__(self, scalar_in, vector_in, scalar_out, vector_out, dropout=0.0):
        super().__init__()
        hidden_vectors = max(vector_in, vector_out)
        self.vector_hidden = VectorLinear(vector_in, hidden_vectors)
        self.vector_out = VectorLinear(hidden_vectors, vector_out)
        self.vector_norm = VectorNorm()
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_in + hidden_vectors, scalar_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(scalar_out, scalar_out),
        )
        self.vector_gate = nn.Linear(scalar_out, vector_out)

    def forward(self, scalars, vectors):
        hidden_vectors = self.vector_hidden(vectors)
        scalar_input = torch.cat(
            [scalars, self.vector_norm(hidden_vectors)], dim=-1
        )
        scalar_output = self.scalar_mlp(scalar_input)
        vector_output = self.vector_out(hidden_vectors)
        gate = torch.sigmoid(self.vector_gate(scalar_output)).unsqueeze(-1)
        return scalar_output, gate * vector_output


class GCPConv(nn.Module):
    """Geometry-complete message passing over scalar/vector node states."""

    def __init__(self, scalar_dim, vector_dim, radial_dim, dropout=0.0):
        super().__init__()
        projection_dim = vector_dim * 3
        edge_scalar_in = scalar_dim * 2 + projection_dim * 2 + radial_dim + 1
        edge_vector_in = vector_dim * 2 + 1
        self.source_projection = VectorLinear(vector_dim, vector_dim)
        self.target_projection = VectorLinear(vector_dim, vector_dim)
        self.message = GCP(
            edge_scalar_in,
            edge_vector_in,
            scalar_dim,
            vector_dim,
            dropout,
        )
        self.update = GCP(
            scalar_dim * 2,
            vector_dim * 2,
            scalar_dim,
            vector_dim,
            dropout,
        )
        self.scalar_norm = nn.LayerNorm(scalar_dim)

    @staticmethod
    def _frame_projection(vectors, frames, frame_mask):
        projected = torch.einsum('evc,ecf->evf', vectors, frames)
        return projected * frame_mask.to(vectors.dtype).view(-1, 1, 1)

    def forward(
        self,
        scalars,
        vectors,
        src,
        dst,
        radial,
        directions,
        frames,
        frame_mask,
    ):
        if src.numel() == 0:
            return scalars, vectors

        source_vectors = self.source_projection(vectors[src])
        target_vectors = self.target_projection(vectors[dst])
        source_local = self._frame_projection(
            source_vectors, frames, frame_mask
        )
        target_local = self._frame_projection(
            target_vectors, frames, frame_mask
        )
        edge_scalars = torch.cat(
            [
                scalars[src],
                scalars[dst],
                source_local.reshape(src.numel(), -1),
                target_local.reshape(src.numel(), -1),
                radial,
                frame_mask.to(scalars.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        edge_vectors = torch.cat(
            [vectors[src], vectors[dst], directions.unsqueeze(1)], dim=1
        )
        message_s, message_v = self.message(edge_scalars, edge_vectors)

        aggregate_s = scalars.new_zeros(scalars.shape)
        aggregate_v = vectors.new_zeros(vectors.shape)
        aggregate_s.index_add_(0, dst, message_s)
        aggregate_v.index_add_(0, dst, message_v)

        delta_s, delta_v = self.update(
            torch.cat([scalars, aggregate_s], dim=-1),
            torch.cat([vectors, aggregate_v], dim=1),
        )
        return self.scalar_norm(scalars + delta_s), vectors + delta_v
