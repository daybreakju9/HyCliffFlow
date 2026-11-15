import torch


def _batch_num_nodes(graph):
    counts = graph.batch_num_nodes()
    if torch.is_tensor(counts):
        return [int(value) for value in counts.detach().cpu().tolist()]
    return [int(value) for value in counts]


def validate_coordinates(graph, coords):
    if coords is None:
        raise KeyError("Missing 3D coordinates in graph.ndata['pos']")
    if coords.dim() != 2 or coords.shape[1] != 3:
        raise ValueError("3D coordinates must have shape [num_nodes, 3]")
    if coords.shape[0] != graph.num_nodes():
        raise ValueError("Coordinate count must equal graph.num_nodes()")
    if not torch.isfinite(coords).all():
        raise ValueError("3D coordinates contain NaN or Inf")


def batch_center_coordinates(graph, coords):
    validate_coordinates(graph, coords)
    centered = []
    offset = 0
    for count in _batch_num_nodes(graph):
        local = coords[offset:offset + count]
        centered.append(local - local.mean(dim=0, keepdim=True))
        offset += count
    return torch.cat(centered, dim=0) if centered else coords.clone()


def build_3d_edges(graph, coords, k=8):
    validate_coordinates(graph, coords)
    if k < 0:
        raise ValueError("gcp_knn_k must be non-negative")

    bond_src, bond_dst = graph.edges(order='eid')
    src_parts = [bond_src.long()]
    dst_parts = [bond_dst.long()]
    offset = 0

    for count in _batch_num_nodes(graph):
        if count > 1 and k > 0:
            local = coords[offset:offset + count].detach()
            distances = torch.cdist(local, local)
            diagonal = torch.eye(count, device=coords.device, dtype=coords.dtype)
            distances = distances + diagonal * torch.finfo(coords.dtype).max
            neighbor_count = min(k, count - 1)
            neighbors = torch.topk(
                distances, k=neighbor_count, dim=1, largest=False
            ).indices

            # Each atom receives messages from its own nearest neighbours.
            local_dst = torch.arange(count, device=coords.device).view(-1, 1)
            local_dst = local_dst.expand_as(neighbors).reshape(-1) + offset
            local_src = neighbors.reshape(-1) + offset
            src_parts.append(local_src.long())
            dst_parts.append(local_dst.long())
        offset += count

    src = torch.cat(src_parts)
    dst = torch.cat(dst_parts)
    if src.numel() == 0:
        return src, dst

    keys = src * graph.num_nodes() + dst
    keys = torch.unique(keys, sorted=True)
    return keys // graph.num_nodes(), keys % graph.num_nodes()


def safe_normalize(vectors, eps=1e-8):
    norms = torch.norm(vectors, dim=-1, keepdim=True)
    return vectors / norms.clamp_min(eps), norms.squeeze(-1)


def build_local_frames(centered, src, dst, eps=1e-8):
    if src.numel() == 0:
        frames = centered.new_zeros((0, 3, 3))
        mask = torch.zeros(0, dtype=torch.bool, device=centered.device)
        return frames, mask

    edge_axis, edge_norm = safe_normalize(centered[dst] - centered[src], eps)
    normal_raw = torch.cross(centered[dst], centered[src], dim=-1)
    normal, normal_norm = safe_normalize(normal_raw, eps)
    valid = (edge_norm > eps) & (normal_norm > eps)

    # Use a non-collinear incoming neighbour as an equivariant fallback.
    for edge_id in torch.nonzero(~valid, as_tuple=False).view(-1).tolist():
        if edge_norm[edge_id] <= eps:
            continue
        anchor = dst[edge_id]
        candidates = src[dst == anchor]
        candidates = candidates[candidates != src[edge_id]]
        if candidates.numel() == 0:
            continue
        candidate_vectors = centered[anchor] - centered[candidates]
        cross_values = torch.cross(
            edge_axis[edge_id].expand_as(candidate_vectors),
            candidate_vectors,
            dim=-1,
        )
        scores = torch.norm(cross_values, dim=-1)
        best = torch.argmax(scores)
        if scores[best] > eps:
            normal[edge_id] = cross_values[best] / scores[best]
            valid[edge_id] = True

    normal = normal * valid.to(centered.dtype).unsqueeze(-1)
    third = torch.cross(edge_axis, normal, dim=-1)
    frames = torch.stack([edge_axis, normal, third], dim=-1)
    frames = frames * valid.to(centered.dtype).view(-1, 1, 1)
    return frames, valid


def edge_geometry(centered, src, dst, eps=1e-8):
    relative = centered[dst] - centered[src]
    direction, distance = safe_normalize(relative, eps)
    frames, frame_mask = build_local_frames(centered, src, dst, eps)
    return relative, direction, distance.unsqueeze(-1), frames, frame_mask
