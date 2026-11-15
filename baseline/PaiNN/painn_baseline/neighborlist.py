"""Non-periodic radius-neighbor construction for cached molecular conformers."""


def radius_graph(positions, cutoff):
    """Build a directed radius graph with SchNetPack's ``R_j - R_i`` vectors."""
    import torch

    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [num_atoms, 3]")
    if positions.shape[0] == 0:
        raise ValueError("cannot build a radius graph for a zero-atom molecule")
    if float(cutoff) <= 0.0:
        raise ValueError("cutoff must be positive")

    distances = torch.cdist(positions, positions, p=2)
    mask = distances < float(cutoff)
    mask.fill_diagonal_(False)
    idx_i, idx_j = torch.nonzero(mask, as_tuple=True)
    idx_i = idx_i.to(dtype=torch.long).contiguous()
    idx_j = idx_j.to(dtype=torch.long).contiguous()
    relative = (positions[idx_j] - positions[idx_i]).contiguous()
    return idx_i, idx_j, relative

