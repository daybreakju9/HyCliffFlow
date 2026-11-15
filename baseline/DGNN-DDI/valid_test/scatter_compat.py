"""Use PyG's additive scatter when the optional torch_scatter wheel is unavailable."""
import importlib.util
import sys
import types

from torch_geometric.utils import scatter as pyg_scatter


def scatter_add(src, index, dim=0, dim_size=None, reduce="add"):
    if reduce != "add":
        raise ValueError("DGNN-DDI scatter compatibility only supports additive reduction")
    return pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce="sum")


def ensure_scatter_available():
    if importlib.util.find_spec("torch_scatter") is None and "torch_scatter" not in sys.modules:
        module = types.ModuleType("torch_scatter")
        module.scatter = scatter_add
        sys.modules["torch_scatter"] = module
