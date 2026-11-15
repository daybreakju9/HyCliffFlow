from collections import Counter

import dgl
import torch
from torch.utils.data import DataLoader, Dataset

from utils.geometry import canonicalize_smiles
from utils.model_utils import create_graph


class MolecularGraphCache:
    """Per-target cache of immutable, CPU-resident molecular graphs."""

    def __init__(self, args):
        self.args = args
        self._graphs = {}
        self._requests = 0
        self._hits = 0
        self._fragment_counts = Counter()

    def get(self, smiles, fragment_type, load_3d=True):
        canonical_smiles = canonicalize_smiles(str(smiles))
        key = (
            canonical_smiles,
            fragment_type,
            bool(load_3d),
            self.args.get('CONFORMER_VERSION', 'unknown'),
            self.args.get('CONFORMER_SEED', None),
        )
        self._requests += 1
        if key in self._graphs:
            self._hits += 1
            return self._graphs[key]

        graph = create_graph(
            str(smiles),
            self.args,
            fragment_type=fragment_type,
            load_3d=load_3d,
        )
        self._graphs[key] = graph
        self._fragment_counts[fragment_type] += 1
        return graph

    def stats(self):
        misses = self._requests - self._hits
        hit_rate = self._hits / self._requests if self._requests else 0.0
        return {
            'requests': self._requests,
            'hits': self._hits,
            'misses': misses,
            'unique_graphs': len(self._graphs),
            'hit_rate': hit_rate,
            'fragment_counts': dict(sorted(self._fragment_counts.items())),
        }

    def clear(self):
        self._graphs.clear()
        self._fragment_counts.clear()


class MMPPairDataset(Dataset):
    """MMP records backed by a shared CPU graph cache."""

    def __init__(self, data, graph_cache, augment=False, pure2d=False):
        self.graph_cache = graph_cache
        self.augment = bool(augment)
        self.pure2d = bool(pure2d)
        self.records = [
            (str(row.smiles1), str(row.smiles2), int(row.label))
            for row in data[['smiles1', 'smiles2', 'label']].itertuples(index=False)
        ]

    @property
    def raw_length(self):
        return len(self.records)

    def __len__(self):
        multiplier = 2 if self.augment else 1
        return multiplier * self.raw_length

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        swap = self.augment and index >= self.raw_length
        record_index = index - self.raw_length if swap else index
        smiles1, smiles2, label = self.records[record_index]
        graph1 = self.graph_cache.get(smiles1, 'molecule', load_3d=not self.pure2d)
        graph2 = self.graph_cache.get(smiles2, 'molecule', load_3d=not self.pure2d)
        if swap:
            graph1, graph2 = graph2, graph1
        return graph1, graph2, label


class SUBPairDataset(Dataset):
    """Core/substituent records backed by a shared CPU graph cache."""

    def __init__(self, data, graph_cache, augment=False, pure2d=False, pure3d=False):
        self.graph_cache = graph_cache
        self.augment = bool(augment)
        self.pure2d = bool(pure2d)
        self.pure3d = bool(pure3d)
        self.records = [
            (str(row.core), str(row.substituent1), str(row.substituent2), int(row.label))
            for row in data[['core', 'substituent1', 'substituent2', 'label']].itertuples(index=False)
        ]

    @property
    def raw_length(self):
        return len(self.records)

    def __len__(self):
        multiplier = 2 if self.augment else 1
        return multiplier * self.raw_length

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        swap = self.augment and index >= self.raw_length
        record_index = index - self.raw_length if swap else index
        core, sub1, sub2, label = self.records[record_index]
        core_graph = None if self.pure3d else self.graph_cache.get(core, 'core', load_3d=False)
        sub1_graph = self.graph_cache.get(sub1, 'substituent', load_3d=not self.pure2d)
        sub2_graph = self.graph_cache.get(sub2, 'substituent', load_3d=not self.pure2d)
        if swap:
            sub1_graph, sub2_graph = sub2_graph, sub1_graph
        return core_graph, sub1_graph, sub2_graph, label


def collate_mmp(samples):
    graph1, graph2, labels = zip(*samples)
    return (
        dgl.batch(graph1),
        dgl.batch(graph2),
        torch.as_tensor(labels, dtype=torch.float32),
    )


def collate_sub(samples):
    core, sub1, sub2, labels = zip(*samples)
    return (
        None if core[0] is None else dgl.batch(core),
        dgl.batch(sub1),
        dgl.batch(sub2),
        torch.as_tensor(labels, dtype=torch.float32),
    )


def create_pair_dataset(args, data, graph_cache, is_train):
    if args['MODEL'] == 'mmp':
        return MMPPairDataset(
            data, graph_cache, augment=is_train,
            pure2d=args.get('REPRESENTATION_MODE') == 'pure2d',
        )
    if args['MODEL'] == 'sub':
        return SUBPairDataset(
            data, graph_cache, augment=is_train,
            pure2d=args.get('REPRESENTATION_MODE') == 'pure2d',
            pure3d=args.get('REPRESENTATION_MODE') == 'pure3d',
        )
    raise ValueError("Unknown model: {}".format(args['MODEL']))


def create_data_loader(args, data, graph_cache, is_train, seed, drop_last=False):
    dataset = create_pair_dataset(args, data, graph_cache, is_train)
    requested_shuffle = bool(is_train)
    effective_shuffle = requested_shuffle and len(dataset) > 0
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    collate_fn = collate_mmp if args['MODEL'] == 'mmp' else collate_sub
    loader = DataLoader(
        dataset,
        batch_size=args['BATCH_SIZE'],
        shuffle=effective_shuffle,
        drop_last=drop_last,
        num_workers=0,
        collate_fn=collate_fn,
        generator=generator,
    )

    labels = [record[-1] for record in dataset.records]
    label_counts = Counter(labels)
    augmentation_factor = 2 if is_train else 1
    summary = {
        'raw_samples': dataset.raw_length,
        'dataset_samples': len(dataset),
        'batches': len(loader),
        'batch_size': args['BATCH_SIZE'],
        'shuffle': effective_shuffle,
        'drop_last': bool(drop_last),
        'num_workers': 0,
        'negative': label_counts.get(0, 0) * augmentation_factor,
        'positive': label_counts.get(1, 0) * augmentation_factor,
        'seed': int(seed),
    }
    return loader, summary
