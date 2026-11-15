"""Inference-only evaluation of source fivefold checkpoints on external targets."""
import argparse
import importlib.util
import json
import random
from pathlib import Path

from utils.external_eval import METRICS, TARGETS, classification_metrics, make_plan, read_pairs, sha256, summarize, write_csv

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['acgcn-mmp', 'acgcn-sub'])
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--source_target', default='thrombin', choices=TARGETS)
    parser.add_argument('--test_targets', nargs='+', default=['mu_opioid_receptor', 'melanocortin_receptor_4'], choices=TARGETS)
    parser.add_argument('--checkpoint_root', type=Path, default=ROOT / 'result')
    parser.add_argument('--output_root', type=Path, default=ROOT / 'result' / 'external_test')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--drop_out', type=float, default=0.2)
    parser.add_argument('--validate_only', action='store_true', help='Validate inputs without importing Torch/DGL or running inference')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch_size must be positive')
    return args


def infer_probabilities(model, rows, model_name, device, batch_size, graph_cache, create_graph, dgl, torch):
    """Keep original CSV order, including a final batch smaller than batch_size."""
    columns = ('smiles1', 'smiles2') if model_name == 'acgcn-mmp' else ('core', 'substituent1', 'substituent2')
    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            inputs = []
            for column in columns:
                graphs = []
                for row in batch_rows:
                    smiles = row[column]
                    if smiles not in graph_cache:
                        graph_cache[smiles] = create_graph(smiles, 'cpu')
                    graphs.append(graph_cache[smiles])
                inputs.append(dgl.batch(graphs).to(device))
            outputs, _, _ = model(*inputs)
            probabilities.extend(outputs.detach().cpu().reshape(-1).tolist())
    if len(probabilities) != len(rows):
        raise ValueError('Inference did not return one probability for every external row')
    return probabilities


def run_evaluation(args, plan, model_class, create_graph, dgl, torch):
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError('Requested {} but only {} CUDA devices are available'.format(device, torch.cuda.device_count()))
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.random_seed)
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output_dir = args.output_root / args.model / ('seed_' + str(args.random_seed))
    output_dir.mkdir(parents=True, exist_ok=True)
    plan.update(device=str(device), batch_size=args.batch_size, dropout=args.drop_out,
                torch_version=torch.__version__, dgl_version=getattr(dgl, '__version__', 'unknown'))
    model = model_class({'DROP_OUT': args.drop_out}).to(device)
    for dataset in plan['external_datasets']:
        rows = read_pairs(dataset['path'])
        graph_cache = {}
        target_dir = output_dir / (args.source_target + '_to_' + dataset['target'])
        target_dir.mkdir(parents=True, exist_ok=True)
        fold_results = []
        for checkpoint in plan['checkpoints']:
            # These are repository-produced state_dict files; strict loading prevents architecture drift.
            state = torch.load(checkpoint['path'], map_location=device)
            model.load_state_dict(state, strict=True)
            del state
            probabilities = infer_probabilities(model, rows, args.model, device, args.batch_size,
                                                 graph_cache, create_graph, dgl, torch)
            metrics = classification_metrics([row['label'] for row in rows], probabilities)
            fold = checkpoint['fold']
            fold_results.append(dict(source_fold=fold, n_samples=len(rows), **metrics))
            predictions = [dict(row_id=i, molregno1=row['molregno1'], molregno2=row['molregno2'],
                                label=row['label'], probability=probability,
                                prediction=int(probability >= plan['threshold']))
                           for i, (row, probability) in enumerate(zip(rows, probabilities))]
            write_csv(target_dir / ('predictions_fold_' + str(fold) + '.csv'), predictions)
            write_csv(target_dir / 'fold_metrics.csv', fold_results)
            print('{} | {} -> {} | source fold {}/5 | n={} | BA={:.6f} F1={:.6f} MCC={:.6f} AUC={:.6f}'.format(
                args.model, args.source_target, dataset['target'], fold, len(rows),
                metrics['BA'], metrics['F1'], metrics['MCC'], metrics['AUC']), flush=True)
        summary = dict(source_target=args.source_target, test_target=dataset['target'],
                       model=args.model, seed=args.random_seed, threshold=plan['threshold'],
                       n_samples=len(rows), **summarize(fold_results))
        write_csv(target_dir / 'summary.csv', [summary])
        for metric in METRICS:
            print('  {}: {:.6f} +/- {:.6f}'.format(metric, summary[metric + '_mean'], summary[metric + '_sd']))
        del graph_cache
    for checkpoint in plan['checkpoints']:
        if sha256(checkpoint['path']) != checkpoint['sha256']:
            raise RuntimeError('Source checkpoint changed during evaluation')
    plan['complete'] = True
    (output_dir / 'evaluation_manifest.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print('Inference complete; source checkpoint hashes unchanged. Results: ' + str(output_dir))


def main():
    args = parse_args()
    plan = make_plan(ROOT, args.checkpoint_root, args.model, args.random_seed, args.source_target, args.test_targets)
    print(json.dumps(plan, indent=2), flush=True)
    if args.validate_only:
        print('Preflight passed; no inference or training performed.')
        return
    missing = [name for name in ('torch', 'dgl', 'dgllife', 'rdkit') if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit('Missing runtime dependencies: {}. Run in the original ACGCN training environment.'.format(', '.join(missing)))
    import torch
    import dgl
    from utils.model_utils import create_graph
    if args.model == 'acgcn-mmp':
        from model.acgcn_mmp import ACGCN_MMP as model_class
    else:
        from model.acgcn_sub import ACGCN_SUB as model_class
    run_evaluation(args, plan, model_class, create_graph, dgl, torch)


if __name__ == '__main__':
    main()
