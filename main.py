import warnings
import os
import gc
from collections import Counter
from args import Args
from utils.train import train
from utils.util import *
from utils.data_loader import *
from model.mmp import HyCliffFlowMMP
from model.sub import HyCliffFlowSUB
import torch
import numpy as np
import random
from sklearn.model_selection import StratifiedKFold, train_test_split
from utils.geometry import canonicalize_smiles, ensure_cached_conformer
from utils.optimization import load_checkpoint_model_state, metrics_at_threshold
from utils.flow_matching import transport_mode_from_args
warnings.filterwarnings("ignore")


STRUCTURE_COLUMNS_BY_MODEL = {
    "mmp": [
        ("molecule", "smiles1", "molregno1"),
        ("molecule", "smiles2", "molregno2"),
    ],
    "sub": [
        ("substituent", "substituent1", None),
        ("substituent", "substituent2", None),
    ],
}


def log_event(message):
    print(message, flush=True)


def target_prefix(args):
    return f"[{args['MODEL']}][{args['TARGET_NAME']}]"

def compute_metrics_at_threshold(y_proba, y_actual, threshold=0.5):
    result = metrics_at_threshold(y_actual, y_proba, threshold)
    result.pop('threshold', None)
    return result


def print_average_metrics(result_list, title):
    if not result_list:
        log_event(f"\n{title}: no valid runs.")
        return

    log_event(f"\n{'='*60}")
    log_event(title)
    log_event(f"{'='*60}")
    keys = ['BA', 'TPR', 'TNR', 'F1', 'MCC', 'AUC', 'PR_AUC']
    for key in keys:
        value = np.mean([r[key] for r in result_list])
        log_event(f"  {key}: {value:.6f}")


def compute_class_weight_from_data(data):
    counter = data['label'].value_counts()
    tot = counter.sum()
    return [tot / (2 * max(1, counter.get(label, 0))) for label in (0, 1)]


def collect_structure_records(args, data):
    unique_records = {}
    structure_columns = STRUCTURE_COLUMNS_BY_MODEL.get(args["MODEL"])
    if structure_columns is None:
        raise ValueError(f"Unsupported model for conformer preprocessing: {args['MODEL']}")

    for fragment_type, smiles_col, molregno_col in structure_columns:
        if smiles_col not in data.columns:
            continue
        molregno_series = data[molregno_col] if molregno_col is not None and molregno_col in data.columns else [None] * len(data)
        for smiles, molregno in zip(data[smiles_col], molregno_series):
            if pd.isna(smiles):
                continue
            smiles = str(smiles).strip()
            if not smiles:
                continue
            canonical_smiles = canonicalize_smiles(smiles)
            key = (fragment_type, canonical_smiles)
            if key not in unique_records:
                unique_records[key] = {
                    "fragment_type": fragment_type,
                    "smiles": smiles,
                    "canonical_smiles": canonical_smiles,
                    "molregno": None if pd.isna(molregno) else int(molregno),
                }
    return list(unique_records.values())


def precompute_conformer_cache(args, data):
    records = collect_structure_records(args, data)
    if not records:
        log_event(f"{target_prefix(args)} [3D] no structures found for conformer preprocessing")
        return

    fragment_counter = Counter(record["fragment_type"] for record in records)
    fragment_summary = ", ".join(
        f"{fragment_type}={fragment_counter[fragment_type]}"
        for fragment_type in sorted(fragment_counter)
    )
    log_event(
        f"{target_prefix(args)} [3D] preprocessing start | "
        f"version={args['CONFORMER_VERSION']} seed={args['CONFORMER_SEED']} "
        f"entries={len(records)} ({fragment_summary})"
    )
    success_count = 0
    failure_count = 0
    chirality_mode_counter = Counter()
    stereo_removed_success = 0
    optimize_counter = Counter()

    for idx, record in enumerate(records, start=1):
        cache_record = ensure_cached_conformer(
            record["smiles"],
            record["fragment_type"],
            args,
            molregno=record["molregno"],
            strict_failure=False,
        )
        if cache_record["success"]:
            success_count += 1
            chirality_mode_counter[cache_record.get("chirality_mode", "unknown")] += 1
            if cache_record.get("stereo_removed"):
                stereo_removed_success += 1
            optimize_counter[cache_record.get("optimize_method", "NONE")] += 1
        else:
            failure_count += 1
            log_event(
                f"{target_prefix(args)} [3D][{idx}/{len(records)}] "
                f"cached failure | type={record['fragment_type']} "
                f"molregno={record['molregno']} smiles={record['smiles']} "
                f"reason={cache_record['message']}"
            )

    chirality_summary = ", ".join(
        f"{name}={chirality_mode_counter[name]}"
        for name in sorted(chirality_mode_counter)
    ) or "none"
    optimize_summary = ", ".join(
        f"{name}={optimize_counter[name]}"
        for name in sorted(optimize_counter)
    ) or "none"
    log_event(
        f"{target_prefix(args)} [3D] preprocessing done | "
        f"success={success_count} failure={failure_count} "
        f"chirality_modes=({chirality_summary}) "
        f"stereo_removed_success={stereo_removed_success} "
        f"optimizers=({optimize_summary}) "
        f"cache_dir={args['CONFORMER_CACHE_DIR']}"
    )


def build_model(args, device):
    if args['MODEL'] == 'mmp':
        return HyCliffFlowMMP(args).to(device)
    if args['MODEL'] == 'sub':
        return HyCliffFlowSUB(args).to(device)
    raise ValueError(f"Unknown model: {args['MODEL']}")


def log_loader_summary(args, fold_label, split_name, summary):
    log_event(
        f"{target_prefix(args)} [{fold_label}][LOADER][{split_name}] "
        f"raw={summary['raw_samples']} dataset={summary['dataset_samples']} "
        f"batches={summary['batches']} batch_size={summary['batch_size']} "
        f"shuffle={summary['shuffle']} drop_last={summary['drop_last']} "
        f"workers={summary['num_workers']} seed={summary['seed']} "
        f"labels=(negative={summary['negative']},positive={summary['positive']})"
    )


def log_cache_stats(args, fold_label, event, graph_cache):
    stats = graph_cache.stats()
    fragment_summary = ",".join(
        f"{name}={count}" for name, count in stats['fragment_counts'].items()
    ) or "none"
    log_event(
        f"{target_prefix(args)} [{fold_label}][GRAPH-CACHE][{event}] "
        f"requests={stats['requests']} hits={stats['hits']} "
        f"misses={stats['misses']} unique={stats['unique_graphs']} "
        f"hit_rate={stats['hit_rate']:.2%} fragments=({fragment_summary})"
    )


def log_memory_event(args, fold_label, event):
    log_event(
        f"{target_prefix(args)} [{fold_label}][MEMORY][{event}] "
        f"{format_cuda_memory(args['DEVICE'])}"
    )


def build_logged_loader(args, data, graph_cache, is_train, seed, fold_label, split_name):
    loader, summary = create_data_loader(
        args,
        data,
        graph_cache,
        is_train=is_train,
        seed=seed,
        drop_last=False,
    )
    log_loader_summary(args, fold_label, split_name, summary)
    return loader


def cleanup_cuda(args, fold_label):
    gc.collect()
    parsed = torch.device(args['DEVICE'])
    if parsed.type == 'cuda' and torch.cuda.is_available():
        index = parsed.index if parsed.index is not None else torch.cuda.current_device()
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
        reset_cuda_peak_memory(args['DEVICE'])
    log_memory_event(args, fold_label, 'after_gc_empty_cache')


def evaluate_with_current_model(
    args,
    model,
    test_data,
    class_weight,
    graph_cache,
    threshold=0.5,
    fold=0,
    split_name='test',
    seed=0,
):
    if test_data.empty:
        return None
    fold_label = f"Repeat {fold}" if args['SPLIT_MODE'] == 'axv' else f"Fold {fold}"
    test_loader = build_logged_loader(
        args, test_data, graph_cache, False, seed, fold_label, split_name
    )
    y_actual = get_actual_label(test_loader)
    criterion = WeightedBCELoss(weights=class_weight).to(args['DEVICE'])
    with evaluation_context():
        _, _, _, _, y_proba, _, _, _ = predict(
            args,
            model,
            test_loader,
            criterion,
            None,
            False,
            phase=split_name,
            fold=fold,
        )
    log_memory_event(args, fold_label, f'{split_name}_complete')
    return compute_metrics_at_threshold(y_proba, y_actual, threshold=threshold)


def run_fivefold(args, data, class_weight, device, graph_cache):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args['RANDOM_SEED'])
    fold_results = []
    val_size = args.get('VALIDATION_FRACTION', 0.2)

    for fold, (train_val_idx, test_idx) in enumerate(skf.split(data, data['label']), start=1):
        train_val_data = data.iloc[train_val_idx].reset_index(drop=True)
        test_data = data.iloc[test_idx].reset_index(drop=True)

        try:
            train_data, val_data = train_test_split(
                train_val_data,
                test_size=val_size,
                random_state=args['RANDOM_SEED'] + fold,
                stratify=train_val_data['label']
            )
        except ValueError:
            # Fallback when a class has too few samples for stratified split.
            train_data, val_data = train_test_split(
                train_val_data,
                test_size=val_size,
                random_state=args['RANDOM_SEED'] + fold,
                stratify=None
            )

        train_data = train_data.reset_index(drop=True)
        val_data = val_data.reset_index(drop=True)

        if train_data.empty or val_data.empty or test_data.empty:
            log_event(f"{target_prefix(args)} Fold {fold}/5 skipped (empty split).")
            continue

        fold_label = f"Fold {fold}/5"
        fold_class_weight = compute_class_weight_from_data(train_data)
        model = train_loader = val_loader = test_loader = criterion = checkpoint = None
        try:
            model = build_model(args, device)
            log_memory_event(args, fold_label, 'model_created')
            seed_base = args['RANDOM_SEED'] + fold * 1000
            train_loader = build_logged_loader(
                args, train_data, graph_cache, True, seed_base + 1, fold_label, 'train'
            )
            val_loader = build_logged_loader(
                args, val_data, graph_cache, False, seed_base + 2, fold_label, 'validation'
            )
            test_loader = build_logged_loader(
                args, test_data, graph_cache, False, seed_base + 3, fold_label, 'test'
            )
            log_cache_stats(args, fold_label, 'loaders_created', graph_cache)
            log_memory_event(args, fold_label, 'loaders_created')

            y_actual = get_actual_label(test_loader)
            log_cache_stats(args, fold_label, 'test_labels_loaded', graph_cache)
            selection = train(
                args, model, train_loader, val_loader, fold_class_weight, fold=fold
            )
            checkpoint = torch.load(selection['path'], map_location='cpu')
            load_checkpoint_model_state(model, checkpoint, args)
            checkpoint = None
            model.eval()
            criterion = WeightedBCELoss(weights=fold_class_weight).to(device)
            with evaluation_context():
                _, _, _, _, y_proba, _, _, _ = predict(
                    args,
                    model,
                    test_loader,
                    criterion,
                    None,
                    False,
                    phase='test',
                    fold=fold,
                )
            log_memory_event(args, fold_label, 'test_complete')

            metrics = compute_metrics_at_threshold(
                y_proba, y_actual, threshold=selection['threshold']
            )
            fold_results.append(metrics)
            log_event(
                f"{target_prefix(args)} Fold {fold}/5 | BA={metrics['BA']:.3f} "
                f"F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f} PR-AUC={metrics['PR_AUC']:.3f}"
            )
            log_cache_stats(args, fold_label, 'fold_complete', graph_cache)
        finally:
            log_memory_event(args, fold_label, 'before_cleanup')
            checkpoint = criterion = test_loader = val_loader = train_loader = model = None
            cleanup_cuda(args, fold_label)

    print_average_metrics(fold_results, "Average Results over 5 Folds")


def run_axv(args, data, class_weight, device, graph_cache):
    all_smiles = pd.concat([data['smiles1'], data['smiles2']]).unique()
    p = max(1, int(args['AXV_P']))
    repeats = max(1, int(args['AXV_REPEATS']))
    kept_count = max(1, int(np.ceil(len(all_smiles) / p)))

    compound_results = []
    both_results = []

    for rep in range(repeats):
        rng = np.random.RandomState(args['RANDOM_SEED'] + rep)
        kept_pool = set(rng.choice(all_smiles, size=kept_count, replace=False).tolist())
        in_pool_1 = data['smiles1'].isin(kept_pool)
        in_pool_2 = data['smiles2'].isin(kept_pool)

        train_data = data[~in_pool_1 & ~in_pool_2]
        compound_out_data = data[in_pool_1 ^ in_pool_2]
        both_out_data = data[in_pool_1 & in_pool_2]

        log_event(f"\n{target_prefix(args)} AXV Repeat {rep + 1}/{repeats}")
        log_event(f"  Train: {len(train_data)} | Compound-out: {len(compound_out_data)} | Both-out: {len(both_out_data)}")

        if train_data.empty:
            log_event("  Skipped: empty train set.")
            continue
        if compound_out_data.empty and both_out_data.empty:
            log_event("  Skipped: both test sets are empty.")
            continue

        try:
            train_data, val_data = train_test_split(
                train_data, test_size=args.get('VALIDATION_FRACTION', 0.2),
                random_state=args['RANDOM_SEED'] + rep, stratify=train_data['label']
            )
        except ValueError:
            train_data, val_data = train_test_split(
                train_data, test_size=args.get('VALIDATION_FRACTION', 0.2),
                random_state=args['RANDOM_SEED'] + rep, stratify=None
            )
        repeat = rep + 1
        fold_label = f"Repeat {repeat}/{repeats}"
        split_class_weight = compute_class_weight_from_data(train_data)
        model = train_loader = val_loader = checkpoint = None
        try:
            model = build_model(args, device)
            log_memory_event(args, fold_label, 'model_created')
            seed_base = args['RANDOM_SEED'] + repeat * 1000
            train_loader = build_logged_loader(
                args, train_data, graph_cache, True, seed_base + 1, fold_label, 'train'
            )
            val_loader = build_logged_loader(
                args, val_data, graph_cache, False, seed_base + 2, fold_label, 'validation'
            )
            log_cache_stats(args, fold_label, 'loaders_created', graph_cache)
            selection = train(
                args, model, train_loader, val_loader, split_class_weight, fold=repeat
            )
            checkpoint = torch.load(selection['path'], map_location='cpu')
            load_checkpoint_model_state(model, checkpoint, args)
            checkpoint = None
            model.eval()

            compound_metrics = evaluate_with_current_model(
                args,
                model,
                compound_out_data,
                split_class_weight,
                graph_cache,
                selection['threshold'],
                fold=repeat,
                split_name='compound_out',
                seed=seed_base + 3,
            )
            both_metrics = evaluate_with_current_model(
                args,
                model,
                both_out_data,
                split_class_weight,
                graph_cache,
                selection['threshold'],
                fold=repeat,
                split_name='both_out',
                seed=seed_base + 4,
            )

            if compound_metrics is not None:
                compound_results.append(compound_metrics)
                log_event(f"  Compound-out | BA={compound_metrics['BA']:.3f} F1={compound_metrics['F1']:.3f} AUC={compound_metrics['AUC']:.3f} PR-AUC={compound_metrics['PR_AUC']:.3f}")
            if both_metrics is not None:
                both_results.append(both_metrics)
                log_event(f"  Both-out     | BA={both_metrics['BA']:.3f} F1={both_metrics['F1']:.3f} AUC={both_metrics['AUC']:.3f} PR-AUC={both_metrics['PR_AUC']:.3f}")
            log_cache_stats(args, fold_label, 'repeat_complete', graph_cache)
        finally:
            log_memory_event(args, fold_label, 'before_cleanup')
            checkpoint = val_loader = train_loader = model = None
            cleanup_cuda(args, fold_label)

    print_average_metrics(compound_results, f"AXV ({repeats} repeats) - Compound-out Average")
    print_average_metrics(both_results, f"AXV ({repeats} repeats) - Both-out Average")


def process_single_target(args, target_name):
    log_event(f"\n{'='*60}")
    log_event(
        f"Processing target: {target_name} | model={args['MODEL']} | "
        f"split={args['SPLIT_MODE']} | seed={args['RANDOM_SEED']}"
    )
    log_event(f"{'='*60}")

    original_target = args['TARGET_NAME']
    args['TARGET_NAME'] = target_name
    device = args['DEVICE']
    graph_cache = None
    try:
        data = pd.read_csv('./data/' + target_name + '_mmps.csv')
        data['label'] = data['label'].astype(int)
        if args.get('REPRESENTATION_MODE') != 'pure2d':
            precompute_conformer_cache(args, data)
        class_weight = compute_class_weight_from_data(data)
        graph_cache = MolecularGraphCache(args)
        fm_mode = transport_mode_from_args(args)
        log_event(
            f"{target_prefix(args)} [CONFIG] device={device} "
            f"representation={args.get('REPRESENTATION_MODE', 'fused')} "
            f"batch_size={args['BATCH_SIZE']} split={args['SPLIT_MODE']} "
            f"workers=0 train_shuffle=each_epoch_deterministic "
            f"geometry={args.get('GEOMETRY_ENCODER')} "
            f"gcp_layers={args.get('GCP_NUM_LAYERS')} knn_k={args.get('GCP_KNN_K')} "
            f"transport_mode={fm_mode} transport_condition={args.get('TRANSPORT_CONDITION', 'z2d')} "
            f"endpoint_scale_mode={args.get('ENDPOINT_SCALE_MODE', 'legacy')} "
            f"endpoint_alpha={args.get('ENDPOINT_ALPHA', 1.0)} "
            f"flow_t_eps={args.get('FLOW_T_EPS', 1e-4)} metric_eps={args.get('METRIC_EPS', 1e-6)} "
            f"curvature={args.get('HYPERBOLIC_CURVATURE', 1.0)} "
            f"noise_scale={args.get('HYPERBOLIC_NOISE_SCALE', 0.1)} "
            f"transport_lambda_max={args.get('FM_LAMDA', 0.0)} "
            f"aca_lambda={args.get('ACA_LAMDA', 0.0)} "
            f"aca_available=False loss_contract=convex_bce_transport_plus_aca "
            f"warmup_epochs={args.get('FM_WARMUP_EPOCHS', 0)} "
            f"ramp_epochs={args.get('FM_RAMP_EPOCHS', 0)} seed={args.get('RANDOM_SEED')}"
        )

        if args['SPLIT_MODE'] == 'fivefold':
            run_fivefold(args, data, class_weight, device, graph_cache)
        elif args['SPLIT_MODE'] == 'axv':
            run_axv(args, data, class_weight, device, graph_cache)
        else:
            raise ValueError(f"Unsupported split mode: {args['SPLIT_MODE']}")
    finally:
        if graph_cache is not None:
            log_cache_stats(args, 'Target', 'target_complete', graph_cache)
            graph_cache.clear()
        gc.collect()
        args['TARGET_NAME'] = original_target

def main(args):
    """主函数，可以处理单个或多个目标数据集"""
    # 检查是否有多个目标需要处理
    if isinstance(args['TARGET_NAME'], list):
        for target_name in args['TARGET_NAME']:
            # 对每个目标重新设置随机种子，确保实验可重复性
            random_seed = args['RANDOM_SEED']
            torch.manual_seed(random_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(random_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            np.random.seed(random_seed)
            random.seed(random_seed)
            
            process_single_target(args, target_name)
    else:
        # 处理单个目标
        random_seed = args['RANDOM_SEED']
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(random_seed)
        random.seed(random_seed)
        process_single_target(args, args['TARGET_NAME'])

if __name__ == '__main__':
    args = Args().params
    
    # 每次运行默认处理三个目标数据集
    args['TARGET_NAME'] = ['thrombin', 'mu_opioid_receptor', 'melanocortin_receptor_4']
    
    main(args)
