import warnings
import os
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
    y_proba_arr = np.array(y_proba)
    y_actual_arr = np.array(y_actual)
    y_pred = (y_proba_arr >= threshold).astype(int)
    tn, fp, fn, tp, ba, tpr, tnr, f1, auc = evaluate_metrics(y_actual_arr, y_pred, y_proba_arr)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    return {
        'BA': ba,
        'TPR': tpr,
        'TNR': tnr,
        'F1': f1,
        'MCC': mcc,
        'AUC': auc
    }


def print_average_metrics(result_list, title):
    if not result_list:
        log_event(f"\n{title}: no valid runs.")
        return

    log_event(f"\n{'='*60}")
    log_event(title)
    log_event(f"{'='*60}")
    keys = ['BA', 'TPR', 'TNR', 'F1', 'MCC', 'AUC']
    for key in keys:
        value = np.mean([r[key] for r in result_list])
        log_event(f"  {key}: {value:.6f}")


def compute_class_weight_from_data(data):
    counter = data['label'].value_counts()
    tot = counter.sum()
    return [tot / (2 * i) for i in counter]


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


def build_model_and_loader(args, train_data, test_data, device):
    if args['MODEL'] == 'mmp':
        model = HyCliffFlowMMP(args).to(device)
        train_loader = MMPDataset(args, train_data, True)
        test_loader = MMPDataset(args, test_data, False)
    elif args['MODEL'] == 'sub':
        model = HyCliffFlowSUB(args).to(device)
        train_loader = SUBDataset(args, train_data, True)
        test_loader = SUBDataset(args, test_data, False)
    else:
        raise ValueError(f"Unknown model: {args['MODEL']}")
    return model, train_loader, test_loader


def build_test_loader(args, test_data):
    if args['MODEL'] == 'mmp':
        return MMPDataset(args, test_data, False)
    if args['MODEL'] == 'sub':
        return SUBDataset(args, test_data, False)
    raise ValueError(f"Unknown model: {args['MODEL']}")


def evaluate_with_current_model(args, model, test_data, class_weight):
    if test_data.empty:
        return None
    test_loader = build_test_loader(args, test_data)
    criterion = WeightedBCELoss(weights=class_weight)
    _, _, _, _, y_proba, _, _ = predict(args, model, test_loader, criterion, None, False)
    y_actual = get_actual_label(test_loader)
    return compute_metrics_at_threshold(y_proba, y_actual, threshold=0.5)


def run_fivefold(args, data, class_weight, device):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args['RANDOM_SEED'])
    fold_results = []
    val_size = 0.1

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

        fold_class_weight = compute_class_weight_from_data(train_data)
        model = HyCliffFlowMMP(args).to(device) if args['MODEL'] == 'mmp' else HyCliffFlowSUB(args).to(device)
        if args['MODEL'] == 'mmp':
            train_loader = MMPDataset(args, train_data, True)
            val_loader = MMPDataset(args, val_data, False)
            test_loader = MMPDataset(args, test_data, False)
        else:
            train_loader = SUBDataset(args, train_data, True)
            val_loader = SUBDataset(args, val_data, False)
            test_loader = SUBDataset(args, test_data, False)

        y_actual = get_actual_label(test_loader)
        train(args, model, train_loader, val_loader, fold_class_weight)

        model_save_path = './result/' + args['MODEL'] + '_' + args['TARGET_NAME'] + '.tar'
        if os.path.exists(model_save_path):
            model.load_state_dict(torch.load(model_save_path, map_location=device))
        model.eval()
        criterion = WeightedBCELoss(weights=fold_class_weight)
        _, _, _, _, y_proba, _, _ = predict(args, model, test_loader, criterion, None, False)

        metrics = compute_metrics_at_threshold(y_proba, y_actual, threshold=0.5)
        fold_results.append(metrics)
        log_event(f"{target_prefix(args)} Fold {fold}/5 | BA={metrics['BA']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f}")

    print_average_metrics(fold_results, "Average Results over 5 Folds")


def run_axv(args, data, class_weight, device):
    all_smiles = pd.concat([data['smiles1'], data['smiles2']]).unique()
    p = max(1, int(args['AXV_P']))
    repeats = max(1, int(args['AXV_REPEATS']))
    kept_count = max(1, int(np.ceil(len(all_smiles) / p)))
    model_save_path = './result/' + args['MODEL'] + '_' + args['TARGET_NAME'] + '.tar'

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

        val_data = compound_out_data if not compound_out_data.empty else both_out_data
        split_class_weight = compute_class_weight_from_data(train_data)
        model, train_loader, val_loader = build_model_and_loader(args, train_data, val_data, device)
        train(args, model, train_loader, val_loader, split_class_weight)

        if os.path.exists(model_save_path):
            model.load_state_dict(torch.load(model_save_path, map_location=device))
        model.eval()

        compound_metrics = evaluate_with_current_model(args, model, compound_out_data, split_class_weight)
        both_metrics = evaluate_with_current_model(args, model, both_out_data, split_class_weight)

        if compound_metrics is not None:
            compound_results.append(compound_metrics)
            log_event(f"  Compound-out | BA={compound_metrics['BA']:.3f} F1={compound_metrics['F1']:.3f} AUC={compound_metrics['AUC']:.3f}")
        if both_metrics is not None:
            both_results.append(both_metrics)
            log_event(f"  Both-out     | BA={both_metrics['BA']:.3f} F1={both_metrics['F1']:.3f} AUC={both_metrics['AUC']:.3f}")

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

    data = pd.read_csv('./data/' + target_name + '_mmps.csv')
    data['label'] = data['label'].astype(int)
    precompute_conformer_cache(args, data)
    label = data['label']
    counter = label.value_counts()
    tot = counter.sum()
    class_weight = [tot / (2 * i) for i in counter]

    if args['SPLIT_MODE'] == 'fivefold':
        run_fivefold(args, data, class_weight, device)
    elif args['SPLIT_MODE'] == 'axv':
        run_axv(args, data, class_weight, device)
    else:
        raise ValueError(f"Unsupported split mode: {args['SPLIT_MODE']}")

    args['TARGET_NAME'] = original_target

def main(args):
    """主函数，可以处理单个或多个目标数据集"""
    # 检查是否有多个目标需要处理
    if isinstance(args['TARGET_NAME'], list):
        for target_name in args['TARGET_NAME']:
            # 对每个目标重新设置随机种子，确保实验可重复性
            random_seed = args['RANDOM_SEED']
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed(random_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            np.random.seed(random_seed)
            random.seed(random_seed)
            
            process_single_target(args, target_name)
    else:
        # 处理单个目标
        process_single_target(args, args['TARGET_NAME'])

if __name__ == '__main__':
    args = Args().params
    
    # 每次运行默认处理三个目标数据集
    args['TARGET_NAME'] = ['thrombin', 'mu_opioid_receptor', 'melanocortin_receptor_4']
    
    main(args)
