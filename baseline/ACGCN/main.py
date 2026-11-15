import warnings
import os
from args import Args
from utils.train import train
from utils.util import *
from utils.data_loader import *
from utils.saved_splits import load_saved_folds
from model.acgcn_mmp import ACGCN_MMP
from model.acgcn_sub import ACGCN_SUB
import torch
import numpy as np
import random
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")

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
        print(f"\n{title}: no valid runs.")
        return

    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    keys = ['BA', 'TPR', 'TNR', 'F1', 'MCC', 'AUC']
    for key in keys:
        value = np.mean([r[key] for r in result_list])
        print(f"  {key}: {value:.6f}")


def compute_class_weight_from_data(data):
    counter = data['label'].value_counts().reindex([0, 1], fill_value=0)
    if (counter == 0).any():
        raise ValueError('Training split must contain both classes')
    tot = counter.sum()
    return [tot / (2 * i) for i in counter]


def build_model_and_loader(args, train_data, test_data, device):
    if args['MODEL'] == 'acgcn-mmp':
        model = ACGCN_MMP(args).to(device)
        train_loader = ACGCN_MMP_Dataset(args, train_data, True)
        test_loader = ACGCN_MMP_Dataset(args, test_data, False)
    elif args['MODEL'] == 'acgcn-sub':
        model = ACGCN_SUB(args).to(device)
        train_loader = ACGCN_SUB_Dataset(args, train_data, True)
        test_loader = ACGCN_SUB_Dataset(args, test_data, False)
    else:
        raise ValueError(f"Unknown model: {args['MODEL']}")
    return model, train_loader, test_loader


def build_test_loader(args, test_data):
    if args['MODEL'] == 'acgcn-mmp':
        return ACGCN_MMP_Dataset(args, test_data, False)
    if args['MODEL'] == 'acgcn-sub':
        return ACGCN_SUB_Dataset(args, test_data, False)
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

    saved_folds = None
    if args.get('SPLIT_DIR'):
        saved_folds = load_saved_folds(args['SPLIT_DIR'], args['TARGET_NAME'], args['RANDOM_SEED'],
                                       './data/' + args['TARGET_NAME'] + '_mmps.csv')
        print('Using saved splits: ' + args['SPLIT_DIR'])
    output_dir = os.path.join(args.get('RESULT_DIR', './result'), args['MODEL'],
                              'seed_' + str(args['RANDOM_SEED']), args['TARGET_NAME'])
    os.makedirs(output_dir, exist_ok=True)
    fold_indices = ((fold, None, None) for fold in saved_folds) if saved_folds else (
        (fold, train_val_idx, test_idx)
        for fold, (train_val_idx, test_idx) in enumerate(skf.split(data, data['label']), start=1))

    for fold, train_val_idx, test_idx in fold_indices:
        if saved_folds:
            parts = saved_folds[fold]
            train_data = data.iloc[parts['train']].reset_index(drop=True)
            val_data = data.iloc[parts['val']].reset_index(drop=True)
            test_data = data.iloc[parts['test']].reset_index(drop=True)
        else:
            train_data, val_data, test_data = make_random_fold(args, data, fold, train_val_idx, test_idx, val_size)

        print(f'Fold {fold}/5 | Train={len(train_data)} Val={len(val_data)} Test={len(test_data)} | Device={device}')
        args['CHECKPOINT_PATH'] = os.path.join(output_dir, f'fold_{fold}.tar')

        if train_data.empty or val_data.empty or test_data.empty:
            print(f"Fold {fold}/5 skipped (empty split).")
            continue

        fold_class_weight = compute_class_weight_from_data(train_data)
        model = ACGCN_MMP(args).to(device) if args['MODEL'] == 'acgcn-mmp' else ACGCN_SUB(args).to(device)
        if args['MODEL'] == 'acgcn-mmp':
            train_loader = ACGCN_MMP_Dataset(args, train_data, True)
            val_loader = ACGCN_MMP_Dataset(args, val_data, False)
            test_loader = ACGCN_MMP_Dataset(args, test_data, False)
        else:
            train_loader = ACGCN_SUB_Dataset(args, train_data, True)
            val_loader = ACGCN_SUB_Dataset(args, val_data, False)
            test_loader = ACGCN_SUB_Dataset(args, test_data, False)

        y_actual = get_actual_label(test_loader)
        train(args, model, train_loader, val_loader, fold_class_weight)

        model.load_state_dict(torch.load(args['CHECKPOINT_PATH'], map_location=device))
        model.eval()
        criterion = WeightedBCELoss(weights=fold_class_weight)
        with torch.no_grad():
            _, _, _, _, y_proba, _, _ = predict(args, model, test_loader, criterion, None, False)

        metrics = compute_metrics_at_threshold(y_proba, y_actual, threshold=0.5)
        fold_results.append(dict(fold=fold, **metrics))
        pd.DataFrame(fold_results).to_csv(os.path.join(output_dir, 'fold_metrics.csv'), index=False)
        print(f"Fold {fold}/5 | BA={metrics['BA']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f}")

    args.pop('CHECKPOINT_PATH', None)
    print_average_metrics(fold_results, "Average Results over 5 Folds")


def make_random_fold(args, data, fold, train_val_idx, test_idx, val_size):
    train_val_data = data.iloc[train_val_idx].reset_index(drop=True)
    test_data = data.iloc[test_idx].reset_index(drop=True)
    try:
        train_data, val_data = train_test_split(
            train_val_data, test_size=val_size,
            random_state=args['RANDOM_SEED'] + fold, stratify=train_val_data['label'])
    except ValueError:
        # Fallback when a class has too few samples for stratified split.
        train_data, val_data = train_test_split(
            train_val_data, test_size=val_size,
            random_state=args['RANDOM_SEED'] + fold, stratify=None)
    return train_data.reset_index(drop=True), val_data.reset_index(drop=True), test_data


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

        print(f"\nAXV Repeat {rep + 1}/{repeats}")
        print(f"  Train: {len(train_data)} | Compound-out: {len(compound_out_data)} | Both-out: {len(both_out_data)}")

        if train_data.empty:
            print("  Skipped: empty train set.")
            continue
        if compound_out_data.empty and both_out_data.empty:
            print("  Skipped: both test sets are empty.")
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
            print(f"  Compound-out | BA={compound_metrics['BA']:.3f} F1={compound_metrics['F1']:.3f} AUC={compound_metrics['AUC']:.3f}")
        if both_metrics is not None:
            both_results.append(both_metrics)
            print(f"  Both-out     | BA={both_metrics['BA']:.3f} F1={both_metrics['F1']:.3f} AUC={both_metrics['AUC']:.3f}")

    print_average_metrics(compound_results, f"AXV ({repeats} repeats) - Compound-out Average")
    print_average_metrics(both_results, f"AXV ({repeats} repeats) - Both-out Average")


def process_single_target(args, target_name):
    print(f"\n{'='*60}")
    print(f"Processing target: {target_name} | Split mode: {args['SPLIT_MODE']}")
    print(f"{'='*60}")

    original_target = args['TARGET_NAME']
    args['TARGET_NAME'] = target_name
    device = args['DEVICE']

    data = pd.read_csv('./data/' + target_name + '_mmps.csv')
    data['label'] = data['label'].astype(int)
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
    if args.get('SPLIT_DIR') and args['SPLIT_MODE'] != 'fivefold':
        raise ValueError('--split_dir requires --split_mode fivefold')
    device = torch.device(args['DEVICE'])
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"Requested {device}, but only {torch.cuda.device_count()} CUDA devices are available")
        torch.cuda.set_device(device)
    if args['TARGET_NAME'] == 'all':
        args['TARGET_NAME'] = ['thrombin', 'mu_opioid_receptor', 'melanocortin_receptor_4']
    random_seed = args['RANDOM_SEED']
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)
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

    main(args)
