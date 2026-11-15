import argparse
import torch
import random

class Args(object):
    parser = argparse.ArgumentParser(description='Arguments for ACGCN train/test')
    parser.add_argument('--model', default='acgcn-mmp', type=str, help='[\'acgcn-mmp\', \'acgcn-sub\']')
    parser.add_argument('--target_name', default='all', type=str, choices=['all', 'thrombin', 'mu_opioid_receptor', 'melanocortin_receptor_4'], help='Target dataset; all runs the three datasets sequentially')
    parser.add_argument('--random_seed', type=int, default=random.randint(0, 1000000), help='Random seed for data split')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch Size')
    parser.add_argument('--early_stopping_patience', type=int, default=80, help='Early stopping patience')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='Weight decay')
    parser.add_argument('--drop_out', type=float, default=0.2, help='Dropout probability')
    parser.add_argument('--device', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument('--use_aca', action='store_true',
                    help='Use ACA-informed loss (classification)')
    parser.add_argument('--aca_alpha', type=float, default=0.5,
                    help='Weight of ACA loss')
    parser.add_argument('--split_mode', default='fivefold', type=str,
                    choices=['fivefold', 'axv'],
                    help='Data split mode: fivefold or axv')
    parser.add_argument('--split_dir', type=str, default=None,
                    help='Saved fivefold directory, e.g. splits/seed_42; requires matching --random_seed')
    parser.add_argument('--result_dir', type=str, default='./result',
                    help='Directory for checkpoints and fold metrics')
    parser.add_argument('--axv_p', type=int, default=5,
                    help='AXV kept-out ratio denominator p (kept-out = 1/p)')
    parser.add_argument('--axv_repeats', type=int, default=10,
                    help='Number of AXV repeats')

    parse = parser.parse_args()

    params = {
        "MODEL": parse.model,
        "TARGET_NAME": parse.target_name,
        "RANDOM_SEED": parse.random_seed,
        "BATCH_SIZE": parse.batch_size,
        "EARLY_STOPPING_PATIENCE": parse.early_stopping_patience,
        "WEIGHT_DECAY": parse.weight_decay,
        "DROP_OUT": parse.drop_out,
        "DEVICE": parse.device,
        "USE_ACA": parse.use_aca,
        "ACA_ALPHA": parse.aca_alpha,
        "SPLIT_MODE": parse.split_mode,
        "SPLIT_DIR": parse.split_dir,
        "RESULT_DIR": parse.result_dir,
        "AXV_P": parse.axv_p,
        "AXV_REPEATS": parse.axv_repeats,
    }

