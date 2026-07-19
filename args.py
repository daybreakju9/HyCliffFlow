import argparse
import torch
import random

class Args(object):
    parser = argparse.ArgumentParser(description='Arguments for HyCliffFlow train/test')
    parser.add_argument('--model', default='mmp', choices=['mmp', 'sub'],
                        help='HyCliffFlow model variant')
    parser.add_argument('--target_name', default='thrombin', type=str, help='[\'thrombin\', \'mu_opioid_receptor\', \'melanocortin_receptor_4\']')
    parser.add_argument('--random_seed', type=int, default=random.randint(0, 1000000), help='Random seed for data split')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch Size')
    parser.add_argument('--early_stopping_patience', type=int, default=80, help='Early stopping patience')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='Weight decay')
    parser.add_argument('--drop_out', type=float, default=0.2, help='Dropout probability')
    parser.add_argument('--device', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument('--use_FM', action='store_true',
                    help='Use representation-space conditional flow matching loss')
    parser.add_argument('--use_HRCFM', action='store_true',
                    help='Use hyperbolic representation-space conditional flow matching loss')
    parser.add_argument('--use_abp', action='store_true',
                    help='Use Euclidean ablation of HRCFM without Poincare ball mappings')
    parser.add_argument('--FM_lamda', type=float, default=0.1,
                    help='Weight of flow matching loss')
    parser.add_argument('--split_mode', default='fivefold', type=str,
                    choices=['fivefold', 'axv'],
                    help='Data split mode: fivefold or axv')
    parser.add_argument('--axv_p', type=int, default=5,
                    help='AXV kept-out ratio denominator p (kept-out = 1/p)')
    parser.add_argument('--axv_repeats', type=int, default=10,
                    help='Number of AXV repeats')
    parser.add_argument('--conformer_seed', type=int, default=20260415,
                    help='Fixed RDKit conformer seed for cache generation')
    parser.add_argument('--conformer_version', default='rdkit_etkdg_v1', type=str,
                    help='Version tag for persistent 3D conformer cache')
    parser.add_argument('--conformer_cache_dir', default='./data/3d_cache', type=str,
                    help='Directory for persistent 3D conformer cache records')
    parser.add_argument('--rebuild_conformer_cache', action='store_true',
                    help='Regenerate 3D cache records even if they already exist')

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
        "USE_FM": parse.use_FM or parse.use_HRCFM or parse.use_abp,
        "USE_HRCFM": parse.use_HRCFM,
        "USE_ABP": parse.use_abp,
        "FM_LAMDA": parse.FM_lamda,
        "SPLIT_MODE": parse.split_mode,
        "AXV_P": parse.axv_p,
        "AXV_REPEATS": parse.axv_repeats,
        "CONFORMER_SEED": parse.conformer_seed,
        "CONFORMER_VERSION": parse.conformer_version,
        "CONFORMER_CACHE_DIR": parse.conformer_cache_dir,
        "REBUILD_CONFORMER_CACHE": parse.rebuild_conformer_cache,
    }
