import argparse
import random

import torch


TRANSPORT_MODES = ("none", "residual", "rcfm", "abp")
TRANSPORT_CONDITIONS = ("z2d", "none", "shuffled_z2d")
ENDPOINT_SCALE_MODES = ("legacy", "dim_normalized")


def build_parser():
    parser = argparse.ArgumentParser(description='Arguments for HyCliffFlow train/test')
    parser.add_argument('--model', default='mmp', choices=['mmp', 'sub'],
                        help='HyCliffFlow model variant')
    parser.add_argument('--representation-mode', choices=['fused', 'pure2d', 'pure3d'],
                        default='fused', help='Classifier representation ablation')
    parser.add_argument('--target_name', default='thrombin', type=str, help='[\'thrombin\', \'mu_opioid_receptor\', \'melanocortin_receptor_4\']')
    parser.add_argument('--random_seed', type=int, default=random.randint(0, 1000000), help='Random seed for data split')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch Size')
    parser.add_argument('--early_stopping_patience', type=int, default=25, help='Early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--lr_patience', type=int, default=8)
    parser.add_argument('--lr_factor', type=float, default=0.5)
    parser.add_argument('--min_learning_rate', type=float, default=1e-5)
    parser.add_argument('--gradient_clip_norm', type=float, default=5.0)
    parser.add_argument('--validation_fraction', type=float, default=0.2)
    parser.add_argument('--threshold_objective', choices=['BA', 'F1', 'MCC'], default='BA')
    parser.add_argument('--FM_warmup_epochs', type=int, default=5)
    parser.add_argument('--FM_ramp_epochs', type=int, default=20)
    parser.add_argument('--experiment_name', type=str, default='optimized')
    parser.add_argument('--result_dir', type=str, default='./result')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='Weight decay')
    parser.add_argument('--drop_out', type=float, default=0.2, help='Dropout probability')
    parser.add_argument('--device', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument('--transport-mode', choices=TRANSPORT_MODES, default='none')
    parser.add_argument('--transport-condition', choices=TRANSPORT_CONDITIONS, default='z2d')
    parser.add_argument('--endpoint-scale-mode', choices=ENDPOINT_SCALE_MODES, default='legacy')
    parser.add_argument('--endpoint-alpha', type=float, default=1.0)
    parser.add_argument('--flow-t-eps', type=float, default=1e-4)
    parser.add_argument('--metric-eps', type=float, default=1e-6)
    parser.add_argument('--hyperbolic-curvature', type=float, default=1.0)
    parser.add_argument('--hyperbolic-noise-scale', type=float, default=0.1)
    parser.add_argument('--hyperbolic-clip-norm', type=float, default=5.0)
    parser.add_argument('--FM_lamda', type=float, default=0.0,
                        help='BCE/transport mixing weight in [0, 1]')
    parser.add_argument('--ACA_lamda', type=float, default=0.0,
                        help='Reserved non-negative weight for future ACA loss')

    parser.add_argument('--split_mode', default='fivefold', type=str,
                        choices=['fivefold', 'axv'],
                        help='Data split mode: fivefold or axv')
    parser.add_argument('--export_splits', action='store_true',
                        help='Export the exact fivefold train/validation/test manifest')
    parser.add_argument('--split_output_dir', default='./splits', type=str,
                        help='Root directory for exported split manifests')
    parser.add_argument('--axv_p', type=int, default=5,
                        help='AXV kept-out ratio denominator p (kept-out = 1/p)')
    parser.add_argument('--axv_repeats', type=int, default=10,
                        help='Number of AXV repeats')
    parser.add_argument('--geometry_encoder', choices=['gcp_complete', 'legacy'],
                        default='legacy', help='3D geometry encoder (default: two-layer legacy residual encoder)')
    parser.add_argument('--gcp_knn_k', type=int, default=8,
                        help='Number of per-atom geometric nearest neighbors')
    parser.add_argument('--gcp_num_layers', type=int, default=3,
                        help='Number of geometry-complete message passing layers')
    parser.add_argument('--gcp_frame_eps', type=float, default=1e-8,
                        help='Degenerate local-frame threshold')
    parser.add_argument('--conformer_seed', type=int, default=20260415,
                        help='Fixed RDKit conformer seed for cache generation')
    parser.add_argument('--conformer_version', default='rdkit_etkdg_v1', type=str,
                        help='Version tag for persistent 3D conformer cache')
    parser.add_argument('--conformer_cache_dir', default='./data/3d_cache', type=str,
                        help='Directory for persistent 3D conformer cache records')
    parser.add_argument('--rebuild_conformer_cache', action='store_true',
                        help='Regenerate 3D cache records even if they already exist')
    return parser


def _validate_transport_values(parsed):
    positive_values = {
        'endpoint_alpha': parsed.endpoint_alpha,
        'flow_t_eps': parsed.flow_t_eps,
        'metric_eps': parsed.metric_eps,
        'hyperbolic_curvature': parsed.hyperbolic_curvature,
        'hyperbolic_noise_scale': parsed.hyperbolic_noise_scale,
        'hyperbolic_clip_norm': parsed.hyperbolic_clip_norm,
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        raise ValueError('transport values must be positive: {}'.format(', '.join(invalid)))
    if parsed.flow_t_eps >= 1:
        raise ValueError('flow_t_eps must be smaller than 1')
    if not 0.0 <= parsed.FM_lamda <= 1.0:
        raise ValueError('FM_LAMDA must be between 0 and 1')
    if parsed.ACA_lamda < 0.0:
        raise ValueError('ACA_LAMDA must be non-negative')


def namespace_to_params(parse):
    _validate_transport_values(parse)
    transport_mode = parse.transport_mode
    if parse.representation_mode in ('pure2d', 'pure3d'):
        if transport_mode != 'none' or parse.FM_lamda != 0.0:
            raise ValueError('{} requires --transport-mode none and --FM_lamda 0'.format(parse.representation_mode))
    return {
        "MODEL": parse.model,
        "REPRESENTATION_MODE": parse.representation_mode,
        "TARGET_NAME": parse.target_name,
        "RANDOM_SEED": parse.random_seed,
        "BATCH_SIZE": parse.batch_size,
        "EARLY_STOPPING_PATIENCE": parse.early_stopping_patience,
        "LEARNING_RATE": parse.learning_rate,
        "LR_PATIENCE": parse.lr_patience,
        "LR_FACTOR": parse.lr_factor,
        "MIN_LEARNING_RATE": parse.min_learning_rate,
        "GRADIENT_CLIP_NORM": parse.gradient_clip_norm,
        "VALIDATION_FRACTION": parse.validation_fraction,
        "THRESHOLD_OBJECTIVE": parse.threshold_objective,
        "FM_WARMUP_EPOCHS": parse.FM_warmup_epochs,
        "FM_RAMP_EPOCHS": parse.FM_ramp_epochs,
        "EXPERIMENT_NAME": parse.experiment_name,
        "RESULT_DIR": parse.result_dir,
        "WEIGHT_DECAY": parse.weight_decay,
        "DROP_OUT": parse.drop_out,
        "DEVICE": parse.device,
        "TRANSPORT_MODE": transport_mode,
        "TRANSPORT_CONDITION": 'none' if parse.representation_mode != 'fused' else parse.transport_condition,
        "ENDPOINT_SCALE_MODE": parse.endpoint_scale_mode,
        "ENDPOINT_ALPHA": parse.endpoint_alpha,
        "FLOW_T_EPS": parse.flow_t_eps,
        "METRIC_EPS": parse.metric_eps,
        "HYPERBOLIC_CURVATURE": parse.hyperbolic_curvature,
        "HYPERBOLIC_NOISE_SCALE": parse.hyperbolic_noise_scale,
        "HYPERBOLIC_CLIP_NORM": parse.hyperbolic_clip_norm,
        "USE_FM": transport_mode != 'none',
        "USE_HRCFM": transport_mode == 'residual',
        "USE_ABP": transport_mode == 'abp',
        "FM_LAMDA": parse.FM_lamda,
        "ACA_LAMDA": parse.ACA_lamda,
        "SPLIT_MODE": parse.split_mode,
        "EXPORT_SPLITS": parse.export_splits,
        "SPLIT_OUTPUT_DIR": parse.split_output_dir,
        "AXV_P": parse.axv_p,
        "AXV_REPEATS": parse.axv_repeats,
        "GEOMETRY_ENCODER": parse.geometry_encoder,
        "GCP_KNN_K": parse.gcp_knn_k,
        "GCP_NUM_LAYERS": parse.gcp_num_layers,
        "GCP_FRAME_EPS": parse.gcp_frame_eps,
        "CONFORMER_SEED": parse.conformer_seed,
        "CONFORMER_VERSION": parse.conformer_version,
        "CONFORMER_CACHE_DIR": parse.conformer_cache_dir,
        "REBUILD_CONFORMER_CACHE": parse.rebuild_conformer_cache,
    }


class Args(object):
    def __init__(self, argv=None):
        self.params = namespace_to_params(build_parser().parse_args(argv))
