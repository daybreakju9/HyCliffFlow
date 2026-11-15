import os

import torch

from utils.flow_matching import transport_mode_from_args
from utils.optimization import (
    build_transport_metadata,
    checkpoint_path,
    is_better_checkpoint,
    select_validation_threshold,
)
from utils.util import (
    WeightedBCELoss,
    evaluation_context,
    format_cuda_memory,
    get_actual_label,
    predict,
    reset_cuda_peak_memory,
)


def _format_transport_diagnostics(diagnostics):
    if not diagnostics.get('sample_count'):
        return 'transport_diagnostics=skipped'
    parts = [
        't(mean/min/max)={:.4f}/{:.4f}/{:.4f}'.format(
            diagnostics['mean_t'], diagnostics['min_t'], diagnostics['max_t']
        ),
        'norm(res/target/pred)={:.4f}/{:.4f}/{:.4f}'.format(
            diagnostics.get('mean_residual_norm', 0.0),
            diagnostics.get('mean_target_velocity_norm', 0.0),
            diagnostics.get('mean_pred_velocity_norm', 0.0),
        ),
        'clamp(metric/exp/log)={:.3%}/{:.3%}/{:.3%}'.format(
            diagnostics.get('metric_clamp_rate', 0.0),
            diagnostics.get('expmap_clamp_rate', 0.0),
            diagnostics.get('logmap_clamp_rate', 0.0),
        ),
    ]
    for index, entry in enumerate(diagnostics.get('time_bins', [])):
        parts.append(
            'bin{}(n={},target={:.4f},error={:.4f})'.format(
                index, entry['count'], entry['target_norm'], entry['prediction_error']
            )
        )
    for point, stats in sorted(diagnostics.get('boundary', {}).items()):
        if stats:
            parts.append(
                '{}(mean={:.4f},std={:.4f},p50={:.4f},p90={:.4f},p95={:.4f},p99={:.4f},max={:.4f})'.format(
                    point, stats['mean'], stats['std'], stats['p50'], stats['p90'],
                    stats['p95'], stats['p99'], stats['max']
                )
            )
    return ' '.join(parts)


def build_checkpoint_payload(model_state_dict, selection, transport_metadata):
    """Keep legacy checkpoint keys and attach optional transport identity."""
    return {
        'model_state_dict': model_state_dict,
        'selection': selection,
        'transport_metadata': transport_metadata,
    }


def train(args, model, train_loader, val_loader, class_weight, fold=0):
    model_save_path = checkpoint_path(args, fold)
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    target_name = args['TARGET_NAME']

    criterion = WeightedBCELoss(weights=class_weight).to(args['DEVICE'])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.get('LEARNING_RATE', 0.001),
        weight_decay=args['WEIGHT_DECAY']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.get('LR_FACTOR', 0.5),
        patience=args.get('LR_PATIENCE', 8), min_lr=args.get('MIN_LEARNING_RATE', 1e-5)
    )

    best_record = None
    early_stopping_count = 0
    val_labels = get_actual_label(val_loader)

    for epoch in range(1000):
        reset_cuda_peak_memory(args['DEVICE'])
        model.train()
        model, _, total_loss, train_ba, _, _, _, train_diag = predict(
            args,
            model,
            train_loader,
            criterion,
            optimizer,
            True,
            epoch,
            phase='train',
            fold=fold,
        )
        model.eval()
        with evaluation_context():
            _, _, val_loss, _, val_prob, val_bce, val_aux, val_diag = predict(
                args,
                model,
                val_loader,
                criterion,
                None,
                False,
                epoch,
                phase='validation',
                fold=fold,
            )

        val_metrics = select_validation_threshold(
            val_labels, val_prob, args.get('THRESHOLD_OBJECTIVE', 'BA')
        )
        val_metrics['BCE'] = val_bce
        current_val_loss = val_loss / len(val_loader)
        scheduler.step(val_bce)
        lr = optimizer.param_groups[0]['lr']
        aux_name = transport_mode_from_args(args)
        print(
            f"[{target_name}] Epoch: {epoch + 1}/1000 "
            f"Training Loss: {total_loss / len(train_loader):.4f} Training BA: {train_ba:.4f} "
            f"Validation Loss: {current_val_loss:.4f} Validation BCE: {val_bce:.4f} "
            f"Validation BA: {val_metrics['BA']:.4f} TPR: {val_metrics['TPR']:.4f} "
            f"TNR: {val_metrics['TNR']:.4f} F1: {val_metrics['F1']:.4f} "
            f"MCC: {val_metrics['MCC']:.4f} AUC: {val_metrics['AUC']:.4f} "
            f"PR-AUC: {val_metrics['PR_AUC']:.4f} Threshold: {val_metrics['threshold']:.4f} "
            f"transport_mode={aux_name} transport_loss={train_diag.get('transport_loss', 0.0):.6e} "
            f"validation_transport_loss={val_aux:.6e} "
            f"fold={fold} latent_dim={getattr(model, 'transport_latent_dim', 0)} "
            f"FM-configured: {train_diag['configured_fm_weight']:.4f} "
            f"FM-effective: {train_diag['effective_fm_weight']:.4f} "
            f"FM/BCE: {train_diag['aux_ratio']:.3%} "
            f"ACA: {train_diag['aca_loss']:.6e} "
            f"ACA-configured: {train_diag['configured_aca_weight']:.4f} "
            f"ACA-effective: {train_diag['effective_aca_weight']:.4f} "
            f"ACA-available: {train_diag['aca_available']} "
            f"Embedding norms: {val_diag['emb1_norm']:.3f}/{val_diag['emb2_norm']:.3f} LR: {lr:.2e} "
            f"{format_cuda_memory(args['DEVICE'])} {_format_transport_diagnostics(train_diag)}",
            flush=True,
        )

        if is_better_checkpoint(val_metrics, best_record):
            best_record = dict(val_metrics)
            best_record.update({'epoch': epoch + 1, 'path': model_save_path})
            torch.save(build_checkpoint_payload(
                model_state_dict=model.state_dict(),
                selection=best_record,
                transport_metadata=build_transport_metadata(
                    args,
                    fold=fold,
                    latent_dim=getattr(model, 'transport_latent_dim', 0),
                    transport_format_version=int(
                        getattr(
                            getattr(model, 'fm_module', None),
                            '_transport_format_version',
                            torch.tensor(1),
                        ).item()
                    ),
                ),
            ), model_save_path)
            early_stopping_count = 0
            print(
                f"[{target_name}] *** Best validation checkpoint: epoch={epoch + 1} "
                f"MCC={best_record['MCC']:.4f} BA={best_record['BA']:.4f} "
                f"threshold={best_record['threshold']:.4f} ***",
                flush=True,
            )
        else:
            early_stopping_count += 1
            if early_stopping_count > args['EARLY_STOPPING_PATIENCE']:
                print(f"[{target_name}] Early Stopped at Epoch {epoch + 1}", flush=True)
                break

    if best_record is None:
        raise RuntimeError(f"No validation checkpoint was produced for {target_name}, fold {fold}")
    return best_record
