import torch
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, recall_score, f1_score, roc_auc_score
from utils.optimization import fm_weight_at_epoch, metrics_at_threshold
from utils.flow_matching import merge_transport_diagnostics, transport_mode_from_args
from sklearn import metrics
import matplotlib.pyplot as plt

def plotROC(y, z, pstr=''):
    fpr, tpr, tt = metrics.roc_curve(y, z)
    roc_auc = roc_auc_score(y, z)
    plt.figure()
    plt.plot(fpr, tpr, 'o-')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.grid()
    plt.title('ROC ' + pstr + ' AUC: '+str(roc_auc_score(y, z)))


def evaluate_metrics(y, y_pred, y_proba, draw_roc=False):

    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    
    ba = balanced_accuracy_score(y, y_pred)
    tpr = recall_score(y, y_pred)
    tnr = tn/(tn+fp)
    f1 = f1_score(y, y_pred)
    auc = roc_auc_score(y, y_proba)
    
    if draw_roc:
        plotROC(y, y_pred)
    
    return tn, fp, fn, tp, round(ba, 3), round(tpr, 3), round(tnr, 3), round(f1, 3), round(auc, 3)


def print_metrics(y_proba, y_actual, args):
    
    target_name = args['TARGET_NAME']
    random_seed = args['RANDOM_SEED']
    model_name = args['MODEL']
    
    # arr_len = len(y_proba_arr)
    thresholds = np.linspace(0.01, 0.99, 99)
    best_ba, best_tpr, best_tnr, best_f1, best_mcc, best_auc = 0, 0, 0, 0, 0, 0

    for threshold in thresholds:
        total_ba, total_tpr, total_tnr, total_f1, total_mcc, total_auc = 0, 0, 0, 0, 0, 0

        y_pred_list = (np.array(y_proba) >= threshold).astype(int)
        tn, fp, fn, tp, ba, tpr, tnr, f1, auc = evaluate_metrics(y_actual, y_pred_list, y_proba)
        mcc = ((tp * tn) - (fp * fn)) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        total_ba += ba
        total_tpr += tpr
        total_tnr += tnr
        total_f1 += f1
        total_mcc += mcc
        total_auc += auc

        if total_ba > best_ba:
            best_ba, best_tpr, best_tnr, best_f1, best_mcc, best_auc = total_ba, total_tpr, total_tnr, total_f1, total_mcc, total_auc

    print("\n" + "="*80)
    print(f"Dataset: {target_name} | Model: {model_name} | Random Seed: {random_seed}")
    print("="*80)
    print("============== Average Performance =================\n",
          '* BA :', "{:.3f}".format(best_ba), '\n',
          '* TPR :', "{:.3f}".format(best_tpr), '\n',
          '* TNR :', "{:.3f}".format(best_tnr), '\n',
          '* F1-score :', "{:.3f}".format(best_f1), '\n',
          '* MCC :', "{:.3f}".format(best_mcc), '\n',
          '* AUC :', "{:.3f}".format(best_auc), '\n',
          '======================================================')
    print("="*80 + "\n")
    
    # 返回最佳指标，用于5-fold交叉验证
    return {
        'BA': best_ba,
        'TPR': best_tpr,
        'TNR': best_tnr,
        'F1': best_f1,
        'MCC': best_mcc,
        'AUC': best_auc
    }

def evaluation_context():
    """Use inference_mode when available, with PyTorch 1.8 compatibility."""
    context_factory = getattr(torch, 'inference_mode', torch.no_grad)
    return context_factory()


def _cuda_device_index(device):
    parsed = torch.device(device)
    if parsed.type != 'cuda' or not torch.cuda.is_available():
        return None
    return parsed.index if parsed.index is not None else torch.cuda.current_device()


def cuda_memory_snapshot(device):
    index = _cuda_device_index(device)
    if index is None:
        return None
    mib = 1024 ** 2
    try:
        return {
            'device': index,
            'allocated_mib': torch.cuda.memory_allocated(index) / mib,
            'reserved_mib': torch.cuda.memory_reserved(index) / mib,
            'max_allocated_mib': torch.cuda.max_memory_allocated(index) / mib,
            'max_reserved_mib': torch.cuda.max_memory_reserved(index) / mib,
        }
    except (RuntimeError, AssertionError) as exc:
        return {'device': index, 'error': str(exc)}


def reset_cuda_peak_memory(device):
    index = _cuda_device_index(device)
    if index is None:
        return False
    try:
        # Older PyTorch releases can reject an explicit index before their
        # allocator context is initialized. Selecting the device first and
        # using the no-argument form is compatible with those releases.
        with torch.cuda.device(index):
            torch.cuda.reset_peak_memory_stats()
        return True
    except (RuntimeError, AssertionError):
        # Memory telemetry must never prevent model construction or training.
        return False


def format_cuda_memory(device):
    snapshot = cuda_memory_snapshot(device)
    if snapshot is None:
        return 'cuda=unavailable'
    if 'error' in snapshot:
        return 'CUDA[{}] telemetry_error={}'.format(
            snapshot['device'], snapshot['error'].replace(' ', '_')
        )
    return (
        'CUDA[{device}] alloc={allocated_mib:.1f}MiB '
        'reserved={reserved_mib:.1f}MiB peak_alloc={max_allocated_mib:.1f}MiB '
        'peak_reserved={max_reserved_mib:.1f}MiB'
    ).format(**snapshot)


def _batch_graph_summary(graphs):
    return ' '.join(
        'graph{}(none)'.format(index + 1) if graph is None else
        'graph{}(nodes={},edges={})'.format(index + 1, graph.num_nodes(), graph.num_edges())
        for index, graph in enumerate(graphs)
    )


def _zero_grad(optimizer):
    try:
        optimizer.zero_grad(set_to_none=True)
    except TypeError:
        optimizer.zero_grad()


def effective_loss_weights(
    transport_mode,
    is_train,
    scheduled_fm_weight,
    configured_aca_weight,
    aca_available=False,
):
    """Resolve configured loss weights into weights that may affect this pass."""
    fm_weight = float(scheduled_fm_weight)
    aca_weight = float(configured_aca_weight)
    if not 0.0 <= fm_weight <= 1.0:
        raise ValueError("FM_LAMDA must be between 0 and 1")
    if aca_weight < 0.0:
        raise ValueError("ACA_LAMDA must be non-negative")
    if not is_train:
        return 0.0, 0.0
    if transport_mode == 'none':
        fm_weight = 0.0
    if not aca_available:
        aca_weight = 0.0
    return fm_weight, aca_weight


def combine_training_losses(bce_loss, aux_loss, aca_loss, fm_weight, aca_weight):
    """Mix BCE and transport first, then add the weighted ACA term."""
    fm_weight = float(fm_weight)
    aca_weight = float(aca_weight)
    if not 0.0 <= fm_weight <= 1.0:
        raise ValueError("FM_LAMDA must be between 0 and 1")
    if aca_weight < 0.0:
        raise ValueError("ACA_LAMDA must be non-negative")
    mixed_bce_transport = (
        (1.0 - fm_weight) * bce_loss + fm_weight * aux_loss
    )
    return mixed_bce_transport + aca_weight * aca_loss


def predict(
    args,
    model,
    data_loader,
    criterion,
    optimizer,
    is_train,
    epoch=0,
    phase=None,
    fold=0,
):
    """
    Predict function for HyCliffFlow models.
    """
    device = args['DEVICE']

    total_loss, total_bce_loss, total_aux_loss, total_aca_loss, correct = 0, 0, 0, 0, 0
    transport_mode = transport_mode_from_args(args)
    transport_enabled = transport_mode != 'none'
    scheduled_fm_weight = fm_weight_at_epoch(
        args.get('FM_LAMDA', 0.0), epoch,
        args.get('FM_WARMUP_EPOCHS', 0), args.get('FM_RAMP_EPOCHS', 0)
    ) if is_train else 0.0
    fm_weight, aca_weight = effective_loss_weights(
        transport_mode=transport_mode,
        is_train=is_train,
        scheduled_fm_weight=scheduled_fm_weight,
        configured_aca_weight=args.get('ACA_LAMDA', 0.0),
        aca_available=False,
    )
    output_total, y_total, y_pred_total = [], [], []
    transport_diagnostics = []
    last_emb1_norm = last_emb2_norm = 0.0
    phase = phase or ('train' if is_train else 'evaluation')
    if len(data_loader) == 0:
        raise ValueError(
            'Empty data loader | target={} fold={} phase={}'.format(
                args['TARGET_NAME'], fold, phase
            )
        )

    for batch_index, batch in enumerate(data_loader):
        if is_train:
            _zero_grad(optimizer)
        if args['MODEL'] == 'mmp':
            batch_smiles1, batch_smiles2, y_data = batch
            batch_graphs = (batch_smiles1, batch_smiles2)
        elif args['MODEL'] == 'sub':
            batch_core, batch_sub1, batch_sub2, y_data = batch
            batch_graphs = (batch_core, batch_sub1, batch_sub2)
        else:
            raise ValueError('Unknown model: {}'.format(args['MODEL']))

        try:
            device_graphs = tuple(graph.to(device) if graph is not None else None for graph in batch_graphs)
            y_data = y_data.to(device)
            logits, emb1, emb2, aux_loss_val = model(*device_graphs)
        except Exception:
            print(
                '[BATCH-ERROR] target={} fold={} phase={} batch={}/{} '
                'samples={} {} {}'.format(
                    args['TARGET_NAME'],
                    fold,
                    phase,
                    batch_index + 1,
                    len(data_loader),
                    int(y_data.shape[0]),
                    _batch_graph_summary(batch_graphs),
                    format_cuda_memory(device),
                ),
                flush=True,
            )
            raise

        bce_loss = criterion(logits, y_data)
        if aux_loss_val is None:
            aux_loss_val = bce_loss.new_zeros(())
        aca_loss_val = bce_loss.new_zeros(())
        loss = combine_training_losses(
            bce_loss,
            aux_loss_val,
            aca_loss_val,
            fm_weight=fm_weight,
            aca_weight=aca_weight,
        )
        if is_train and transport_enabled:
            batch_transport_diag = getattr(model, 'last_transport_diagnostics', {})
            if batch_transport_diag:
                transport_diagnostics.append(batch_transport_diag)

        outputs = torch.sigmoid(logits)
        output_total += outputs.detach().cpu().tolist()

        if is_train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.get('GRADIENT_CLIP_NORM', 5.0))
            optimizer.step()

        total_loss += loss.item()
        total_bce_loss += bce_loss.item()
        total_aux_loss += aux_loss_val.item()
        total_aca_loss += aca_loss_val.item()
        last_emb1_norm = float(emb1.detach().norm(dim=1).mean().item())
        last_emb2_norm = float(emb2.detach().norm(dim=1).mean().item())
        y_pred = (outputs >= 0.5).float()
        correct += (y_pred == y_data).float().sum().item()
        y_total += y_data.detach().cpu().tolist()
        y_pred_total += [int(value) for value in y_pred.detach().cpu().tolist()]

        if batch_index == 0 and (epoch == 0 or phase not in ('train', 'validation')):
            print(
                '[MEMORY] target={} fold={} phase={} first_batch | samples={} {} {}'.format(
                    args['TARGET_NAME'],
                    fold,
                    phase,
                    int(y_data.shape[0]),
                    _batch_graph_summary(device_graphs),
                    format_cuda_memory(device),
                ),
                flush=True,
            )

        del logits, emb1, emb2, aux_loss_val, aca_loss_val, bce_loss, loss
        del outputs, y_pred, y_data, device_graphs, batch_graphs, batch

    if is_train:
        _zero_grad(optimizer)

    bal_acc = balanced_accuracy_score(y_total, y_pred_total)
    avg_bce = total_bce_loss / len(data_loader)
    avg_aux = total_aux_loss / len(data_loader)
    avg_aca = total_aca_loss / len(data_loader)
    avg_loss = total_loss / len(data_loader)
    
    weighted_bce = (1.0 - fm_weight) * avg_bce
    aux_ratio = (fm_weight * avg_aux / weighted_bce) if weighted_bce > 0 else 0.0
    diagnostics = {
        'fm_weight': fm_weight,
        'configured_fm_weight': args.get('FM_LAMDA', 0.0),
        'effective_fm_weight': fm_weight,
        'aux_ratio': aux_ratio,
        'aca_loss': avg_aca,
        'aca_weight': aca_weight,
        'configured_aca_weight': args.get('ACA_LAMDA', 0.0),
        'effective_aca_weight': aca_weight,
        'aca_available': False,
        'emb1_norm': last_emb1_norm,
        'emb2_norm': last_emb2_norm,
        'transport_mode': transport_mode,
        'bce_loss': avg_bce,
        'transport_loss': avg_aux,
        'total_loss': avg_loss,
    }
    diagnostics.update(merge_transport_diagnostics(transport_diagnostics))
    return model, avg_loss, total_loss, bal_acc, output_total, avg_bce, avg_aux, diagnostics


def get_actual_label(data_loader):
    y_arr = []
    for batch in data_loader:
        y_data = batch[-1]
        y_arr += y_data.detach().cpu().tolist()
    return y_arr


class WeightedBCELoss(torch.nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights
        if weights is not None:
            self.register_buffer('class_weights', torch.as_tensor(weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits, target):
        if self.class_weights is None:
            return torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        weights = self.class_weights.to(logits.device)
        sample_weights = torch.where(target > 0.5, weights[1], weights[0])
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=sample_weights)
