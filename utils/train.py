import os
import torch.nn as nn
from utils.util import *


def train(args, model, train_loader, val_loader, class_weight):

    model_save_path = './result/' + args['MODEL'] + '_' + args['TARGET_NAME'] + '.tar'
    target_name = args['TARGET_NAME']
    
    if not os.path.exists('./result'):
        os.makedirs('./result')

    criterion = WeightedBCELoss(weights=class_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=args["WEIGHT_DECAY"])
 
    num_epochs = 1000
    best_val_loss = float('inf')
    early_stopping_count = 0

    for epoch in range(num_epochs):
        model, loss, total_loss, train_acc, _, avg_bce, avg_aux = predict(args, model, train_loader, criterion, optimizer, True)
        model.eval()
        with torch.no_grad():
            _, _, val_loss, val_acc, _, avg_bce, avg_aux = predict(args, model, val_loader, criterion, optimizer, False)
            aux_name = 'ABP' if args.get('USE_ABP', False) else ('HRCFM' if args.get('USE_HRCFM', False) else ('FM' if args.get('USE_FM', False) else 'Auxiliary'))
            print('[{}] Epoch: {}/{}'.format(target_name, epoch + 1, num_epochs),
                  ' Training Loss: {:.3f}'.format(total_loss / len(train_loader)),
                  ' Training BA: {:.3f}'.format(train_acc),
                  ' Validation Loss: {:.3f}'.format(val_loss / len(val_loader)),
                  ' Validation BA: {:.3f}'.format(val_acc),
                  ' Validation BCE: {:.3f}'.format(avg_bce),
                  ' Validation {}: {:.3f}'.format(aux_name, avg_aux))
        model.train()
        
        current_val_loss = val_loss / len(val_loader)
        if current_val_loss < best_val_loss:
            print('[{}] *** Best Validation Loss improved: {:.3f} -> {:.3f} ***'.format(target_name, best_val_loss, current_val_loss))
            best_val_loss = current_val_loss
            torch.save(model.state_dict(), model_save_path)
            early_stopping_count = 0

        else:
            early_stopping_count += 1
            if early_stopping_count == 1:
                print('[{}] No improvement. Best Validation Loss remains: {:.3f}'.format(target_name, best_val_loss))
            if early_stopping_count > args['EARLY_STOPPING_PATIENCE']:
                print('[{}] Early Stopped at Epoch {}'.format(target_name, epoch + 1))
                break

    return best_val_loss
