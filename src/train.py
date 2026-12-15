import os
import logging
import argparse

import torch
import tqdm
import numpy as np
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight

from metrics import compute_metrics
from utils import *
from model import ConvNet, ConvConfig
import dataset

def train_one_epoch(attack_model, dataloader, optimizer, scheduler, loss_func):
    running_loss = 0.
    last_loss = 0.
    attack_model.train()
    
    for i, data in enumerate(dataloader):
        traces = data['norm_trace'].cuda()
        labels = data['label'].cuda()
    
        optimizer.zero_grad()
        output = attack_model(traces)
        loss = loss_func(output, labels.to(torch.long))
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if scheduler is not None:
            scheduler.step()
    last_loss = running_loss/(i+1)
    return last_loss
    

def evaluate(attack_model, valid_dataloader, loss_func):
    with torch.no_grad():
        attack_model.eval()
        running_vloss = 0.0
        vpredictions_stat = []
        vlabels_stat = []
        probabilities = []
        
        for i, vdata in enumerate(valid_dataloader):
            vtraces = vdata['norm_trace'].cuda()
            vlabels = vdata['label'].cuda()

            voutputs = attack_model(vtraces)
            vloss = loss_func(voutputs, vlabels.to(torch.long))
            running_vloss += vloss.item()
            
            vpreds = voutputs.argmax(dim=-1).view(-1).tolist()
            vpredictions_stat.extend(vpreds)
            vlabels_stat.extend(vlabels.view(-1).tolist())
            entropy = torch.nn.functional.softmax(voutputs, dim=1).detach().cpu()
            probabilities.extend(entropy)
    
    avg_vloss = running_vloss / (i+1)
    assert len(vpredictions_stat) == len(vlabels_stat)
    accuracy = sum([1 for m, n in zip(vpredictions_stat, vlabels_stat) if m==n])/len(vlabels_stat)
    
    return {
        'model_output': vpredictions_stat,
        'labels': vlabels_stat,
        'avg_loss': avg_vloss,
        'accuracy': accuracy,
        'entropy': np.stack(probabilities)
    }

    
def train(args, attack_model, train_dataset, valid_dataset, train_config):

    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    model_save_path = os.path.join(output_dir, 'trained_models')
    if not os.path.exists(model_save_path):
        os.mkdir(model_save_path)    
    save_prefix = args.save_prefix
    
    bs = int(args.batch_size)
    train_dataloader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=0)
    valid_dataloader = DataLoader(valid_dataset, batch_size=bs, shuffle=False, num_workers=0)
    
    num_epoch = int(train_config['num_epoch'])
    lr = float(train_config['lr'])
    use_scheduler = bool(train_config['use_scheduler'])
    optimizer = torch.optim.AdamW(attack_model.parameters(), lr=lr)
    
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=lr,
            steps_per_epoch=len(train_dataloader), 
            epochs=int(num_epoch), 
            pct_start=0.3,
            div_factor=10,
            final_div_factor=2000
            )
    else:
        scheduler = None
    
    if train_dataset.name == 'chesctf':
        labels = train_dataset.label
        label_weights = compute_class_weight(class_weight ='balanced', classes=np.unique(labels), y=labels)
        loss_func = torch.nn.CrossEntropyLoss(weight=torch.tensor(label_weights, dtype=torch.float).cuda())
    else:
        loss_func = torch.nn.CrossEntropyLoss()

    metric = args.metric
    assert metric in ['loss', 'accuracy'], 'monitored metric must be loss or accuracy.'
    if metric == 'accuracy':
        best_metric = 0. 
    elif metric == 'loss':
        best_metric = 1000.
    
    pbar = tqdm.tqdm(range(num_epoch))
    counter = 0

    for epoch in pbar:
        avg_loss = train_one_epoch(attack_model, train_dataloader, optimizer, scheduler, loss_func)
        log_info = f'Epoch {epoch+1}' + f'\t Train Loss: {round(avg_loss, 4)}'
        
        evaluate_output = evaluate(attack_model, valid_dataloader, loss_func)
        valid_loss = str(round(evaluate_output['avg_loss'], 4))
        valid_accuracy = str(round(evaluate_output['accuracy'], 4)) 
        log_info += f"\t Valid Loss: {valid_loss}, " + \
            f"\t Valid Accuracy: {valid_accuracy}"

        if metric == 'accuracy':
            better = evaluate_output['accuracy'] > best_metric
            best_metric = max(best_metric, evaluate_output['accuracy'])
        elif metric == 'loss':
            better = evaluate_output['avg_loss'] < best_metric
            best_metric = min(best_metric, evaluate_output['avg_loss'])
            
        if better:
            model_path = f'{model_save_path}/{save_prefix}_best.pt'
            torch.save(attack_model.state_dict(), model_path)
        #     counter = 0
        # else:
        #     counter += 1
        #     if counter >= 20:
        #         print('Triggered early stopping...')
        #         break
        logging.info(log_info)
        pbar.set_description(f"Epoch {str(epoch)}/{num_epoch}, running loss = ({str(round(avg_loss, 4))}, {valid_loss}, {valid_accuracy})")
    
    model_path = f'{model_save_path}/{save_prefix}_best.pt'
    attack_model.load_state_dict(torch.load(model_path, weights_only=True))
    attack_model = attack_model.cuda()
    eval_output = evaluate(attack_model, valid_dataloader, loss_func)
    
    nb_trace = int(training_args.num_trace_attack)
    nb_attack = int(training_args.num_attack)
    metrics = compute_metrics(eval_output, valid_dataset, nb_attack, nb_trace)

    logging.info(f"""Best checkpoint result on validation set:
        valid loss={metrics['loss']},
        accuracy={metrics['accuracy']},
        guessing entropy = {metrics["trace_needed"][0]}"""
    )

   
def main(training_args):

    s = int(training_args.seed)
    set_seed(s)
    
    # load dataset
    load_func = dataset.DATA_TYPE[training_args.data]
    train_dataset, valid_dataset = load_func(training_args, mode='train')
    
    # preprocess
    preprocess = training_args.preprocess
    preprocess_method = dataset.PREPROCESS_METHOD.get(preprocess)
    preprocess_method = dataset.PREPROCESS_METHOD['no_preprocess'] if preprocess_method is None else preprocess_method

    train_dataset.apply_preprocess(preprocess_method)
    valid_dataset.apply_preprocess(preprocess_method)
    
    # load model
    config_file = training_args.config_file
    config = ConvConfig.from_config_file(config_file, length = len(train_dataset[0]['norm_trace']))
    config.compute_dim()
    attack_model = ConvNet(config).cuda()

    train(training_args, attack_model, train_dataset, valid_dataset, train_config=config.kwargs)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog = 'Train Deep Learning Model for Side Channel Attack',
    )
    
    parser.add_argument('--data', default='ascad')
    parser.add_argument('--data_file', default='../data/ASCAD_f/ASCAD.h5')
    parser.add_argument('--preprocess', type=str, default='standardize')
    parser.add_argument('--config_file', default=None)
    
    parser.add_argument('--seed', type=int, default=49)
    parser.add_argument('--target_byte', default=2, type=int)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--metric', type=str, default='loss')
    
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--save_prefix', type=str)
    parser.add_argument('--logging_file', type=str)
    parser.add_argument('--num_trace_attack', default=-1)
    parser.add_argument('--num_attack', default=100)
    
    training_args = parser.parse_args()

    logging.basicConfig(
        filename=training_args.logging_file, 
        encoding='utf-8', 
        level=logging.INFO, 
        format='%(message)s',
        filemode='w')
    
    main(training_args)