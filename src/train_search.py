import os
import logging
import argparse

import torch
import tqdm
import optuna
from torch.utils.data import DataLoader
from optuna.samplers import RandomSampler

from utils import *
from model import ConvNet, ConvConfig
import dataset

ARGS = None
BEST_METRIC_GLOBAL = None
NUM_VALID_TRIAL = 0
NUM_TRIAL_THRESHOLD = 200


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
        # 'model_output': vpredictions_stat,
        # 'labels': vlabels_stat,
        'avg_loss': avg_vloss,
        'accuracy': accuracy,
        # 'entropy': np.stack(probabilities)
    }
    

def define_model(trial, sample_length):
    global ARGS, NUM_VALID_TRIAL, NUM_TRIAL_THRESHOLD
    config = ConvConfig(length=sample_length)

    channels = trial.suggest_int("channels", 0, 6, step=1)
    config.start_channels = 2**channels
    config.patch_size = trial.suggest_int("patch_size", 3, 147, step=9)
    config.embedding_pool = trial.suggest_int("embedding_pool", 3, 147, step=9)
    config.embedding_stride = trial.suggest_int("embedding_stride", 2, 4, step=1)
    config.encoder_depths = trial.suggest_int("encoder_depths", 0, 4, step=1)
    kernel = trial.suggest_int("encoder_kernel", 3, 147, step=9)
    if kernel % 2 == 0:
        kernel += 1
    config.encoder_kernel = kernel
    config.encoder_pool_kernel = trial.suggest_int("encoder_pool_kernel", 2, 146, step=3)
    config.encoder_pool_stride = trial.suggest_int("encoder_pool_stride", 2, 4, step=1)
    config.mlp_depths = trial.suggest_int("mlp_depths", 1, 5, step=1)
    width = trial.suggest_int("width", 3, 6, step=1)
    config.mlp_widths = 2**width
    config.dropout = trial.suggest_float("dropout", 0.0, 0.4, step=0.1)
    config.hidden_act = trial.suggest_categorical("hidden_act", ['selu', 'relu', 'elu', 'leaky relu', 'swish'])

    config.compute_dim()     
    if config.dense_in_dim <= 0:
        return None

    NUM_VALID_TRIAL += 1
    attack_model = ConvNet(config).cuda()
    return attack_model


def objective(trial):
    global ARGS, BEST_METRIC_GLOBAL, NUM_VALID_TRAIL, NUM_TRIAL_THRESHOLD
    # load dataset
    train_dataset, valid_dataset = None, None
    load_func = dataset.DATA_TYPE[training_args.data]
    train_dataset, valid_dataset = load_func(training_args, mode='train')
    
    # preprocess
    preprocess = training_args.preprocess
    preprocess_method = dataset.PREPROCESS_METHOD.get(preprocess)
    preprocess_method = dataset.PREPROCESS_METHOD['no_preprocess'] if preprocess_method is None else preprocess_method

    train_dataset.apply_preprocess(preprocess_method)
    valid_dataset.apply_preprocess(preprocess_method)

    train_dataloader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=0)
    valid_dataloader = DataLoader(valid_dataset, batch_size=512, shuffle=False, num_workers=0)

    attack_model = define_model(trial, sample_length=len(train_dataset[0]['norm_trace']))
    
    if attack_model is None:
        optuna.TrialPruned()
        return 10000.


    print(f"==========================={NUM_VALID_TRIAL}/{NUM_TRIAL_THRESHOLD}==========================")
    if NUM_VALID_TRIAL > NUM_TRIAL_THRESHOLD:
        logging.info('Got enough valid trials. Exit!')
        exit(0)

    lr = trial.suggest_float('lr', 0.0001, 0.1, log=True)
    optimizer = torch.optim.AdamW(attack_model.parameters(), lr=lr)

    num_epoch = trial.suggest_int("num_epoch",  10, 200, step=10)
    use_scheduler = trial.suggest_categorical('use_scheduler', [1, 0])
    
    if use_scheduler == 1:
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
    
    loss_func = torch.nn.CrossEntropyLoss()
    
    output_dir = ARGS.output_dir
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    model_save_path = os.path.join(output_dir, 'trained_models')
    if not os.path.exists(model_save_path):
        os.mkdir(model_save_path)


    best_metric = 100.
    pbar = tqdm.tqdm(range(num_epoch))
    count = 0

    for epoch in pbar:
        avg_loss = train_one_epoch(attack_model, train_dataloader, optimizer, scheduler, loss_func)
        evaluate_output = evaluate(attack_model, valid_dataloader, loss_func)
        valid_loss = str(round(evaluate_output['avg_loss'], 4))
        accuracy = str(round(evaluate_output['accuracy'], 4))
        avg_loss = str(round(avg_loss, 4))
        

        better = evaluate_output['avg_loss'] < best_metric
        best_metric = min(best_metric, evaluate_output['avg_loss'])
        logging_info = f"Epoch {str(epoch+1)}/{num_epoch},  train loss={avg_loss}, valid loss={valid_loss}, valid acc={accuracy}, best loss={str(round(best_metric, 4))}." 
        pbar.set_description(logging_info)

        if better:
            model_path = f'{model_save_path}/trial_best.pt'
            torch.save(attack_model.state_dict(), model_path)
            count = 0
        else:
            count += 1
            if count >= 20:
                print('Triggered early stopping...')
                break
    
    if BEST_METRIC_GLOBAL is None:
        better_global = True
    else:
        better_global = best_metric < BEST_METRIC_GLOBAL
    
    if better_global:
        os.rename(f'{model_save_path}/trial_best.pt', f'{model_save_path}/best_model.pt')
        BEST_METRIC_GLOBAL = best_metric
    else:
        os.remove(f'{model_save_path}/trial_best.pt'
    )
    return best_metric



def main(training_args):
    global ARGS, BEST_METRIC_GLOBAL
    ARGS = training_args
    
    BEST_METRIC_GLOBAL = None

    # set random seeds
    s = training_args.seed
    set_seed(s)
    
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10, 
        n_warmup_steps=800, 
        interval_steps=10
        )
    
    sampler = RandomSampler(seed=s+7)

    storage = optuna.storages.JournalStorage(
        optuna.storages.JournalFileStorage(
            f"{training_args.output_dir}/optuna_log.txt"
        ))
    
    try:
        optuna.delete_study(
            storage=storage, 
            study_name=f"{training_args.study_name}"
            )
    except KeyError:
        print('record does not exist.')
    
    study = optuna.create_study(
        storage=storage,
        study_name=f"{training_args.study_name}",
        direction='minimize', 
        pruner=pruner, 
        sampler=sampler
        )

    optuna.logging.enable_propagation()
    study.optimize(objective, n_trials=5000,  gc_after_trial=True)
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog = 'Train Deep Learning Model for Side Channel Attack',
    )
    
    parser.add_argument('--data', default='ascad')
    parser.add_argument('--data_file', default='/home/chenyimeng/workspace/SideChannelAnalysis/data/ASCAD_f/ASCAD.h5')
    parser.add_argument('--preprocess', type=str, default='standardize')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--target_byte', default=0, type=int)
    parser.add_argument('--metric', type=str, default='loss')
    parser.add_argument('--output_dir', default="/home/chenyimeng/workspace/SideChannelAnalysis/autoprofile/result")
    parser.add_argument('--logging_file', default="/home/chenyimeng/workspace/SideChannelAnalysis/autoprofile/result/ascad_log.txt")
    parser.add_argument('--study_name', default=None)

    training_args = parser.parse_args()

    if not os.path.exists(training_args.output_dir):
        os.mkdir(training_args.output_dir)
    
    logging.basicConfig(
        filename=training_args.logging_file, 
        encoding='utf-8', 
        level=logging.INFO, 
        format='%(message)s',
        filemode='a')
    
    main(training_args)

