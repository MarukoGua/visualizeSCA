import os
import logging
import argparse

import torch
from torch.utils.data import DataLoader

from sklearn.utils.class_weight import compute_class_weight
from model import ConvConfig, ConvNet
import dataset
from metrics import compute_metrics
from utils import *
from train_search import evaluate

def test(args):
    set_seed(int(args.seed))
    load_func = dataset.DATA_TYPE[args.data]
    test_dataset = load_func(args, mode='test')
    

    # preprocess
    preprocess = args.preprocess
    preprocess_method = dataset.PREPROCESS_METHOD.get(preprocess)
    preprocess_method = dataset.PREPROCESS_METHOD['no_preprocess'] if preprocess_method is None else preprocess_method
    test_dataset.apply_preprocess(preprocess_method)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # load model
    model_file = args.model_file
    config_file = args.config_file

    config = ConvConfig.from_config_file(config_file, length=len(test_dataset[0]['norm_trace']))

    config.compute_dim()
    attack_model = ConvNet(config).cuda()
    attack_model.load_state_dict(torch.load(model_file, weights_only=True))
    
    if test_dataset.name == 'chesctf':
        # for ches_ctf_2018 dataset, we need weighted cross-entropy loss...
        labels = test_dataset.label
        label_weights = compute_class_weight(class_weight ='balanced', classes=np.unique(labels), y=labels)
        # label_weights = [weights[i] for i in HW_BYTE]
        loss_func = torch.nn.CrossEntropyLoss(weight=torch.tensor(label_weights, dtype=torch.float).cuda())
    else:
        loss_func = torch.nn.CrossEntropyLoss()

    # logging.info("Running Predicting...")
    eval_output = evaluate(attack_model, test_dataloader, loss_func)
    
    # logging.info("Computing Metrics...")
    nb_trace = args.num_trace_attack
    nb_attack = args.num_attack

    metrics = compute_metrics(eval_output, test_dataset, nb_attack, nb_trace)
    test_states = {
                'test_loss': metrics['loss'],
                'test_accuracy': metrics['accuracy'],
                'trace_needed': metrics['trace_needed'],
                }
        
    logging.info(
        f'''Test Results on Test Set:
        \tloss={test_states["test_loss"]}, 
        \tguessing entropy={test_states["trace_needed"][0]}, 
        \taccuracy={test_states["test_accuracy"]}'''
        )
    

    output_dir = args.output_dir
    plot_rank(metrics["all_attack_rank"], output_dir, 'avg_rank.png')
    with open(os.path.join(output_dir, f'ranks.txt'), 'w') as f:
        for line in metrics['all_attack_rank']:
            f.write(" ".join([str(int(i)) for i in line]) + "\n")
    return test_states



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog = 'Train Deep Learning Model for Side Channel Attack',
    )
    
    parser.add_argument('--data', default='aeshd')
    parser.add_argument('--data_file', default='./SideChannelAnalysis/data/aes_hd')
    parser.add_argument('--preprocess', type=str, default='standardize')
    
    parser.add_argument('--model_file', type=str)
    parser.add_argument('--config_file', type=str)
    
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--target_byte', default=0, type=int)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_attack', type=int)
    parser.add_argument('--num_trace_attack', type=int, default=-1)
    
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--save_prefix', type=str)
    parser.add_argument('--logging_file', type=str)
    
    args = parser.parse_args()
    
    logging.basicConfig(
        filename=args.logging_file, 
        encoding='utf-8', 
        level=logging.INFO, 
        format='%(message)s',
        filemode='a'
        )
    
    result = test(args)
    
