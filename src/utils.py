import os
import random

import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed):
    """
    Helper function for reproducible behavior to set the seed in `random`, `numpy`, `torch` and/or `tf` (if installed).
    Args:
        seed (`int`): The seed to set.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    # ^^ safe to call this function even if cuda is not available


def plot_rank(ranks, file_path, file_name):

    trace_needed = np.where(np.array(ranks)<=0)[0]
    if len(trace_needed) > 0:
        trace_needed = trace_needed[0]
    else:
        trace_needed = len(ranks)
    plt.figure(figsize=(10, 5))
    plt.xlabel('number of traces')
    plt.ylabel('rank')
    plt.grid(True)
    plt.plot(ranks.mean(axis=0))
    plt.savefig(os.path.join(file_path, file_name))
    plt.close()


# def save_ids_to_json(dataset, json_file):
#     if not dataset:
#         return
#     ids = [int(sample['id']) for sample in dataset]

#     with open(json_file, "w") as f:
#         json.dump(ids, f)


def str2bool(v):
    if isinstance(v, str):
        return v.lower() in ['true', 'yes', '1']
    else:
        return v

# def load_data(args, mode):
#     train_dataset, valid_dataset, test_dataset = None, None, None
#     load_func = dataset.DATA_TYPE[args.data]
    
#     if mode=='train':
#         logging.info('loading training data...')
#         train_dataset, valid_dataset = load_func(args, mode=mode)
    
    
#     if mode=='test':
#         logging.info('loading test data...')
#         test_dataset = load_func(args, mode=mode, num_trace=args.num_trace)
    
#     return train_dataset, valid_dataset, test_dataset


# class NpEncoder(json.JSONEncoder):
#     def default(self, obj):
#         if isinstance(obj, np.integer):
#             return int(obj)
#         if isinstance(obj, np.floating):
#             return float(obj)
#         if isinstance(obj, np.ndarray):
#             return obj.tolist()
#         return super(NpEncoder, self).default(obj)
    
