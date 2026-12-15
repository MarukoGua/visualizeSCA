import os
import logging
import random

import numpy as np
from torch.utils.data import Dataset

KEY=0x00

# KEYS TO GET DATA FROM H5PY FORMAT FILE
PROFILING_TRACES = "profiling_traces_AES_HD.npy"
PROFILING_LABELS = "profiling_labels_AES_HD.npy"
PROFILING_CIPHER= "profiling_ciphertext_AES_HD.npy"

ATTACK_TRACES = "attack_traces_AES_HD.npy"
ATTACK_LABELS = "attack_labels_AES_HD.npy"
ATTACK_CIPHER = 'attack_ciphertext_AES_HD.npy'

AES_Sbox_inv = np.array([
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d
])

class AeshdDataset(Dataset):
    def __init__(self, trace, label, cipher, target_byte=0, key=KEY, dataset_name='aeshd'):
        self.origin = trace
        self.label = np.array(label)
        self.cipher = cipher
        self.target_byte = target_byte
        self.key = key
        self.name = dataset_name
        self.normalized_trace = None
        
        self.get_metadata()

    def __len__(self):
        return len(self.label)
    
    def __getitem__(self, idx):
        if self.normalized_trace is not None:
            norm_trace = self.normalized_trace[idx, :].astype(float)
        else:
            logging.info(
                "No normalization method is applied to X. Will use origin features in training."
                )
            norm_trace = self.origin[idx, :].astype(float)
        label = self.label[idx]

        sample = {"norm_trace": norm_trace, "label": label}
        return sample
    
    def apply_preprocess(self, process_fun):
        self.normalized_trace = process_fun(self.origin)
    
    def get_metadata(self):
        keys = np.array((self.key, )*len(self.label))
        desync = np.zeros(len(keys), np.uint32)
        cipher_7 = self.cipher[:, 7]
        cipher_11 = self.cipher[:, 11]
        
        metadata_type = np.dtype([
            ("cipher7", self.label.dtype, (1,)),   # key = 0x00
            ("cipher11", self.label.dtype, (1,)),   # key = 0x00
            ("key", keys.dtype, (1, )),
            ("desync", np.uint32, (1, )),
        ])

        self.meta = np.array(list(zip(cipher_7, cipher_11, keys, desync)), dtype=metadata_type)
    
    def generate_labels_metric(self, indices, n_hyp):
        c1 = np.tile(self.cipher[:, 11][indices, None], n_hyp).astype(int)
        c2 = np.tile(self.cipher[:, 7][indices, None], n_hyp).astype(int)
        hyp_keys= np.tile(np.arange(0, n_hyp)[:, None], indices.shape).T
        labels = AES_Sbox_inv[hyp_keys ^ c1] ^ c2
        return labels


def load_aeshd_from_file(in_dir, files, split=1):
    X = np.load(os.path.join(in_dir, files[0]))
    Y = np.load(os.path.join(in_dir, files[1]))
    cipher = np.load(os.path.join(in_dir, files[2]))

    Y = [int(i[0]) for i in Y]
    
    total_len = len(Y)
    
    all_info = list(zip(X, Y, cipher))
    random.shuffle(all_info)
    
    if split != 1.0:
        s1_len = int(total_len * split)
        X_s1, Y_s1, cipher_s1 = list(zip(*all_info[:s1_len]))
        X_s2, Y_s2, cipher_s2 = list(zip(*all_info[s1_len:]))
        s1 = (np.array(X_s1), np.array(Y_s1), np.array(cipher_s1))
        s2 = (np.array(X_s2), np.array(Y_s2), np.array(cipher_s2))
    else:
        X, Y, cipher = list(zip(*all_info))
        s1 = (np.array(X), np.array(Y), np.array(cipher))
        s2 = None                
    return s1, s2


def load_aeshd(args, mode):
    file = args.data_file

    if mode == 'train':
        files = [PROFILING_TRACES, PROFILING_LABELS, PROFILING_CIPHER]
        train_data, valid_data = load_aeshd_from_file(
            file, 
            files, 
            split=0.9
        )
        train_dataset = AeshdDataset(*train_data, target_byte=args.target_byte)
        valid_dataset = AeshdDataset(*valid_data, target_byte=args.target_byte)   

        # logging.info(f'Loaded {len(train_dataset)} samples for train and {len(valid_dataset)} samples for validation.')
        return train_dataset, valid_dataset
    
    elif mode == 'test':
        files = [ATTACK_TRACES, ATTACK_LABELS, ATTACK_CIPHER]
        test_data, _ = load_aeshd_from_file(
            file, 
            files,
            split=1
        )
        num_trace = args.num_trace_attack
        if num_trace != -1:
            X, Y, meta = test_data
            test_data = (X[:num_trace, :], Y[:num_trace], meta[:num_trace])
        test_dataset = AeshdDataset(*test_data, target_byte=args.target_byte)
        logging.info(f'Loaded {len(test_dataset)} samples for attack simulation.')
        return test_dataset
    
    else:
        logging.info('wrong mode!!! exit!!!')
        exit(1)