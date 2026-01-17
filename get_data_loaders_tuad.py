import os
import os.path as osp
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Constant
from torch_geometric.datasets import TUDataset
from sklearn.model_selection import StratifiedKFold, train_test_split


class LocalTUDataset(TUDataset):
    def download(self):
        # override parent to do nothing
        return


def get_random_split_idx(dataset, random_state=None, test_per=0.1, val_per=0.1, classification_mode=True, norm_ratio=15, ano_ratio=1):
    if random_state is not None:
        np.random.seed(random_state)

    print('[INFO] Randomly split dataset!')
    idx = np.arange(len(dataset))
    np.random.shuffle(idx)

    n_test = int(test_per * len(idx))
    n_val = int((test_per + val_per) * len(idx))
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_val]
    train_idx_raw = idx[n_val:]

    normal_mask = (dataset.data.y[train_idx_raw] == 0).numpy()
    anomaly_mask = (dataset.data.y[train_idx_raw] == 1).numpy()

    normal_idx_raw = train_idx_raw[normal_mask]
    anomaly_idx_raw = train_idx_raw[anomaly_mask]


    target_ano = len(anomaly_idx_raw)
    target_norm = int(norm_ratio / ano_ratio * target_ano)

    if len(normal_idx_raw) < target_norm:
        target_norm = len(normal_idx_raw)
        target_ano = int(ano_ratio / norm_ratio * target_norm)

    sampled_norm = np.random.choice(normal_idx_raw, size=target_norm, replace=False)
    sampled_ano = np.random.choice(anomaly_idx_raw, size=target_ano, replace=False)

    train_idx = np.concatenate([sampled_norm, sampled_ano])
    np.random.shuffle(train_idx)

    

    return {'train': train_idx, 'val': val_idx, 'test': test_idx}


def get_ad_split_TU(dataset_name):
    DS = dataset_name
    path = osp.join(osp.dirname(osp.realpath(__file__)), '.', 'data', DS)
    dataset = LocalTUDataset(path, name=DS)
    data_list = []
    label_list = []

    for data in dataset:
        data_list.append(data)
        label_list.append(data.y.item())

    split_idx = get_random_split_idx(dataset, 0, test_per=0.4, val_per=0.2)

    return split_idx


def get_data_loaders_TU(dataset_name, batch_size_train, batch_size_test, split):
    DS = dataset_name

    path = osp.join(osp.dirname(osp.realpath(__file__)), '.', 'data', DS)

    if DS in ['IMDB-BINARY', 'REDDIT-BINARY', 'COLLAB', 'IMDB-MULTI']:
        dataset = LocalTUDataset(path, name=DS, transform=(Constant(1, cat=False)))
    else:
        dataset = LocalTUDataset(path, name=DS)

    dataset_num_features = dataset.num_node_features

    data_list = []
    label_list = []

    for data in dataset:
        data.edge_attr = None
        data.y_origin = data.y
        data_list.append(data)
        label_list.append(data.y.item())

    train_index = split['train']
    val_index = split['val']
    test_index = split['test']

    data_train = [data_list[i] for i in train_index]
    data_test = [data_list[i] for i in test_index]
    data_val = [data_list[i] for i in val_index]

    if DS in ['ENZYMES', 'COLLAB', 'IMDB-MULTI', 'MSRC_9']:
        for data in data_train:
            data.y = 0 if data.y == 0 else 1

        for data in data_test:
            data.y = 0 if data.y == 0 else 1

        for data in data_val:
            data.y = 0 if data.y == 0 else 1

    dataloader = DataLoader(data_train, batch_size=batch_size_train, shuffle=True)
    dataloader_test = DataLoader(data_test, batch_size=batch_size_test, shuffle=True)
    dataloader_val = DataLoader(data_val, batch_size=batch_size_test, shuffle=True)
    meta = {'num_feat':dataset_num_features, 'num_train':len(data_train), 'num_edge_feat':0}
    loader_dict = {'train': dataloader, 'test': dataloader_test, 'val': dataloader_val}

    return loader_dict, meta
