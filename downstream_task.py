import time
import random
import logging
import numpy as np
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import is_undirected, sort_edge_index, subgraph, k_hop_subgraph
from torch_geometric.data import Data, Batch
from torch_sparse import transpose
from sklearn import metrics
from model import GCN, GIN
from prompt import AbnormalPrompt
from perturbator import PerturbatorMLP
from logger import Logger
from get_data_loaders_tuad import get_ad_split_TU, get_data_loaders_TU


class Task():
    def __init__(self, dataset_name, gnn_type, num_layer, hidden_dim, device, prompt_type, num_prompts, logger, l1, l2, l3, fix_r, batch_size):
        self.dataset_name = dataset_name
        self.gnn_type = gnn_type
        self.num_layer = num_layer
        self.hidden_dim = hidden_dim
        self.device = device
        self.prompt_type = prompt_type
        self.num_prompts = num_prompts
        self.logger = logger
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.fix_r = fix_r
        self.batch_size = batch_size

        if dataset_name in ['PROTEINS_full', 'ENZYMES', 'AIDS', 'COX2', 'DD', 'IMDB-BINARY', 'REDDIT-BINARY', 'COLLAB', 'IMDB-MULTI', 'MSRC_9']:
            splits = get_ad_split_TU(dataset_name)
            loaders, meta = get_data_loaders_TU(dataset_name, self.batch_size, self.batch_size, splits)
            self.input_dim = meta['num_feat']
            self.n_edge_feat = meta['num_edge_feat']
            self.output_dim = 2
            self.train_loader = loaders['train']
            self.val_loader = loaders['val']
            self.test_loader = loaders['test']
        else:
            raise ValueError('Error: invalid dataset name!')

        self.initialize_model()
        self.initialize_perturbator()
        self.initialize_prompt()

    def initialize_model(self):
        if self.gnn_type == 'GCN':
            self.gnn = GCN(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.hidden_dim)
        elif self.gnn_type == 'GIN':
            self.gnn = GIN(num_layer=self.num_layer, input_dim=self.input_dim, hidden_dim=self.hidden_dim)
        else:
            raise ValueError(f"Error: invalid GNN type!")

        print(self.gnn)
        self.gnn.to(self.device)
        self.classifier = nn.Linear(self.hidden_dim, self.output_dim).to(self.device)


    def initialize_perturbator(self):
        self.perturbatorGNN = GIN(num_layer=self.num_layer, input_dim=self.input_dim, hidden_dim=self.hidden_dim).to(self.device)
        self.perturbator = PerturbatorMLP(hidden_size=self.hidden_dim, perturbator_dropout_p=0.5, learn_edge_att=True).to(self.device)


    def initialize_prompt(self):
        if self.prompt_type == 'AbnormalPrompt':
            self.abnormal_prompt = AbnormalPrompt(dim_list=[self.input_dim, self.hidden_dim], num_feature_anchors=self.num_prompts, num_structure_anchors=self.num_prompts).to(self.device)
        else:
            self.abnormal_prompt = None


    def sampling(self, att_log_logits):
        att = self.concrete_sample(att_log_logits, temp=1)
        return att


    def concrete_sample(self, att_log_logit, temp):
        random_noise = torch.empty_like(att_log_logit).uniform_(1e-10, 1 - 1e-10)
        random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
        att_bern = ((att_log_logit + random_noise) / temp).sigmoid()
        return att_bern


    def reorder_like(self, from_edge_index, to_edge_index, values):
        from_edge_index, values = sort_edge_index(from_edge_index, values)
        ranking_score = to_edge_index[0] * (to_edge_index.max() + 1) + to_edge_index[1]
        ranking = ranking_score.argsort().argsort()
        if not (from_edge_index[:, ranking] == to_edge_index).all():
            raise ValueError("Edges in from_edge_index and to_edge_index are different, impossible to match both.")
        return values[ranking]


    def get_r(self, decay_interval, decay_r, current_epoch, init_r=0.9, final_r=0.5):
        r = init_r - current_epoch // decay_interval * decay_r
        if r < final_r:
            r = final_r
        return r


    def train(self, lr=0.001, decay=0, epochs=100):
        auroc = 0
        auprc = 0
        f1 = 0
        time_per_epoch = 0
        time_cost = 0
        if self.dataset_name in ['PROTEINS_full', 'ENZYMES', 'AIDS', 'COX2', 'DD', 'IMDB-BINARY', 'REDDIT-BINARY', 'COLLAB', 'IMDB-MULTI', 'MSRC_9']:
            learnable_parameters = list(self.gnn.parameters()) + list(self.classifier.parameters()) + list(self.perturbatorGNN.parameters()) + list(self.perturbator.parameters()) + list(self.abnormal_prompt.parameters())
            optimizer = torch.optim.Adam(learnable_parameters, lr=lr, weight_decay=decay)

            for epoch in range(1, 1 + epochs):
                start_time = time.time()
                total_loss = []
                pred_list = []
                label_list = []
                self.perturbatorGNN.train()
                self.gnn.train()

                for i, data in enumerate(self.train_loader):
                    data = data.to(self.device)
                    labels = data.y
                    data_list = data.to_data_list()
                    normal_graphs = [g for g, l in zip(data_list, labels.tolist()) if l == 0]
                    abnormal_graphs = [g for g, l in zip(data_list, labels.tolist()) if l == 1]
                    optimizer.zero_grad()
                    zero = torch.tensor(0.0, device=self.device, requires_grad=True)
                    normal_consistency_loss = abnormal_consistency_loss = zero
                    consistency_loss = perturbator_kl_loss = prompt_diversity_loss = prompt_regularization_loss = abnormal_prompt_ce_loss = zero

                    if len(normal_graphs) > 0:
                        normal_data = Batch.from_data_list(normal_graphs).to(self.device)
                        normal_origin_emb = self.gnn(normal_data, self.prompt_type, None, None, pooling='add')
                        normal_origin_out = self.classifier(normal_origin_emb)
                        normal_origin_emb_before_perturbator = self.perturbatorGNN(normal_data, self.prompt_type, None,None, pooling=False)
                        att_log_logits = self.perturbator(normal_origin_emb_before_perturbator, normal_data.edge_index,normal_data.batch)
                        att = self.sampling(att_log_logits)
                        if is_undirected(normal_data.edge_index):
                            trans_idx, trans_val = transpose(normal_data.edge_index, att, None, None, coalesced=False)
                            trans_val_perm = self.reorder_like(trans_idx, normal_data.edge_index, trans_val)
                            edge_att = (att + trans_val_perm) / 2
                        else:
                            edge_att = att
                        normal_perturbator_emb = self.gnn(normal_data, self.prompt_type, None, edge_att, pooling='add')
                        normal_perturbator_out = self.classifier(normal_perturbator_emb)
                        r = self.fix_r
                        perturbator_kl_loss = (att * torch.log(att / r + 1e-6) + (1 - att) * torch.log((1 - att) / (1 - r + 1e-6) + 1e-6)).mean()

                        normal_origin_ce_loss = F.cross_entropy(normal_origin_out, normal_data.y.view(-1).long())
                        normal_perturbator_ce_loss = F.cross_entropy(normal_perturbator_out, normal_data.y.view(-1).long())
                        normal_consistency_loss = normal_origin_ce_loss + normal_perturbator_ce_loss
                        pred_list.extend(normal_origin_out.argmax(1).tolist())
                        label_list.extend(normal_data.y.view(-1).tolist())

                    if len(abnormal_graphs) > 0:
                        abnormal_data = Batch.from_data_list(abnormal_graphs).to(self.device)
                        abnormal_origin_emb = self.gnn(abnormal_data, self.prompt_type, None, None, pooling='add')
                        abnormal_origin_out = self.classifier(abnormal_origin_emb)

                        abnormal_prompt_emb = self.gnn(abnormal_data, self.prompt_type, self.abnormal_prompt, None, pooling='add')
                        abnormal_prompt_out = self.classifier(abnormal_prompt_emb)

                        abnormal_prompt_diversity_loss = self.abnormal_prompt.get_diversity_loss()
                        abnormal_prompt_regularization_loss = self.abnormal_prompt.get_regularization_loss()
                        self.abnormal_prompt.reset_loss()
                        num_graphs = abnormal_data.batch.max().item() + 1  # batch 中最大索引 +1 就是图数
                        prompt_diversity_loss = abnormal_prompt_diversity_loss / num_graphs
                        prompt_regularization_loss = abnormal_prompt_regularization_loss / num_graphs

                        abnormal_origin_ce_loss = F.cross_entropy(abnormal_origin_out, abnormal_data.y.view(-1).long())
                        abnormal_prompt_ce_loss = F.cross_entropy(abnormal_origin_out, abnormal_prompt_out.argmax(1))
                        abnormal_consistency_loss = abnormal_origin_ce_loss

                        pred_list.extend(abnormal_origin_out.argmax(1).tolist())
                        label_list.extend(abnormal_data.y.view(-1).tolist())



                    torch.set_printoptions(profile='full')

                    consistency_loss = normal_consistency_loss + abnormal_consistency_loss

                    loss = consistency_loss + self.l1 * perturbator_kl_loss + self.l2 * prompt_diversity_loss + self.l3 * abnormal_prompt_ce_loss
                    loss.backward()
                    optimizer.step()
                    total_loss.append(loss.item())

                train_loss = np.mean(total_loss)
                train_accuracy = metrics.accuracy_score(y_true=label_list, y_pred=pred_list)
                end_time = time.time()
                time_cost += end_time - start_time

                if epoch % 1 == 0:
                    self.perturbatorGNN.eval()
                    self.gnn.eval()
                    val_pred_list = []
                    val_label_list = []
                    val_score_list = []
                    val_total_loss = []
                    pred_list = []
                    label_list = []
                    score_list = []
                    total_loss = []
                    for i, data in enumerate(self.val_loader):
                        data = data.to(self.device)
                        origin_emb = self.gnn(data, self.prompt_type, None, None, pooling='add')
                        origin_out = self.classifier(origin_emb)
                        loss = F.cross_entropy(origin_out, data.y.view(-1).long())
                        val_pred_list.extend(origin_out.argmax(1).tolist())
                        val_label_list.extend(data.y.view(-1).tolist())
                        probs = F.softmax(origin_out, dim=1)
                        positive_probs = probs[:, 1].tolist()
                        val_score_list.extend(positive_probs)
                        val_total_loss.append(loss.item())

                    val_accuracy = metrics.accuracy_score(y_true=val_label_list, y_pred=val_pred_list)
                    val_auroc = metrics.roc_auc_score(y_true=val_label_list, y_score=val_score_list)
                    val_auprc = metrics.average_precision_score(val_label_list, val_score_list)
                    val_f1 = metrics.f1_score(val_label_list, val_pred_list, average='macro')
                    val_loss = np.mean(val_total_loss)

                    for i, data in enumerate(self.test_loader):
                        data = data.to(self.device)
                        origin_emb = self.gnn(data, self.prompt_type, None, None, pooling='add')
                        origin_out = self.classifier(origin_emb)
                        loss = F.cross_entropy(origin_out, data.y.view(-1).long())
                        pred_list.extend(origin_out.argmax(1).tolist())
                        label_list.extend(data.y.view(-1).tolist())
                        probs = F.softmax(origin_out, dim=1)
                        positive_probs = probs[:, 1].tolist()
                        score_list.extend(positive_probs)
                        total_loss.append(loss.item())

                    test_accuracy = metrics.accuracy_score(y_true=label_list, y_pred=pred_list)
                    test_auroc = metrics.roc_auc_score(y_true=label_list, y_score=score_list)
                    test_auprc = metrics.average_precision_score(label_list, score_list)
                    test_f1 = metrics.f1_score(label_list, pred_list, average='macro')
                    test_loss = np.mean(total_loss)

                    log_info = ''.join(['| epoch: {:4d} '.format(epoch),
                                        '| train_loss: {:7.5f}'.format(train_loss),
                                        '|   val_loss: {:7.5f}'.format(val_loss),
                                        ]
                                        )
                    self.logger.info(log_info)
                    if test_auroc > auroc:
                        auroc = test_auroc
                    if test_auprc > auprc:
                        auprc = test_auprc
                    if test_f1 > f1:
                        f1 = test_f1
            time_per_epoch = time_cost/epochs

        return auroc, auprc, f1, time_per_epoch


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run(args, seed):
    filename = f'log/{args.dataset_name}_{args.gnn_type}_{args.prompt_type}_{args.num_prompts}_{seed}.log'
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    logger = Logger(filename, formatter)
    set_random_seed(seed)
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    task = Task(args.dataset_name, args.gnn_type, args.num_layer, args.hidden_dim, device,
                    args.prompt_type, args.num_prompts, logger, args.l1,
                    args.l2, args.l3, args.fix_r, args.batch_size)
    test_auroc, test_auprc, test_f1, time_per_epoch = task.train(args.batch_size, epochs=args.epochs)

    print(f'test_auroc: {test_auroc}')
    print(f'test_auprc: {test_auprc}')
    print(f'test_f1: {test_f1}')
    print(f'average time cost per epoch: {time_per_epoch}')
    return test_auroc, test_auprc, test_f1, time_per_epoch


def print_metric(name, values):
    arr = np.array(values)
    μ = arr.mean()
    σ = arr.std(ddof=1)
    print(f"{name}: {μ:.4f} ± {σ:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Downstream task: graph-level anomaly detection')
    parser.add_argument('--dataset_name', type=str, default='AIDS', help='dataset name')
    parser.add_argument('--gnn_type', type=str, default='GIN', help='gnn type (default: GIN)')
    parser.add_argument('--num_layer', type=int, default=2, help='GNN layers (default: 2)')
    parser.add_argument('--hidden_dim', type=int, default=32, help='hidden_dim (default: 32)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU device ID (default: 0)')
    parser.add_argument('--prompt_type', type=str, default='AbnormalPrompt', help='Prompt methods')
    parser.add_argument('--num_prompts', type=int, default=10, help='num_prompts (default: 10)')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size for training (default: 16)')
    parser.add_argument('--epochs', type=int, default=200, help='epochs (default: 200)')
    parser.add_argument('--l1', type=float, default=1, help='param of controlling KL loss (default: 1)')
    parser.add_argument('--l2', type=float, default=1, help='param of prompt diversity loss (default: 1)')
    parser.add_argument('--l3', type=float, default=1, help='param of prompt expansion loss (default: 1)')
    parser.add_argument('--fix_r', type=float, default=0.7, help='param of r (default: 0.7)')
    args = parser.parse_args()

    test_auroc_list = []
    test_auprc_list = []
    test_f1_list = []
    time_list = []

    for seed in range(5):
        test_auroc, test_auprc, test_f1, time_per_epoch = run(args, seed)
        test_auroc_list.append(test_auroc)
        test_auprc_list.append(test_auprc)
        test_f1_list.append(test_f1)
        time_list.append(time_per_epoch)

    print('test_auroc_list:', test_auroc_list)
    print_metric('AUROC.avg', test_auroc_list)

    print('test_auprc_list:', test_auprc_list)
    print_metric('AUPRC.avg', test_auprc_list)

    print('test_f1_list:', test_f1_list)
    print_metric('F1.avg', test_f1_list)

    print('time_per_epoch:', time_list)
    print_metric('Time per epoch.avg', time_list)
