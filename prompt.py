import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.inits import glorot
from torch_geometric.utils import add_self_loops


class AbnormalPrompt(nn.Module):
    def __init__(self, dim_list, num_feature_anchors, num_structure_anchors):
        super(AbnormalPrompt, self).__init__()
        self.anchor_feature_prompt = nn.ParameterList([nn.Parameter(torch.Tensor(num_feature_anchors, dim)) for dim in dim_list])
        self.w_feature = nn.ModuleList([nn.Linear(dim, num_feature_anchors) for dim in dim_list])
        self.anchor_structure_prompt = nn.ParameterList([nn.Parameter(torch.Tensor(num_structure_anchors, dim)) for dim in dim_list])
        self.w_structure = nn.ModuleList([nn.Linear(2 * dim, num_structure_anchors) for dim in dim_list])
        self.reset_parameters()
        self.diversity_loss = 0.0
        self.regularization_loss = 0.0
        self.drop_ratio = 0.5

    def reset_parameters(self):
        for anchor in self.anchor_feature_prompt:
            glorot(anchor)

        for w in self.w_feature:
            w.reset_parameters()

        for anchor in self.anchor_structure_prompt:
            glorot(anchor)

        for w in self.w_structure:
            w.reset_parameters()

    def _pairwise_cos_sum(self, anchors: torch.Tensor) -> torch.Tensor:

        normed = F.normalize(anchors, p=2, dim=1)  # (k, d)
        sim_matrix = normed @ normed.t()  # (k, k)
        k = anchors.size(0)
        idx = torch.triu_indices(k, k, offset=1, device=anchors.device)
        pair_sims = sim_matrix[idx[0], idx[1]]+1
        return pair_sims.mean()

    def orthogonality_loss(self, anchors: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(anchors, p=2, dim=1)  # (k, d)
        sim_matrix = normed @ normed.t()  # (k, k)
        k = anchors.size(0)
        I = torch.eye(k, device=normed.device)
        loss_div = torch.norm(sim_matrix-I, p='fro')**2
        return loss_div

    def get_prompt(self, x, edge_index, layer):
        combined_x = torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=1)

        b_feature = F.softmax(F.leaky_relu(self.w_feature[layer](x)), dim=1)
        feature_prompt = b_feature.mm(self.anchor_feature_prompt[layer])

        b_structure = F.softmax(F.leaky_relu(self.w_structure[layer](combined_x)), dim=1)
        structure_prompt = b_structure.mm(self.anchor_structure_prompt[layer])

        div_feat = self.orthogonality_loss(self.anchor_feature_prompt[layer])
        div_strc = self.orthogonality_loss(self.anchor_structure_prompt[layer])
        self.diversity_loss = self.diversity_loss + div_feat + div_strc

        reg_feat = torch.norm(self.anchor_feature_prompt[layer], p=1)
        reg_strc = torch.norm(self.anchor_structure_prompt[layer], p=1)
        self.regularization_loss = self.regularization_loss + reg_feat + reg_strc

        return feature_prompt, structure_prompt

    def get_diversity_loss(self):
        return self.diversity_loss

    def get_regularization_loss(self):
        return self.regularization_loss

    def reset_loss(self):
        self.diversity_loss = 0.0
        self.regularization_loss = 0.0

    def print_prompt(self):
        for name, param in self.anchor_feature_prompt.named_parameters():
            print(f"Name: {name}, Shape: {param.shape}, Device: {param.device}")
            print(param)

        for name, param in self.anchor_structure_prompt.named_parameters():
            print(f"Name: {name}, Shape: {param.shape}, Device: {param.device}")
            print(param)
