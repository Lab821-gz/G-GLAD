import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import global_mean_pool, global_add_pool, MessagePassing, inits
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.utils import add_self_loops, degree


class GCNConv(MessagePassing):
    def __init__(self, input_dim, output_dim):
        super(GCNConv, self).__init__(aggr='add')
        self.lin = Linear(input_dim, output_dim, bias=False, weight_initializer='glorot')
        self.bias = nn.Parameter(torch.empty(output_dim))

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()
        inits.zeros(self.bias)

    def forward(self, x, edge_index, feature_prompt=None, structure_prompt=None):

        N = x.size(0)
        E_orig = edge_index.size(1)
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
        E_new = edge_index.size(1)

        edge_attr = False
        if structure_prompt is not None or feature_prompt is not None:
            in_dim = x.size(1)
            device = x.device

            edge_attr = torch.ones(E_new, in_dim, device=device)

            if structure_prompt is not None:
                assert structure_prompt.size() == (E_orig, in_dim), \
                    f"structure_prompt must be ({E_orig},{in_dim})"
                edge_attr[:E_orig] = structure_prompt

            if feature_prompt is not None:
                assert feature_prompt.size() == (N, in_dim), \
                    f"feature_prompt must be ({N},{in_dim})"
                edge_attr[E_orig:] = feature_prompt

        # Compute normalization
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        out = self.propagate(edge_index, size=(x.size(0), x.size(0)), x=x, norm=norm, edge_attr=edge_attr)

        out = out + self.bias
        return out

    def message(self, x_j, norm, edge_attr):
        if isinstance(edge_attr, torch.Tensor):
            m = x_j + edge_attr
        else:
            m = x_j

        m = self.lin(m)  # -> [num_edges, out_dim]

        return norm.view(-1, 1) * m


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, drop_ratio=0.5):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.drop_ratio = drop_ratio

    def forward(self, data, prompt_type=None, prompt=None, pooling=False):
        assert pooling in ['mean', 'target', False]
        x, edge_index, batch = data.x, data.edge_index, data.batch

        feature_prompt, structure_prompt = (None, None)
        if prompt_type in ['AbnormalPrompt'] and prompt is not None:
            feature_prompt, structure_prompt = prompt.get_prompt(x, edge_index, layer=0)

        x = self.conv1(x, edge_index, feature_prompt, structure_prompt)
        x = F.relu(x)
        x = F.dropout(x, p=self.drop_ratio, training=self.training)

        feature_prompt, structure_prompt = (None, None)
        if prompt_type in ['AbnormalPrompt'] and prompt is not None:
            feature_prompt, structure_prompt = prompt.get_prompt(x, edge_index, layer=1)

        x = self.conv2(x, edge_index, feature_prompt, structure_prompt)

        if pooling == 'mean':
            # Subgraph pooling to obtain the graph embeddings
            graph_emb = global_mean_pool(x, batch.long())
        elif pooling == 'target':
            # Extract the embedding of target nodes as the graph embeddings
            graph_emb = x[data.ptr[:-1] + data.target_node]
        else:
            graph_emb = x

        return graph_emb


class GINConv(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super(GINConv, self).__init__(aggr="add")

        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                 nn.BatchNorm1d(hidden_dim),
                                 nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim))
        self.eps = nn.Parameter(torch.Tensor([0]))
        self.mode = None

    def forward(self, x, edge_index, feature_prompt=None, structure_prompt=None, perturbator_edge_atten=None):

        edge_attr = False
        if structure_prompt is not None or feature_prompt is not None:
            N = x.size(0)
            E_orig = edge_index.size(1)

            edge_index, _ = add_self_loops(edge_index, num_nodes=N)
            E_new = edge_index.size(1)

            self.mode = 'prompt'
            in_dim = x.size(1)
            device = x.device

            edge_attr = torch.ones(E_new, in_dim, device=device)

            if structure_prompt is not None:
                assert structure_prompt.size() == (E_orig, in_dim), \
                    f"structure_prompt must be ({E_orig},{in_dim})"
                edge_attr[:E_orig] = structure_prompt

            if feature_prompt is not None:
                assert feature_prompt.size() == (N, in_dim), \
                    f"feature_prompt must be ({N},{in_dim})"
                edge_attr[E_orig:] = feature_prompt
        elif perturbator_edge_atten is not None:
            edge_attr = perturbator_edge_atten
            self.mode = 'perturbator'

        out = self.mlp((1 + self.eps) * x + self.propagate(edge_index, x=x, edge_attr=edge_attr))
        return out

    def message(self, x_j, edge_attr):
        if edge_attr is not False and self.mode == 'prompt':
            return F.relu(x_j + edge_attr)
        elif edge_attr is not False and self.mode == 'perturbator':
            return F.relu(x_j * edge_attr)
        else:
            return F.relu(x_j)

    def update(self, aggr_out):
        return aggr_out


class GIN(nn.Module):
    def __init__(self, num_layer, input_dim, hidden_dim, drop_ratio=0.5):
        super(GIN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        self.convs.append(GINConv(input_dim=input_dim, hidden_dim=hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        for layer in range(num_layer - 1):
            self.convs.append(GINConv(input_dim=hidden_dim, hidden_dim=hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, data, prompt_type=None, prompt=None, perturbator_edge_atten=None, pooling=False):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        h_list = [x]

        for layer in range(self.num_layer):
            feature_prompt, structure_prompt = (None, None)
            if prompt_type in ['AbnormalPrompt'] and prompt is not None:
                feature_prompt, structure_prompt = prompt.get_prompt(x, edge_index, layer=layer)
            x = self.convs[layer](h_list[layer], edge_index, feature_prompt, structure_prompt, perturbator_edge_atten)
            x = self.batch_norms[layer](x)

            if layer == self.num_layer - 1:
                x = F.dropout(x, self.drop_ratio, training=self.training)
            else:
                x = F.dropout(F.relu(x), self.drop_ratio, training=self.training)

            h_list.append(x)

        node_emb = h_list[-1]
        if pooling == 'mean':
            graph_emb = global_mean_pool(node_emb, batch)
            return graph_emb
        elif pooling == 'add':
            graph_emb = global_add_pool(node_emb, batch)
            return graph_emb

        return node_emb
