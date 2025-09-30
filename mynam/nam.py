import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from typing import List, Sequence, Union


class ExU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, use_spectral_norm: bool = False):
        super(ExU, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(in_dim, out_dim))
        self.bias = nn.Parameter(torch.Tensor(in_dim))
        self.use_spectral_norm = use_spectral_norm
        self.init_params()

    def init_params(self):
        # Initialize IN-PLACE; do not overwrite Parameters with plain Tensors
        nn.init.normal_(self.weight, mean=0, std=0.5)
        nn.init.normal_(self.bias, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, in_dim]
        weight = self.weight
        if self.use_spectral_norm:
            # Apply spectral normalization to weight during forward pass
            weight = spectral_norm(nn.Linear(self.weight.shape[0], self.weight.shape[1]), name='weight').weight
            weight.data = self.weight.data
            weight = spectral_norm._spectral_norm(weight, 'weight', 1)
        
        out = torch.matmul((x - self.bias), torch.exp(weight))  # [B, out_dim]
        out = F.relu(out)
        return out


class ReLU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, use_spectral_norm: bool = False):
        super(ReLU, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        if use_spectral_norm:
            self.linear = spectral_norm(self.linear)
        self.init_params()

    def init_params(self):
        # Access the actual weight parameter (might be wrapped by spectral norm)
        weight = getattr(self.linear, 'weight_orig', self.linear.weight)
        nn.init.xavier_uniform_(weight)
        nn.init.normal_(self.linear.bias, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        out = F.relu(out)
        return out


class FeatureNet(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes: Sequence[int], dropout_rate: float = 0.2, 
                 use_exu: bool = True, use_spectral_norm: bool = False):
        super(FeatureNet, self).__init__()
        assert len(hidden_sizes) >= 1, "hidden_sizes must have at least one element"
        layers: List[nn.Module] = [
            ExU(in_dim, hidden_sizes[0], use_spectral_norm) if use_exu else ReLU(in_dim, hidden_sizes[0], use_spectral_norm)
        ]
        input_size = hidden_sizes[0]
        for s in hidden_sizes[1:]:
            layers.append(ReLU(input_size, s, use_spectral_norm))
            layers.append(nn.Dropout(dropout_rate))
            input_size = s
        
        final_layer = nn.Linear(input_size, 1, bias=False)
        if use_spectral_norm:
            final_layer = spectral_norm(final_layer)
        layers.append(final_layer)
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns scalar contribution per example: [B, 1]
        return self.layers(x)


class NAM(nn.Module):
    """
    NAM with support for multi-dimensional features.

    feature_indices:
      - int: backwards compatible mode, each input column is one feature
      - List[List[int]]: each inner list are column indices forming one feature
        (e.g., all one-hot columns for 'workclass' grouped together)
    """
    def __init__(
        self,
        feature_indices: Union[int, Sequence[Sequence[int]]],
        hidden_sizes: Sequence[int],
        dropout_rate: float = 0.2,
        feature_dropout: float = 0.0,
        use_exu: bool = False,
        use_spectral_norm: bool = False,
        feature_names = None
    ):
        super(NAM, self).__init__()

        # Build feature index groups
        if isinstance(feature_indices, int):
            # Each column is its own feature
            n_cols = feature_indices
            self.feature_indices: List[List[int]] = [[i] for i in range(n_cols)]
        else:
            self.feature_indices = [list(map(int, idxs)) for idxs in feature_indices]

        self.n_features = len(self.feature_indices)

        # One FeatureNet per (possibly multi-dim) feature
        feature_nets = [
            FeatureNet(in_dim=len(idxs), hidden_sizes=hidden_sizes, dropout_rate=dropout_rate, 
                      use_exu=use_exu, use_spectral_norm=use_spectral_norm)
            for idxs in self.feature_indices
        ]
        self.feature_nets = nn.ModuleList(feature_nets)
        self.feature_drop = nn.Dropout(feature_dropout)
        self.bias = nn.Parameter(torch.zeros(1,), requires_grad=True)
        
        self.feature_names = feature_names

    def forward(self, x: torch.Tensor):
        """
        x: [B, D] where D = total number of columns
        Returns:
          out: [B,] sigmoid probability
          y:   [B, n_features] per-feature contributions before final sum
        """
        device = x.device
        
        if x.dim() == 1:
            x = x.unsqueeze(0)  # add batch dimension if missing
        
        contribs: List[torch.Tensor] = []
        for i, idxs in enumerate(self.feature_indices):
            col_idx = torch.as_tensor(idxs, device=device, dtype=torch.long)
            xi = x[:, col_idx]  # [B, k_i]
            o = self.feature_nets[i](xi)               # [B, 1]
            contribs.append(o)

        contribs_cat = torch.cat(contribs, dim=1)  # [B, n_features]
        contribs_cat = self.feature_drop(contribs_cat)
        out = torch.sum(contribs_cat, dim=-1) + self.bias  # [B,]
        # out = torch.sigmoid(out)
        return out, contribs_cat