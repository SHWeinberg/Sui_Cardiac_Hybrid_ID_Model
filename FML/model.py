"""Feed-forward flow-map network (FNN) for the aligned Ctrl-now contract.

QoI history has ``M+1`` samples and Ctrl history has ``M+2`` samples. The last
Ctrl sample is the known target-time input for the next QoI prediction:

    input   [qoi.reshape(B, -1), ctrl.reshape(B, -1)], NUM_QOI*(M+1) + NUM_CTRL*(M+2) values
    hidden  Linear -> ReLU for every width of HIDDEN_LAYER_SIZES (4 x 80)
    output  Linear(80, NUM_QOI) = the next QoI sample, returned as [B, NUM_QOI, 1]

Importing this module sets the torch default dtype to float64: nn.Linear creates
its parameters in the default dtype, the published checkpoints and the data
tensors are float64, and utils.py and the evaluation import this module before
any model, optimiser or tensor exists.

The layer creation order and the module names (hidden_layers.0/2/4/6 and
fc_delta_out) are those of the published checkpoints, so the same torch seed
gives the same initial weights and every checkpoint loads with its keys.
"""
import torch
import torch.nn as nn

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)


class FNN(nn.Module):
    """FNN(config): reads config.NUM_QOI, NUM_MEMORY, NUM_CTRL and HIDDEN_LAYER_SIZES."""

    def __init__(self, config):
        super().__init__()
        self.num_qoi = config.NUM_QOI
        self.num_memory = config.NUM_MEMORY
        self.num_ctrl = config.NUM_CTRL
        if self.num_ctrl <= 0:
            raise ValueError("the flow map needs Ctrl input (NUM_CTRL > 0)")

        qoi_history_len = self.num_memory + 1
        ctrl_history_len = self.num_memory + 2
        input_dim = (
            self.num_qoi * qoi_history_len
            + self.num_ctrl * ctrl_history_len
        )

        layers = []
        in_features = input_dim
        for width in config.HIDDEN_LAYER_SIZES:
            layers.append(nn.Linear(in_features, width))
            layers.append(nn.ReLU())
            in_features = width

        # Module names of the published checkpoints (training, evaluation and the tissue solvers).
        self.hidden_layers = nn.Sequential(*layers)
        self.fc_delta_out = nn.Linear(in_features, self.num_qoi)

    def forward(self, qoi_history: torch.Tensor,
                ctrl_history: torch.Tensor) -> torch.Tensor:
        """qoi_history [B, NUM_QOI, M+1], ctrl_history [B, NUM_CTRL, M+2] -> next QoI sample [B, NUM_QOI, 1]."""
        batch_size = qoi_history.shape[0]
        qoi_history_len = self.num_memory + 1
        ctrl_history_len = self.num_memory + 2
        if qoi_history.shape[1:] != (self.num_qoi, qoi_history_len):
            raise ValueError(
                f"qoi_history shape {qoi_history.shape} does not match "
                f"[*, {self.num_qoi}, {qoi_history_len}]"
            )
        if ctrl_history is None:
            raise ValueError("ctrl_history is required")
        if ctrl_history.shape[1:] != (self.num_ctrl, ctrl_history_len):
            raise ValueError(
                f"ctrl_history shape {ctrl_history.shape} does not match "
                f"[*, {self.num_ctrl}, {ctrl_history_len}]"
            )

        parts = [qoi_history.reshape(batch_size, -1),
                 ctrl_history.reshape(batch_size, -1)]
        nn_out = self.fc_delta_out(self.hidden_layers(torch.cat(parts, dim=1)))
        return nn_out.unsqueeze(-1)
