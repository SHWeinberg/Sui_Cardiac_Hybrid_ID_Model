"""Float64 FNN for the junction flow maps; module names match shipped checkpoints."""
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
