"""
Training utilities for Flow Map Learning (FML).

Every NPZ holds aligned Ctrl-now bursts: QoI [N, Q, L] and Ctrl [N, C, L+1]
start at the same time, and Ctrl has one more sample than QoI.  The extra
sample is the known target-time input of the flow map.

Contains: logging, NPZ loading, the device-resident batch loader, the model /
optimizer / loss builders, the recurrent training step, the train / validate
epochs, the collapse-guard recovery, resume, checkpoints and the completion
manifest.  train.py is the only caller.

What makes a run bit-reproducible (same torch version, device and thread
count), and must not change:
  * float64 throughout: model.py sets the torch default dtype at import, and
    the NPZ arrays are read as float64;
  * one torch.randperm(N, device=DEVICE) per epoch; batches of BATCH_SIZE in
    that order, the last partial batch kept;
  * loss = mean over the recurrent steps of the MSE of the predicted QoI; the
    gradient flows through the predicted QoI history, the Ctrl history is the
    true one (teacher forcing);
  * clip_grad_norm_(CLIP_GRAD_NORM) before every Adam step;
  * epoch training loss = device float64 sum of the batch losses / number of
    batches.
"""
import copy
import hashlib
import json
import os
import re
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler

from config import Config
from model import DTYPE, FNN


# ===== Loss function =====

def build_criterion() -> nn.Module:
    return nn.MSELoss()


# ===== Logging =====

def setup_logging(config: Config) -> str:
    """Create LOG_DIR and return this run's log file (one file per run).

    The model tag is part of the name: replicate runs of one shape start within
    the same second, and write_log appends, so without it several runs would
    interleave into one file.
    """
    os.makedirs(config.LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filepath = config.training_log_path(timestamp)
    print(f"Logging to: {log_filepath}")
    return log_filepath


def write_log(log_filepath: str, message: str, console_print: bool = False):
    entry = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    try:
        with open(log_filepath, 'a') as f:
            f.write(entry + '\n')
        if console_print:
            print(entry)
    except Exception as e:
        print(f"Log write error ({log_filepath}): {e}")
        if console_print:
            print(entry)


def log_configuration(log_filepath: str, config: Config):
    write_log(log_filepath, "=== TRAINING LOG ===")
    write_log(log_filepath, "--- Training Configuration ---")
    # Every Config field (recipe, knobs, folders, names) is an instance attribute.
    for key, value in vars(config).items():
        write_log(log_filepath, f"  {key}: {value}")
    write_log(log_filepath, "  CTRL_CONTRACT: aligned Ctrl length = QoI length + 1")
    write_log(log_filepath, "--- Training loop ---")
    write_log(log_filepath,
              f"  data resident on {config.DEVICE}; one torch.randperm per epoch, "
              f"batches of <= {config.BATCH_SIZE}")
    write_log(log_filepath,
              f"  Adam LR: {config.LEARNING_RATE:g} | ExponentialLR gamma/epoch: "
              f"{config.LR_GAMMA:g} | clip_grad_norm: {config.CLIP_GRAD_NORM:g}")
    write_log(log_filepath,
              f"  COLLAPSE_GUARD: factor={config.COLLAPSE_GUARD_FACTOR:g}, "
              f"patience={config.COLLAPSE_GUARD_PATIENCE} epochs")
    write_log(log_filepath, f"  DEVICE: {config.DEVICE}"
              + (f" ({torch.cuda.get_device_name(config.DEVICE)})"
                 if config.DEVICE.type == "cuda" else "")
              + f" | torch threads: {torch.get_num_threads()}")
    write_log(log_filepath,
              f"  host: {os.uname().nodename} | SLURM_JOB_ID: "
              f"{os.environ.get('SLURM_JOB_ID', 'none')} | MPS pipe: "
              f"{os.environ.get('CUDA_MPS_PIPE_DIRECTORY', 'none')}")
    write_log(log_filepath, "------------------------------")
    write_log(log_filepath, "--- Training Start ---")


# ===== Data loading =====

def load_data(config: Config, log_filepath: str,
              is_validation: bool = False):
    """Load the training or validation NPZ (both are required)."""
    path = config.VAL_FILE if is_validation else config.TRAIN_FILE
    write_log(log_filepath, f"Loading {'validation' if is_validation else 'training'} NPZ: {path}")
    return load_npz_bursts(path, config, as_training=not is_validation)


def load_npz_bursts(npz_path: str, config: Config, as_training: bool):
    """Load an NPZ burst file (QoI [N,Q,L], Ctrl [N,C,L+1]).

    History in [:, :, :M+1] (QoI) and [:, :, :M+2] (Ctrl); the recurrent
    target in the remainder, returned as future QoI stacked over future Ctrl
    ([N, Q+C, n_rec]).

    as_training=True  -> exactly config.NUM_RECURRENT target steps.
    as_training=False -> exactly config.NUM_VAL_RECURRENT target steps.
    """
    data = np.load(npz_path)
    required = {"qoi", "ctrl", "dt_ms"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(
            f"{npz_path} is an unsupported NPZ; missing {sorted(missing)}. "
            "Regenerate it with the current data generator."
        )
    data_dt = float(np.asarray(data["dt_ms"]).item())
    if not np.isclose(data_dt, config.dt, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"NPZ dt={data_dt} ms does not match configured dt={config.dt} ms"
        )

    qoi_all = torch.tensor(data['qoi'], dtype=DTYPE)

    total_len = qoi_all.shape[2]
    n_rec = total_len - config.NUM_MEMORY - 1
    if n_rec <= 0:
        raise ValueError(
            f"burst length {total_len} too short for memory {config.NUM_MEMORY} "
            f"in {npz_path}")
    expected_n_rec = (
        config.NUM_RECURRENT if as_training else config.NUM_VAL_RECURRENT
    )
    if n_rec != expected_n_rec:
        split = "training" if as_training else "validation"
        raise ValueError(
            f"{split} NPZ gives {n_rec} recurrent steps but expected "
            f"{expected_n_rec}; regenerate {npz_path} with the current "
            f"fixed-step dataset configuration")
    if "num_memory" in data.files:
        data_nm = int(np.asarray(data["num_memory"]).item())
        if data_nm != config.NUM_MEMORY:
            raise ValueError(
                f"NPZ num_memory={data_nm} does not match "
                f"NUM_MEMORY={config.NUM_MEMORY}"
            )
    if "mesh_idx" in data.files:
        data_mesh = int(np.asarray(data["mesh_idx"]).item())
        if data_mesh != config.MESH_IDX:
            raise ValueError(
                f"NPZ mesh_idx={data_mesh} does not match MESH_IDX="
                f"{config.MESH_IDX}: {npz_path}"
            )
    if "gj_coupling" in data.files:
        data_gj = str(np.asarray(data["gj_coupling"]).item()).lower()
        if data_gj != str(config.GJ_COUPLING).lower():
            raise ValueError(
                f"NPZ gj_coupling={data_gj!r} does not match GJ_COUPLING="
                f"{config.GJ_COUPLING!r}: {npz_path}"
            )
    if "num_recurrent" in data.files:
        data_nrec = int(np.asarray(data["num_recurrent"]).item())
        if data_nrec != n_rec:
            raise ValueError(
                f"NPZ metadata num_recurrent={data_nrec} does not match "
                f"its burst shape ({n_rec} recurrent steps)"
            )

    qoi_hist   = qoi_all[:, :, :config.NUM_MEMORY + 1]
    future_qoi = qoi_all[:, :, config.NUM_MEMORY + 1:
                                config.NUM_MEMORY + 1 + n_rec]

    ctrl_all = torch.tensor(data['ctrl'], dtype=DTYPE)
    if ctrl_all.shape[1] != config.NUM_CTRL:
        raise ValueError(
            f"NPZ has {ctrl_all.shape[1]} Ctrl channels; config expects {config.NUM_CTRL}"
        )
    if (ctrl_all.shape[0] != qoi_all.shape[0]
            or ctrl_all.shape[2] != total_len + 1):
        raise ValueError(
            f"Ctrl must be one sample longer than QoI; got "
            f"qoi={tuple(qoi_all.shape)}, ctrl={tuple(ctrl_all.shape)}"
        )
    ctrl_hist = ctrl_all[:, :, :config.NUM_MEMORY + 2]
    future_ctrl = ctrl_all[:, :, config.NUM_MEMORY + 2:
                                  config.NUM_MEMORY + 2 + n_rec]
    future_tgt = torch.cat([future_qoi, future_ctrl], dim=1)

    return {
        'qoi_hist': qoi_hist,
        'ctrl_hist': ctrl_hist,
        'future_tgt': future_tgt,
        'n_rec': None if as_training else n_rec,
    }


def _torch_load(path: str, config: Config):
    return torch.load(path, map_location=config.DEVICE, weights_only=True)


class ResidentBatchLoader:
    """The whole training set on one device, served as shuffled batches.

    Iterating yields (qoi, ctrl, target) batches; `len()` is the number of
    batches, and the last partial batch is kept.  Every tensor is made
    contiguous and copied to `device` once; an epoch then costs one
    torch.randperm on `device` (the CUDA generator on a GPU, the CPU one on the
    CPU; both seeded by torch.manual_seed) plus one `index_select` per tensor
    and batch.
    """

    def __init__(self, tensors, batch_size: int, device):
        self.tensors = tuple(t.contiguous().to(device) for t in tensors)
        self.num_samples = int(self.tensors[0].shape[0])
        if any(int(t.shape[0]) != self.num_samples for t in self.tensors):
            raise ValueError("resident tensors differ in their sample count")
        self.batch_size = int(batch_size)
        self.device = device

    def __len__(self) -> int:
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def nbytes(self) -> int:
        return sum(t.element_size() * t.numel() for t in self.tensors)

    def __iter__(self):
        perm = torch.randperm(self.num_samples, device=self.device)
        for start in range(0, self.num_samples, self.batch_size):
            index = perm[start:start + self.batch_size]
            yield tuple(t.index_select(0, index) for t in self.tensors)


def create_resident_loader(qoi_history: torch.Tensor,
                           ctrl_history: torch.Tensor,
                           future_targets: torch.Tensor,
                           config: Config) -> ResidentBatchLoader:
    """Packing order [qoi, ctrl, target], unpacked in this order by train_epoch."""
    return ResidentBatchLoader((qoi_history, ctrl_history, future_targets),
                               config.BATCH_SIZE, config.DEVICE)


def burst_data_to_device(data, device):
    """Move every tensor of a burst dict (load_npz_bursts layout) to `device`
    once, so validate_epoch's per-epoch .to(DEVICE) becomes a no-op."""
    return {key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in data.items()}


# ===== Model / optimizer builders =====

def build_model(config: Config, log_filepath: str) -> nn.Module:
    """The FNN flow map, initialised on the CPU (seeded) and moved to DEVICE."""
    model = FNN(config)
    model = model.to(config.DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_log(log_filepath, f"Model type: {config.MODEL_TYPE}")
    write_log(log_filepath, f"Model initialized -- {n_params} trainable parameters.")
    write_log(log_filepath, f"Model architecture:\n{model}")
    return model


def build_optimizer_scheduler(model: nn.Module, config: Config):
    """Adam (default betas and eps) + exponential LR decay per epoch."""
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=config.LR_GAMMA)
    return optimizer, scheduler


def recover_from_collapse(model: nn.Module, optimizer, scheduler,
                          config: Config, log_filepath: str,
                          epoch: int, train_loss: float,
                          best_train: float) -> float:
    """Reload the best_train weights, halve the LR and reset Adam's moments.

    Called by the collapse guard in train.py when the training loss has stayed
    far above its best for COLLAPSE_GUARD_PATIENCE epochs.  A collapsed
    (dead-ReLU) network has zero gradient and cannot recover on its own; the
    halved LR makes a repeat of the loss spike that caused it less likely.
    Returns the new LR (the current one when there is no best_train file).
    """
    path = config.checkpoint_path('best_train')
    if not os.path.isfile(path):
        write_log(log_filepath,
                  f"Collapse guard: no best_train checkpoint at {path}; "
                  "cannot recover.")
        return optimizer.param_groups[0]['lr']
    model.load_state_dict(torch.load(path, map_location=config.DEVICE,
                                     weights_only=True))
    new_lr = 0.5 * optimizer.param_groups[0]['lr']
    # Reset Adam (its second-moment estimate was inflated by the spike) but
    # keep the schedule: ExponentialLR multiplies base_lrs by gamma^epoch, so
    # scale base_lrs and let it continue from the same step count.
    optimizer.state.clear()
    for group in optimizer.param_groups:
        group['lr'] = new_lr
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [0.5 * b for b in scheduler.base_lrs]
    write_log(
        log_filepath,
        f"Collapse guard at epoch {epoch}: train loss {train_loss:.3e} is "
        f">{config.COLLAPSE_GUARD_FACTOR:g}x the best {best_train:.3e}; "
        f"reloaded {os.path.basename(path)}, reset Adam, LR -> {new_lr:.3e}.",
    )
    return new_lr


def load_latest_training_checkpoint(model: nn.Module, optimizer,
                                    scheduler, config: Config,
                                    log_filepath: str):
    """Resume from the newest periodic checkpoint when RESUME_TRAINING is on.

    The checkpoint holds no RNG state: a resumed run re-seeds, so its batch
    order restarts from the seed (resumed runs are reproducible, but they do
    not continue the batch order of an uninterrupted run).
    """
    defaults = (0, {'train': float('inf'), 'val': float('inf')}, [], [])
    if not config.RESUME_TRAINING:
        return defaults
    # <name>_epoch<N>.pth, as written by config.checkpoint_path(f"epoch{N}").
    pattern = re.compile(rf"^{re.escape(config.MODEL_NAME)}_epoch(\d+)\.pth$")
    candidates = []
    for filename in os.listdir(config.MODEL_DIR):
        match = pattern.match(filename)
        if match:
            candidates.append((int(match.group(1)), filename))
    if not candidates:
        write_log(log_filepath, "Resume requested; no periodic checkpoint found.")
        return defaults
    _, filename = max(candidates)
    path = os.path.join(config.MODEL_DIR, filename)
    checkpoint = _torch_load(path, config)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = int(checkpoint['epoch'])
    best_losses = {
        'train': float(checkpoint.get('best_train_loss', float('inf'))),
        'val': float(checkpoint.get('best_val_loss', float('inf'))),
    }
    train_history = list(checkpoint.get('train_loss_history', []))
    val_history = list(checkpoint.get('val_loss_history', []))
    write_log(log_filepath, f"Resumed training at epoch {start_epoch}: {path}")
    return start_epoch, best_losses, train_history, val_history


def reconcile_best_val_on_resume(model: nn.Module, config: Config,
                                 log_filepath: str, best_losses,
                                 val_loss_fn) -> None:
    """Make best_losses['val'] describe the best_val file actually on disk.

    best_val.pth is written on every improvement, the periodic checkpoint
    only every CHECKPOINT_EPOCH_INTERVAL epochs.  A run stopped between the
    two (time limit, requeue) leaves a best_val file better than the
    checkpoint's record, and the resumed run would overwrite it with the
    first model that beats that record.  The file is therefore re-scored with
    `val_loss_fn`, and its score is kept when it is lower.
    """
    path = config.checkpoint_path('best_val')
    if not os.path.isfile(path):
        return
    scratch = copy.deepcopy(model)
    scratch.load_state_dict(_torch_load(path, config))
    file_val = val_loss_fn(scratch)
    del scratch
    if not np.isfinite(file_val):
        return
    if file_val < best_losses['val']:
        write_log(log_filepath,
                  f"Resume: best_val file scores {file_val:.10f} < checkpoint "
                  f"record {best_losses['val']:.10f}; keeping the file and "
                  f"its score as the best.")
        best_losses['val'] = file_val
    else:
        write_log(log_filepath,
                  f"Resume: best_val file scores {file_val:.10f} "
                  f"(checkpoint record {best_losses['val']:.10f}).")


# ===== Training logic =====

def run_recurrent_steps(model: nn.Module,
                        initial_qoi_hist: torch.Tensor,
                        future_targets: torch.Tensor,
                        num_recurrent_steps: int,
                        criterion: nn.Module,
                        config: Config,
                        is_training: bool,
                        initial_ctrl_hist: torch.Tensor) -> torch.Tensor:
    """Recurrent rollout over num_recurrent_steps; returns the mean step loss.

    future_targets is [B, Q+C, T]: the future QoI stacked over the future
    Ctrl.  The QoI history advances with the predictions (the gradient flows
    through them in training; detached in validation), the Ctrl history with
    the true future Ctrl.  The Ctrl history has M+2 entries; the last one is
    the target-time Ctrl.
    """
    current_qoi_hist = initial_qoi_hist.clone()
    current_ctrl_hist = initial_ctrl_hist.clone()
    step_losses = []

    for t in range(num_recurrent_steps):
        pred = model(current_qoi_hist, current_ctrl_hist)                 # [B, Q, 1]
        target_qoi = future_targets[:, :config.NUM_QOI, t]               # [B, Q]
        step_losses.append(criterion(pred.squeeze(-1), target_qoi))

        # --- Update History for Next Step ---
        pred_for_hist = pred if is_training else pred.detach()
        current_qoi_hist = torch.cat(
            [current_qoi_hist[:, :, 1:], pred_for_hist], dim=2
        )

        next_ctrl = future_targets[:, config.NUM_QOI:, t]
        current_ctrl_hist = torch.cat(
            [current_ctrl_hist[:, :, 1:], next_ctrl.unsqueeze(-1)], dim=2
        )

    return torch.stack(step_losses).mean()


def train_epoch(model: nn.Module, loader: ResidentBatchLoader,
                optimizer: optim.Optimizer, criterion: nn.Module,
                config: Config) -> float:
    """Run a single training epoch; returns the mean of the batch losses.

    The batch losses are summed as a device tensor and read back once per
    epoch: a per-batch .item() would force a host-device sync every batch.
    The float64 sum is the same IEEE sequence of additions as a Python float
    accumulation, so the epoch loss does not depend on this choice.
    """
    model.train()
    running_loss = None

    for qoi_batch, ctrl_batch, tgt_batch in loader:
        optimizer.zero_grad()
        loss = run_recurrent_steps(
            model, qoi_batch, tgt_batch,
            config.NUM_RECURRENT, criterion, config, is_training=True,
            initial_ctrl_hist=ctrl_batch
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.CLIP_GRAD_NORM
        )
        optimizer.step()
        batch_loss = loss.detach()
        running_loss = batch_loss if running_loss is None else running_loss + batch_loss

    if running_loss is None:
        raise RuntimeError("training loader yielded no batches")
    return running_loss.item() / len(loader)


def validate_epoch(model: nn.Module, val_data, criterion: nn.Module,
                   config: Config) -> float:
    """Validation loss: all validation bursts at once, NUM_VAL_RECURRENT steps.

    val_data is a dict with keys: qoi_hist, ctrl_hist, future_tgt, n_rec
    """
    model.eval()

    qoi_dev = val_data['qoi_hist'].to(config.DEVICE)
    tgt_dev = val_data['future_tgt'].to(config.DEVICE)
    n_rec   = val_data['n_rec']
    ctrl_dev = val_data['ctrl_hist'].to(config.DEVICE)

    with torch.no_grad():
        loss = run_recurrent_steps(
            model, qoi_dev, tgt_dev,
            n_rec, criterion, config, is_training=False,
            initial_ctrl_hist=ctrl_dev
        )
    return loss.item()


# ===== Checkpointing =====

def _atomic_torch_save(payload, path: str) -> None:
    """Write a checkpoint atomically, so a concurrent reader never sees half a file."""
    temporary = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json_save(payload, path: str) -> None:
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w") as stream:
        json.dump(payload, stream)
    os.replace(temporary, path)


def reconcile_best_train_on_resume(config: Config, log_filepath: str,
                                   best_losses) -> None:
    """Make best_losses['train'] no worse than the best_train file on disk.

    The epoch training loss cannot be recomputed (it depends on the shuffle
    and the optimizer path), so save_checkpoint_and_best records it in the
    <model>_best_train.json sidecar next to every best_train.pth.  Without a
    readable sidecar the checkpoint record is kept.
    """
    path = config.best_train_sidecar_path()
    if not os.path.isfile(config.checkpoint_path('best_train')):
        return
    try:
        with open(path) as stream:
            side = json.load(stream)
        file_loss = float(side['loss'])
    except (OSError, ValueError, KeyError, TypeError):
        write_log(log_filepath, "Resume: no readable best_train sidecar; "
                  f"keeping the checkpoint record {best_losses['train']:.10f}.")
        return
    if np.isfinite(file_loss) and file_loss < best_losses['train']:
        write_log(log_filepath,
                  f"Resume: best_train file (epoch {side.get('epoch', '?')}) "
                  f"scored {file_loss:.10f} < checkpoint record "
                  f"{best_losses['train']:.10f}; keeping the file and its score.")
        best_losses['train'] = file_loss
    else:
        write_log(log_filepath,
                  f"Resume: best_train sidecar {file_loss:.10f} "
                  f"(checkpoint record {best_losses['train']:.10f}).")


def save_checkpoint_and_best(epoch, model, optimizer, scheduler,
                             train_loss, val_loss,
                             best_losses, config, log_filepath,
                             train_loss_history, val_loss_history):
    """best_train / best_val on a strict improvement; the periodic checkpoint
    every CHECKPOINT_EPOCH_INTERVAL epochs."""
    if train_loss < best_losses['train']:
        best_losses['train'] = train_loss
        _atomic_torch_save(model.state_dict(), config.checkpoint_path('best_train'))
        # Sidecar with the loss of the file just written: a resumed run takes
        # min(checkpoint record, sidecar) so it never replaces a better
        # best_train.pth saved after the last periodic checkpoint.  Written
        # after the .pth, so it can only under-claim the file, never over-claim.
        _atomic_json_save({'epoch': int(epoch + 1), 'loss': float(train_loss)},
                          config.best_train_sidecar_path())
        write_log(log_filepath,
                  f"  -> Best train model (loss={train_loss:.10f}) val={val_loss:.10f}")

    if val_loss < best_losses['val']:
        best_losses['val'] = val_loss
        _atomic_torch_save(model.state_dict(), config.checkpoint_path('best_val'))
        write_log(log_filepath,
                  f"  -> Best val model (val={val_loss:.10f}, train={train_loss:.10f})")

    if (epoch + 1) % config.CHECKPOINT_EPOCH_INTERVAL == 0:
        _atomic_torch_save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_train_loss': best_losses['train'],
            'best_val_loss': best_losses['val'],
            'train_loss_history': train_loss_history,
            'val_loss_history': val_loss_history,
        }, config.checkpoint_path(f'epoch{epoch+1}'))
        write_log(log_filepath, f"  -> Checkpoint saved at epoch {epoch+1}")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_completion_manifest(config: Config, num_epochs: int,
                              best_losses, log_filepath: str) -> str:
    """Write the completion manifest <model>_complete.json atomically.

    Called only at the end of a completed run.  The manifest records the
    sha256 of best_train.pth and best_val.pth; ensemble_tf_eval.py counts a
    member as final only while its best_val.pth still matches.
    """
    checkpoints = {}
    for kind in ("best_train", "best_val"):
        path = config.checkpoint_path(kind)
        if os.path.isfile(path):
            checkpoints[kind] = {"path": path, "sha256": _sha256(path)}
    payload = {
        "schema_version": 1,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "run_type": "base",
        "model_name": config.MODEL_NAME,
        "mesh_idx": int(config.MESH_IDX),
        "gj_coupling": str(config.GJ_COUPLING),
        "num_memory": int(config.NUM_MEMORY),
        "num_recurrent": int(config.NUM_RECURRENT),
        "dt_fml_ms": float(config.dt),
        "epochs_completed": int(num_epochs),
        "best_losses": {key: float(value) for key, value in best_losses.items()},
        "checkpoints": checkpoints,
        "log_file": log_filepath,
    }
    path = config.manifest_path()
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)
    write_log(log_filepath, f"Completion manifest: {path}")
    return path
