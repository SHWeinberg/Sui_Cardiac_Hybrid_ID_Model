#!/usr/bin/env python3
"""
Train one FML flow map: one mesh, GJ coupling, memory length, data set and seed.

Usage:
    python train.py --mesh 10 --gj strong [--memlen 50] [--dataset cablemix120_hj] [--seed 1]

run_training.sh starts one such process per model; several share one GPU.
Folders: FML_WORK_DIR, or FML_DATA_DIR / FML_MODEL_DIR / FML_LOG_DIR /
FML_EVAL_DIR (see config.py).  The model folder must lie outside the package,
whose models/ folder (the published maps) is read only (exit 2 otherwise).
Training knobs, read by config.py with the published recipe as defaults:
NUM_EPOCHS, CHECKPOINT_EPOCH_INTERVAL, RESUME_TRAINING, COLLAPSE_GUARD_FACTOR,
COLLAPSE_GUARD_PATIENCE.  FML_REQUIRE_CUDA=1 makes a run without CUDA an error
instead of a CPU run.

Workflow:
  1. Take the per-model lock <MODEL_DIR>/<model>.lock (exit 3 if another
     process holds it).  With RESUME_TRAINING, exit 0 at once when
     <model>_complete.json already records NUM_EPOCHS epochs.
  2. Seed torch with --seed, load the training and validation NPZ onto the
     device, build the FNN, Adam and the exponential LR schedule.
  3. Resume from the newest <model>_epoch<N>.pth (RESUME_TRAINING, default on).
  4. Train with the recurrent loss over NUM_RECURRENT steps and validate over
     NUM_VAL_RECURRENT steps; the collapse guard reloads best_train when the
     training loss stays far above its best.
  5. Save best_train / best_val on every improvement, a periodic checkpoint
     every CHECKPOINT_EPOCH_INTERVAL epochs and, at the end, the completion
     manifest <model>_complete.json.

Log: <FML_LOG_DIR>/FEM<m>/GJ<gj>/training_log_*.txt, one file per run.
Exit status: 0 trained or already complete, 1 failure (traceback in the log),
2 usage or configuration error, 3 locked by another process.
"""
import argparse
import fcntl
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# The package holds code only: never write bytecode caches into it, also when
# PYTHONDONTWRITEBYTECODE is not set.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # FML/: config.py, model.py
if str(HERE) not in sys.path:                                  # python -I leaves it off sys.path
    sys.path.insert(0, str(HERE))                              # utils.py
from config import (Config, DEFAULT_DATASET, DEFAULT_MEMLEN, GJS, MESHES,  # noqa: E402
                    TRAIN_DATASETS, outside_package)
import utils  # noqa: E402

EXIT_LOCKED = 3


def build_config(argv=None):
    """Parse the command line and return the Config of the model to train."""
    parser = argparse.ArgumentParser(
        description="Train one FML flow map (recipe and names: FML/config.py).",
        allow_abbrev=False)
    parser.add_argument("--mesh", type=int, required=True, choices=MESHES,
                        help="FEM mesh index")
    parser.add_argument("--gj", required=True, choices=GJS,
                        help="gap-junction coupling")
    parser.add_argument("--memlen", type=int, default=DEFAULT_MEMLEN,
                        help="memory length in 0.02-ms steps (default: %(default)s)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=TRAIN_DATASETS,
                        help="training data set; cablemix120 = voltage-only Ctrl "
                             "(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=1,
                        help="torch seed; model tag scratch (seed 1) or "
                             "scratch_seed<k> (default: %(default)s)")
    args = parser.parse_args(argv)
    # Config is built only after the arguments are parsed, so --help needs no
    # environment.  Its ValueError (bad value, FML_WORK_DIR missing or inside
    # the package) is reported as a usage error.
    try:
        config = Config(args.mesh, args.gj, args.memlen, args.dataset, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    return config


def acquire_model_lock(path):
    """Exclusive flock on `path` (<MODEL_DIR>/<model>.lock) for the life of the process.

    Two processes training the same model would interleave their writes to the
    checkpoints and the manifest.  The lock belongs to the open file, so the
    kernel releases it when the process dies and a leftover lock file is never
    stale.  Returns the open file (keep it open), or None when the lock file
    cannot be opened or the file system does not support flock (training then
    runs without the lock).  Raises BlockingIOError when another process holds
    the lock.
    """
    try:
        handle = open(path, "a")
    except OSError as exc:
        print(f"WARNING: cannot open the lock file {path} ({exc}); "
              "training without the per-model lock.", file=sys.stderr)
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise
    except OSError as exc:
        handle.close()
        print(f"WARNING: flock is not supported for {path} ({exc}); "
              "training without the per-model lock.", file=sys.stderr)
        return None
    return handle


def completed_epochs(path):
    """epochs_completed of a completion manifest; None when there is none."""
    try:
        with open(path, encoding="utf-8") as stream:
            return int(json.load(stream).get("epochs_completed", -1))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"WARNING: unreadable completion manifest {path} ({exc}); "
              "training continues.", file=sys.stderr)
        return None


def train(config):
    """The training run of one model (the caller holds its lock)."""
    if config.RESUME_TRAINING:
        done = completed_epochs(config.manifest_path())
        if done is not None and done >= config.NUM_EPOCHS:
            print(f"{config.MODEL_NAME}: complete ({done} >= NUM_EPOCHS="
                  f"{config.NUM_EPOCHS} epochs); nothing to do.")
            return 0

    log_filepath = utils.setup_logging(config)
    utils.log_configuration(log_filepath, config)

    try:
        # run_training.sh sets FML_REQUIRE_CUDA=1: a broken MPS server makes
        # torch.cuda.is_available() false, and the run would otherwise train
        # on the CPU without notice.
        if (os.environ.get("FML_REQUIRE_CUDA", "0") == "1"
                and config.DEVICE.type != "cuda"):
            raise RuntimeError(
                "FML_REQUIRE_CUDA=1 but CUDA is not available "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
                f"CUDA_MPS_PIPE_DIRECTORY="
                f"{os.environ.get('CUDA_MPS_PIPE_DIRECTORY')!r})")

        # Weight init and the batch shuffle are the only stochastic parts of a
        # run; this is the only seeding call.  Nothing before it draws random
        # numbers, and the model below is the first consumer.
        torch.manual_seed(config.TORCH_SEED)
        utils.write_log(log_filepath, f"TORCH_SEED: {config.TORCH_SEED}")

        # --- Load data: the whole training and validation sets stay on the device ---
        utils.write_log(log_filepath, "Loading training data...")
        train_data = utils.load_data(config, log_filepath, is_validation=False)
        train_loader = utils.create_resident_loader(
            train_data['qoi_hist'], train_data['ctrl_hist'],
            train_data['future_tgt'], config
        )
        del train_data   # frees the host copy
        utils.write_log(
            log_filepath,
            f"Training data resident on {config.DEVICE}: "
            f"{train_loader.num_samples} samples, {len(train_loader)} "
            f"batches of <= {config.BATCH_SIZE}, "
            f"{train_loader.nbytes() / 2**20:.1f} MiB.")

        utils.write_log(log_filepath, "Loading validation data...")
        val_data = utils.burst_data_to_device(
            utils.load_data(config, log_filepath, is_validation=True), config.DEVICE)
        utils.write_log(log_filepath, "Validation data loaded.")

        # --- Build model ---
        model = utils.build_model(config, log_filepath)
        optimizer, scheduler = utils.build_optimizer_scheduler(model, config)
        num_epochs = config.NUM_EPOCHS
        criterion = utils.build_criterion()

        start_epoch, best_losses, train_loss_history, val_loss_history = (
            utils.load_latest_training_checkpoint(
                model, optimizer, scheduler, config, log_filepath
            )
        )
        if start_epoch > num_epochs:
            raise ValueError(
                f"resume checkpoint epoch {start_epoch} exceeds requested "
                f"NUM_EPOCHS={num_epochs}"
            )

        def compute_val(net):
            return utils.validate_epoch(net, val_data, criterion, config)

        if start_epoch > 0:
            utils.reconcile_best_val_on_resume(
                model, config, log_filepath, best_losses, compute_val,
            )
            utils.reconcile_best_train_on_resume(config, log_filepath, best_losses)

        # --- Training loop ---
        collapse_streak = 0
        collapse_recoveries = 0
        loop_t0 = time.time()
        for epoch in range(start_epoch, num_epochs):
            t0 = time.time()

            epoch_train_loss = utils.train_epoch(
                model, train_loader, optimizer, criterion, config
            )
            epoch_val_loss = compute_val(model)

            train_loss_history.append(epoch_train_loss)
            val_loss_history.append(epoch_val_loss)

            # --- Collapse guard ---
            # A training loss above COLLAPSE_GUARD_FACTOR x the best of the
            # earlier epochs for COLLAPSE_GUARD_PATIENCE epochs in a row
            # reloads best_train.pth, halves the LR and resets Adam (a
            # dead-ReLU network has zero gradient and never recovers alone).
            # It runs after validation and before scheduler.step() and the
            # saves of this epoch.
            best_train = best_losses['train']
            collapsed = (
                np.isfinite(best_train) and best_train > 0.0
                and epoch_train_loss > config.COLLAPSE_GUARD_FACTOR * best_train
            )
            collapse_streak = collapse_streak + 1 if collapsed else 0
            if collapse_streak >= config.COLLAPSE_GUARD_PATIENCE:
                new_lr = utils.recover_from_collapse(
                    model, optimizer, scheduler, config, log_filepath,
                    epoch + 1, epoch_train_loss, best_train,
                )
                collapse_streak = 0
                collapse_recoveries += 1
                utils.write_log(
                    log_filepath,
                    f"Collapse guard: recovery #{collapse_recoveries}, "
                    f"LR now {new_lr:.3e}",
                )

            scheduler.step()
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]

            utils.write_log(
                log_filepath,
                f"Epoch [{epoch+1}/{num_epochs}] "
                f"| Train: {epoch_train_loss:.3e} | Val: {epoch_val_loss:.3e} "
                f"| LR: {lr:.3e} | {elapsed:.2f}s")

            utils.save_checkpoint_and_best(
                epoch, model, optimizer, scheduler,
                epoch_train_loss, epoch_val_loss,
                best_losses, config, log_filepath,
                train_loss_history, val_loss_history,
            )

        n_run = num_epochs - start_epoch
        loop_wall = time.time() - loop_t0
        utils.write_log(
            log_filepath,
            f"Epoch loop: {n_run} epochs in {loop_wall:.1f} s "
            f"({loop_wall / max(n_run, 1):.4f} s/epoch incl. validation, "
            f"logging and checkpoints)")
        utils.write_completion_manifest(
            config, num_epochs, best_losses, log_filepath
        )
        utils.write_log(log_filepath, "--- Training Completed ---")

    except Exception as e:
        utils.write_log(log_filepath,
                        f"Training failed: {e}\n{traceback.format_exc()}")
        utils.write_log(log_filepath, "--- Training Failed ---")
        raise
    return 0


def main(argv=None):
    config = build_config(argv)
    config.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Nothing is written into the package, in particular not into its read-only
    # models/ folder: the folder about to be created is checked itself.
    try:
        outside_package(config.MODEL_DIR, "MODEL_DIR")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    try:
        lock = acquire_model_lock(config.lock_path())
    except BlockingIOError:
        print(f"{config.MODEL_NAME}: locked by another process "
              f"({config.lock_path()}); not started.", file=sys.stderr)
        return EXIT_LOCKED
    try:
        return train(config)
    finally:
        if lock is not None:
            lock.close()   # releases the flock


if __name__ == "__main__":
    sys.exit(main())
