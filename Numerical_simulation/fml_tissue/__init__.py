"""fml_tissue: ORd11 cells joined by FML (flow-map) intercalated-disc surrogates, in JAX (3-D also on a GPU).

One engine for cables (1-D), sheets (2-D) and blocks (3-D): every connection between two cells is an FML
junction whose two cleft currents are predicted by a trained network (or the per-step mean of an ensemble of
networks, as in the 1-D runs) from the history of both cells; the cells are ORd11 with the disc share of their
channels removed from the lateral membrane.  The junction currents advance on the flow-map step H (the macro
step) by one of two coupling schemes:

* explicit (default of the 2-D and 3-D runs): one predictor-corrector pass per step.  The predictor integrates
  the step with the committed current q_left held; the networks at the predicted state give the endpoint current
  q_hat, and the corrector integrates the step again with the linear ramp q_left -> q_hat.  The predictor is kept
  when the corrector moves a cell voltage by more than max_corrector_mv (default 5 mV).  The networks are then
  evaluated at the accepted state and their output is committed: two integrations and two network evaluations
  per step.
* implicit (default of the 1-D runs): the macro-endpoint solve R(v) = v - Psi(q_right(v)) = 0, started from the
  held-current predictor.

The package is run through Numerical_simulation/numsim.py, the single entry point (``--cpus`` / ``--threads`` pin
the process to CPU cores before JAX starts):

    python Numerical_simulation/numsim.py --list              # every command
    python Numerical_simulation/numsim.py run1d --help        # cable
    python Numerical_simulation/numsim.py run2d --help        # sheet
    python Numerical_simulation/numsim.py run3d --help        # block (JAX engine)
    python Numerical_simulation/numsim.py run3d_gpu --help    # block on the GPU engine (torch + NVRTC)
    python Numerical_simulation/numsim.py models              # the shipped maps in models/

Double precision is switched on when the package is imported (the solvers need float64 states), and every
matrix product runs at full precision: on NVIDIA GPUs JAX otherwise evaluates float32 products in TF32.  On CPUs
the setting changes nothing.
"""
import sys

sys.dont_write_bytecode = True        # no __pycache__ inside the package, also when imported without numsim.py

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

__version__ = "1.0.0"
