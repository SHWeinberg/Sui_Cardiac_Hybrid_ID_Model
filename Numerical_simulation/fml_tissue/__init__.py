"""ORd11 tissue solvers coupled by trained FML junction maps."""
import sys

sys.dont_write_bytecode = True

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

__version__ = "1.0.0"
