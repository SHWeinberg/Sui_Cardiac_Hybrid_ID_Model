"""ORd11 kernel of ``fml_tissue/ord11_jax.py`` as one fused CUDA kernel (compiled with NVRTC by torch).

The JAX kernel is straight-line element-wise code.  This module translates its *source text* (also the
source of ``fml_tissue/ord11_fast.py``) into a CUDA C kernel with one thread
per compartment: every expression is kept, in the same order, only the syntax changes
(``jnp.exp`` -> ``exp``, ``x ** 3`` -> ``x*x*x``, ``jnp.where`` -> ``?:``, parameter look-ups -> literals,
``state[k*N:(k+1)*N]`` -> one load, ``G_new.at[k*N:(k+1)*N].set(e)`` -> one store).  The 40 states and all
intermediates live in registers, so one call reads 41 numbers and writes 41 per compartment instead of
the ~1000 separate passes over memory of an un-fused element-wise evaluation.

Layout (state-major, as in the JAX solver): ``Vc[NT]`` voltages (cells then boundary patches),
``G[40, NT]`` the other states, ``fI[14, NT]`` current shares, ``S[3, NT]`` external Na/K/Ca,
``indstim[NT]`` stimulus amplitude per compartment.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ord11_jax.py"
NUM_STATES = 40
CURRENT_NAMES = ("iina", "iinal", "iito", "iical", "iikr", "iiks", "iik1", "iinaca_i", "iinaca_ss",
                 "iinak", "iikb", "iinab", "iicab", "iipca")
# parameters that stay run-time values in the kernel (everything else is folded into literals)
RUNTIME = {"stim_amp": "stim_amp", "indstim": "indstim[i]"}
# names computed in double precision whatever the kernel precision (stimulus timing)
DOUBLE_NAMES = {"t_mod_bcl", "is_stimulated", "stim_factor"}


class _Translate(ast.NodeVisitor):
    """Python expression (ord11_jax dialect) -> C expression string."""

    def __init__(self, params: dict, real: str, storage: str | None = None):
        self.params = params
        self.real = real
        self.storage = real if storage is None else storage
        self.f = "f" if real == "float" else ""
        self.double_map: set = set()          # names read from their storage-precision copy (state updates)

    # ---------------------------------------------------------------- leaves
    def lit(self, value) -> str:
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, int):
            return f"{float(value)!r}{self.f}"
        if isinstance(value, float):
            text = repr(value)
            if "e" not in text and "." not in text and "inf" not in text:
                text += ".0"
            return text + self.f
        raise TypeError(f"unsupported literal {value!r}")

    def fn(self, name: str) -> str:
        return name + "f" if self.real == "float" else name

    def param(self, node) -> str:
        """``parameters.get('x', d)`` / ``parameters['x']`` -> literal (or a run-time name)."""
        if isinstance(node, ast.Call):
            key = node.args[0].value
            default = node.args[1].value if len(node.args) > 1 else None
        else:
            key = node.slice.value
            default = None
        if key in RUNTIME:
            return RUNTIME[key]
        if key in self.params:
            value = self.params[key]
        elif default is not None:
            value = default
        else:
            raise KeyError(f"parameter {key!r} has no value and no default")
        return self.lit(value)

    @staticmethod
    def is_param(node) -> bool:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            return isinstance(node.func.value, ast.Name) and node.func.value.id == "parameters"
        if isinstance(node, ast.Subscript):
            return isinstance(node.value, ast.Name) and node.value.id == "parameters"
        return False

    # ------------------------------------------------------------ expressions
    def visit_Constant(self, node):
        return self.lit(node.value)

    def visit_Name(self, node):
        if node.id == "t":
            return "t"
        if node.id in self.double_map:
            return "d_" + node.id
        return "v_" + node.id

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "jnp" and node.attr == "pi":
            return self.lit(3.141592653589793)
        raise NotImplementedError(f"attribute {ast.unparse(node)}")

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.USub):
            return f"(-{self.visit(node.operand)})"
        if isinstance(node.op, ast.UAdd):
            return self.visit(node.operand)
        raise NotImplementedError(ast.unparse(node))

    def visit_BinOp(self, node):
        a, b = self.visit(node.left), self.visit(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return f"({a} + {b})"
        if isinstance(op, ast.Sub):
            # float32 arithmetic: exp(x) - 1 -> expm1(x).  The GHK fluxes (ICaL, ICaNa, ICaK, INab, ICab)
            # divide by exp(k F V / RT) - 1, a removable singularity at V = 0: in float32 that difference
            # rounds to exactly 0 for |V| < ~1.6e-6 mV, which a repolarising plateau can reach, and the
            # current becomes inf/NaN.  expm1 is the same function, exact near 0.  Float64 keeps the text
            # of the JAX kernel (identical results to it).
            if self.real == "float" and isinstance(node.right, ast.Constant) and node.right.value == 1.0 \
                    and isinstance(node.left, ast.Call) and isinstance(node.left.func, ast.Attribute) \
                    and node.left.func.attr == "exp":
                return f"expm1f({self.visit(node.left.args[0])})"
            return f"({a} - {b})"
        if isinstance(op, ast.Mult):
            return f"({a} * {b})"
        if isinstance(op, ast.Div):
            return f"({a} / {b})"
        if isinstance(op, ast.Mod):
            return f"fmod((double)({a}), (double)({b}))"
        if isinstance(op, ast.Pow):
            e = node.right
            if isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool) \
                    and 1 <= e.value <= 4:
                # x ** n with a Python int -> lax.integer_pow (repeated multiplication)
                return "(" + " * ".join([a] * e.value) + ")"
            if isinstance(e, ast.Constant) and e.value == 2.0:
                return f"({a} * {a})"
            return f"{self.fn('pow')}({a}, {b})"
        raise NotImplementedError(ast.unparse(node))

    def visit_Compare(self, node):
        if len(node.ops) != 1:
            raise NotImplementedError(ast.unparse(node))
        ops = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
        return f"({self.visit(node.left)} {ops[type(node.ops[0])]} {self.visit(node.comparators[0])})"

    def visit_Call(self, node):
        if self.is_param(node):
            return self.param(node)
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "jnp":
            if f.attr in ("exp", "log", "sqrt"):
                return f"{self.fn(f.attr)}({self.visit(node.args[0])})"
            if f.attr == "where":
                c, x, y = (self.visit(a) for a in node.args)
                return f"(({c}) ? ({x}) : ({y}))"
        raise NotImplementedError(f"call {ast.unparse(node)}")

    def visit_Subscript(self, node):
        if self.is_param(node):
            return self.param(node)
        if isinstance(node.value, ast.Name) and node.value.id == "f_I":
            k = node.slice
            if self.is_param(k):
                idx = int(float(self.param(k).rstrip("f")))
            else:
                idx = int(k.value)
            if self.storage != self.real:
                return f"(({self.real})fI[{idx} * NT + i])"
            return f"fI[{idx} * NT + i]"
        raise NotImplementedError(f"subscript {ast.unparse(node)}")

    def generic_visit(self, node):
        raise NotImplementedError(f"{type(node).__name__}: {ast.unparse(node)}")


def _block_index(slice_node, n_name="N") -> tuple[int, int]:
    """``a*N:b*N`` / ``0:N`` / ``N:2*N`` -> (a, b)."""
    def coef(e):
        if e is None:
            return None
        if isinstance(e, ast.Name) and e.id == n_name:
            return 1
        if isinstance(e, ast.Constant):
            if e.value != 0:
                raise ValueError(ast.unparse(e))
            return 0
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            lhs, rhs = e.left, e.right
            if isinstance(lhs, ast.Constant) and isinstance(rhs, ast.Name) and rhs.id == n_name:
                return int(lhs.value)
        raise ValueError(f"unsupported slice bound {ast.unparse(e)}")
    return coef(slice_node.lower), coef(slice_node.upper)


def generate_source(params: dict, real: str = "double", source: Path = SOURCE,
                    kernel_name: str = "ord11_step", storage: str | None = None) -> str:
    """CUDA C source of the fused kernel for the run constants ``params`` (dt, L, r, Ctot, bcl, stim_dur, ...).

    ``real`` is the precision of the arithmetic, ``storage`` that of the arrays (default: the same).
    ``real="float", storage="double"`` is the mixed kernel: every rate, steady state, time constant and
    current is computed in float32, but the 41 states are read in double, and each state update
    (``x + dt * f`` and ``x_inf - (x_inf - x) * exp(-dt / tau)``) is evaluated with the double copy of x, so
    increments far below the float32 resolution of the state (concentrations) are not rounded away.
    """
    if real not in ("double", "float"):
        raise ValueError("real must be double or float")
    storage = real if storage is None else storage
    if storage not in ("double", "float") or (storage == "float" and real == "double"):
        raise ValueError("storage must be double or float and at least as wide as real")
    mixed = storage != real
    tree = ast.parse(Path(source).read_text(encoding="utf-8"))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ord11_jax")
    params = dict(params)
    for k, name in enumerate(CURRENT_NAMES):
        params.setdefault(name, k)
    tr = _Translate(params, real, storage)
    state_names: set[str] = set()
    declared: set[str] = set()
    lines: list[str] = []
    stored: set[int] = set()

    def assign(name: str, expr: str) -> None:
        typ = "double" if name in DOUBLE_NAMES else real
        if name in declared:
            lines.append(f"    v_{name} = {expr};")
        else:
            declared.add(name)
            lines.append(f"    {typ} v_{name} = {expr};")

    for stmt in func.body:
        if isinstance(stmt, ast.Expr):                      # docstring, bare ``jnp.full``
            continue
        if isinstance(stmt, (ast.If, ast.Return)):          # ``if N == 1`` derivatives, return
            continue
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise NotImplementedError(f"statement {ast.unparse(stmt)}")
        target, value = stmt.targets[0], stmt.value
        if not isinstance(target, ast.Name):
            raise NotImplementedError(f"target {ast.unparse(target)}")
        name = target.id
        text = ast.unparse(value)
        if name in ("N", "dX", "f_I", "current_matrix"):
            continue
        if name == "dt":
            if text.startswith("jnp.asarray"):
                continue
            assign("dt", tr.visit(value))
            continue
        if name == "G" and text == "state[N:]":
            continue
        if name == "G_new":
            if text == "G":
                continue
            # G_new.at[a*N:b*N].set(expr)
            call = value
            sub = call.func.value                                # G_new.at[...]
            lo, hi = _block_index(sub.slice)
            if hi != lo + 1:
                raise ValueError(f"state block {text} is not one state wide")
            stored.add(lo)
            if mixed:
                tr.double_map = state_names
            lines.append(f"    Gout[{lo} * NT + i] = {tr.visit(call.args[0])};")
            tr.double_map = set()
            continue
        if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) \
                and value.value.id in ("state", "S") and isinstance(value.slice, ast.Slice):
            lo, hi = _block_index(value.slice)
            if hi != lo + 1:
                raise ValueError(f"{text}: not one block wide")
            if value.value.id == "S":
                load = f"S[{lo} * NT + i]"
            elif lo == 0:
                load = "Vc[i]"
            else:
                load = f"G[{lo - 1} * NT + i]"
            if mixed:
                if value.value.id == "state":
                    state_names.add(name)
                    lines.append(f"    const double d_{name} = {load};")
                assign(name, f"({real})({load})")
            else:
                assign(name, load)
            if real == "float" and value.value.id == "state" and lo == 0:
                # V exactly 0 is the 0/0 point of the GHK fluxes (also in the float64 JAX kernel, where it is
                # unreachable in practice); in float32 an update can land on it exactly, so V = 0 is set to
                # 1e-20 mV, where the fluxes take their limit values.
                lines.append(f"    if (v_{name} == 0.0f) v_{name} = 1.0e-20f;")
            continue
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "stack":
            continue
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "squeeze":
            continue
        assign(name, tr.visit(value))
    if sorted(stored) != list(range(NUM_STATES)):
        raise ValueError("the translated kernel does not store every state exactly once")
    if "Iion" not in declared:
        raise ValueError("no Iion in the kernel")
    body = "\n".join(lines)
    R = storage
    return f"""
extern "C" __global__ void {kernel_name}(
    const {R}* __restrict__ Vc, const {R}* __restrict__ G, const {R}* __restrict__ fI,
    const {R}* __restrict__ S, const {R}* __restrict__ indstim, const double t, const double stim_amp,
    {R}* __restrict__ Iion, {R}* __restrict__ Gout, const int NT)
{{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NT) return;
{body}
    Iion[i] = v_Iion;
}}
"""


# --------------------------------------------------------------------------- launching
def _libcuda():
    import torch
    return torch.cuda._utils._get_cuda_library()


class Launcher:
    """cuLaunchKernel with typed scalars (torch's helper passes Python floats as C float)."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.func = kernel.func

    def __call__(self, n_threads: int, args: list, block: int = 256, stream=None):
        import torch
        holders, ptrs = [], []
        for a in args:
            if isinstance(a, torch.Tensor):
                h = ctypes.c_void_p(a.data_ptr())
            elif isinstance(a, tuple):      # ("d", 1.0) double, ("f", ..) float, ("i", ..) int32, ("l", ..) int64
                kind, val = a
                h = {"d": ctypes.c_double, "f": ctypes.c_float, "i": ctypes.c_int,
                     "l": ctypes.c_longlong}[kind](val)
            elif isinstance(a, bool):
                h = ctypes.c_int(int(a))
            elif isinstance(a, int):
                h = ctypes.c_int(a)
            elif isinstance(a, float):
                h = ctypes.c_double(a)
            else:
                raise TypeError(f"unsupported kernel argument {type(a)}")
            holders.append(h)
            ptrs.append(ctypes.cast(ctypes.byref(h), ctypes.c_void_p))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        if stream is None:
            stream = torch.cuda.current_stream()
        grid = (max(1, (int(n_threads) + block - 1) // block), 1, 1)
        res = _libcuda().cuLaunchKernel(self.func, grid[0], grid[1], grid[2], block, 1, 1, 0,
                                        stream._as_parameter_, arr, None)
        if res != 0:
            raise RuntimeError(f"cuLaunchKernel failed with CUresult {res}")


_cache: dict = {}


def build(params: dict, real: str = "double", storage: str | None = None) -> "Launcher":
    """Compiled fused ORd11 kernel for these run constants (cached per source text)."""
    src = generate_source(params, real, storage=storage)
    key = hashlib.sha256(src.encode()).hexdigest()
    if key not in _cache:
        import torch
        _cache[key] = Launcher(torch.cuda._compile_kernel(src, "ord11_step"))
    return _cache[key]


def kernel_params(P: dict) -> dict:
    """The scalar constants of a ``TissueSolver`` parameter dictionary that the kernel folds in."""
    keep = ("dt", "L", "r", "Ctot", "fSERCA", "fRyR", "ftauhL", "fCaMKa", "fIleak", "fJrel", "celltype",
            "bcl", "stim_dur")
    out = {k: float(P[k]) if not isinstance(P[k], int) else P[k] for k in keep if k in P}
    for k, name in enumerate(CURRENT_NAMES):
        out[name] = int(P.get(name, k))
    return out
