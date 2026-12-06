"""
[COMMUNITY] Safe scaled-dot-product attention (SDPA)

Why this file exists
--------------------
Every attention layer of Hunyuan3D 2.1 (the 48 blocks of the DiT and the VAE)
ends up calling torch.nn.functional.scaled_dot_product_attention (SDPA).
PyTorch picks the kernel by itself (flash -> memory-efficient -> math).  On
some AMD GPUs under Windows the kernel it picks is not usable for that exact
architecture (for example "invalid device function" on one RDNA3 variant
while another one works).  The error then pops up in the middle of the
forward pass, nothing catches it, and Modly only shows "exit code 1".

What it does
------------
safe_sdpa() is a drop-in replacement for scaled_dot_product_attention:

  1. On the CPU (or MPS) it simply calls the normal SDPA.  Zero overhead.
  2. On a GPU it tries the default backend first.  If that raises an error,
     it retries with the "efficient", "flash" and finally the "math" backend.
  3. The first working backend is REMEMBERED (per dtype + head size), so the
     failed attempt only ever happens once.  The log says what happened.
  4. The first call of every backend is followed by a torch.cuda.synchronize()
     inside the try block, so asynchronous GPU errors show up HERE, where we
     can handle them, and not many layers later.
  5. Out-of-memory errors are NEVER retried with another backend: the math
     backend uses MORE memory, so retrying would only make things worse.
     They are re-raised so the caller can lower the chunk size or change
     strategy.

Environment variables (set with `setx NAME VALUE` on Windows, then restart
Modly completely):
  HY3D_SDPA_BACKEND=default|efficient|flash|math
        Force ONE backend and do not fall back.  This is the quickest way to
        test whether a user's crash is caused by the attention kernel:
        ask them to try HY3D_SDPA_BACKEND=math.
  HY3D_SAFE_SDPA=0
        Turn this wrapper off completely (plain PyTorch SDPA).

Limits (honest part)
--------------------
  - A hard driver crash (TDR / device reset) kills the whole process and can
    not be caught from Python.  That is what the "breadcrumb" file of the
    next phase is for.
  - The math backend is slower and a bit more memory hungry.  It is a safety
    net, not the fast path.
"""
import contextlib
import os

import torch
import torch.nn.functional as F

try:  # the repo's own logger when imported as part of hy3dshape
    from .utils import logger
except Exception:  # standalone use / tests
    import logging
    logger = logging.getLogger("hy3dshape.safe_attention")

# --------------------------------------------------------------------------- #
# Backend selection API (changed between PyTorch versions)                    #
# --------------------------------------------------------------------------- #
try:  # PyTorch >= 2.3
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel, SDPBackend as _SDPBackend
    _API = "new"
except Exception:
    try:  # older PyTorch 2.x
        from torch.backends.cuda import sdp_kernel as _old_sdp_kernel
        _API = "old"
    except Exception:
        _API = None

_ALL_BACKENDS = ("default", "efficient", "flash", "math")


def _backend_context(name):
    """Return a context manager that restricts SDPA to one backend."""
    if name == "default":
        return contextlib.nullcontext()
    if _API == "new":
        backend = {
            "flash": _SDPBackend.FLASH_ATTENTION,
            "efficient": _SDPBackend.EFFICIENT_ATTENTION,
            "math": _SDPBackend.MATH,
        }[name]
        return _sdpa_kernel(backend)
    if _API == "old":
        return _old_sdp_kernel(
            enable_flash=(name == "flash"),
            enable_math=(name == "math"),
            enable_mem_efficient=(name == "efficient"),
        )
    raise RuntimeError("this PyTorch build has no SDPA backend selection API")


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
_DISABLED = os.environ.get("HY3D_SAFE_SDPA", "1").strip() == "0"
_FORCED = os.environ.get("HY3D_SDPA_BACKEND", "").strip().lower() or None
if _FORCED is not None and _FORCED not in _ALL_BACKENDS:
    logger.warning(f"[SDPA] Unknown HY3D_SDPA_BACKEND={_FORCED!r}; ignoring it.")
    _FORCED = None

if _FORCED is not None:
    _ORDER = (_FORCED,)
elif _API is None:
    _ORDER = ("default",)
else:
    _ORDER = _ALL_BACKENDS


class _State:
    """What we have learned so far (kept for the whole process)."""
    chosen = {}      # (dtype, head_dim) -> index in _ORDER of the backend in use
    validated = set()  # (backend, dtype, head_dim) already synchronised once
    failures = []    # [(backend, dtype, head_dim, "ErrorType: message")]


def _is_oom(exc):
    text = str(exc).lower()
    return (type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in text
            or "outofmemory" in text.replace(" ", ""))


def _short(exc, n=220):
    return f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:n] if str(exc).strip() else ''}"


# --------------------------------------------------------------------------- #
# The drop-in function                                                        #
# --------------------------------------------------------------------------- #
def safe_sdpa(q, k, v, *args, **kwargs):
    """Same signature as torch.nn.functional.scaled_dot_product_attention."""
    if _DISABLED or not getattr(q, "is_cuda", False):
        return F.scaled_dot_product_attention(q, k, v, *args, **kwargs)

    sig = (q.dtype, int(q.shape[-1]))
    start = _State.chosen.get(sig, 0)
    last_exc = None

    for i in range(start, len(_ORDER)):
        name = _ORDER[i]
        try:
            with _backend_context(name):
                out = F.scaled_dot_product_attention(q, k, v, *args, **kwargs)
                key = (name,) + sig
                if key not in _State.validated:
                    # Surface asynchronous GPU errors right here (once per backend).
                    torch.cuda.synchronize()
                    _State.validated.add(key)
                    logger.info(f"[SDPA] backend '{name}' works for dtype={sig[0]}, head_dim={sig[1]}.")
        except RuntimeError as exc:
            if _is_oom(exc):
                raise  # never "fix" an OOM with a hungrier backend
            last_exc = exc
            _State.failures.append((name, str(sig[0]), sig[1], _short(exc)))
            logger.warning(
                f"[SDPA] backend '{name}' FAILED for dtype={sig[0]}, head_dim={sig[1]} "
                f"({_short(exc)}). Trying the next one."
            )
            continue

        if i != start:
            logger.warning(
                f"[SDPA] Switched to backend '{name}' for dtype={sig[0]}, head_dim={sig[1]}. "
                "It will be used from now on."
            )
        _State.chosen[sig] = i
        return out

    raise RuntimeError(
        f"[SDPA] every attention backend failed for dtype={sig[0]}, head_dim={sig[1]}: "
        f"{[f[0] for f in _State.failures[-len(_ORDER):]]}. Last error: {last_exc}"
    ) from last_exc


# --------------------------------------------------------------------------- #
# For logs / bug reports                                                      #
# --------------------------------------------------------------------------- #
def get_sdpa_status():
    """Short, loggable summary of what safe_sdpa has seen so far."""
    if _DISABLED:
        return "SDPA wrapper disabled (HY3D_SAFE_SDPA=0)"
    parts = []
    for (dtype, hd), idx in sorted(_State.chosen.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        parts.append(f"{str(dtype).replace('torch.', '')}/d{hd}->{_ORDER[idx]}")
    used = ", ".join(parts) if parts else "no GPU attention call yet"
    forced = f" | forced={_FORCED}" if _FORCED else ""
    fails = f" | {len(_State.failures)} backend failure(s), last: {_State.failures[-1][3]}" if _State.failures else ""
    return f"SDPA backends: {used}{forced}{fails}"
