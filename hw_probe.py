"""
[COMMUNITY] hw_probe.py - hardware / PyTorch diagnostic for this extension

Two levels, so nobody has to guess what a user's machine is doing:

  1. log_environment()   ALWAYS safe and cheap.  Runs no GPU kernels.  Called
                         by generator.py at every load() and writes lines like
                             [ENV] torch 2.9.0 | cuda=None hip=6.4 | ...
                             [ENV] device: AMD Radeon RX 7800 XT | arch gfx1101 | ...
                         That alone answers "which GPU architecture and which
                         PyTorch build is this?", the first thing a bug report needs.

  2. run_selftest()      Runs tiny GPU kernels one by one (matmul fp32/fp16/bf16,
                         the RMSNorm+GELU ops of the DiT, attention with EACH
                         SDPA backend and the head sizes Hunyuan uses, Conv3d in
                         fp16, cumsum/unique/topk/indexing) and compares results
                         with a CPU reference, because a broken AMD kernel can
                         return garbage without raising any error.
                         Opt-in: set HY3D_PROBE=1 (the generator runs it at load()),
                         or run this file with the same Python that Modly uses:
                             python hw_probe.py
                         It writes hy3d_probe_report.txt (and .json) next to this
                         file.  Send that file in a bug report.

Every line is printed BEFORE the test starts and flushed, so if a test kills
the process (driver reset), the last line of the log says which one it was.
This file does not import hy3dshape, so it works even when nothing else does.
"""
import contextlib
import importlib.util
import json
import os
import platform
import sys
import time

_ENV_KEYS = (
    "HSA_OVERRIDE_GFX_VERSION", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
    "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "USE_SAGEATTN",
)


def _stderr_emit(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Level 1: environment (no kernels)                                           #
# --------------------------------------------------------------------------- #
def gather_environment():
    """Return a dict describing Python, PyTorch and the GPU (if any)."""
    import torch

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "directml_installed": importlib.util.find_spec("torch_directml") is not None,
        "env": {k: os.environ[k] for k in sorted(os.environ)
                if k.startswith("HY3D_") or k in _ENV_KEYS},
    }
    if info["cuda_available"]:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = props.name
        info["gcn_arch"] = getattr(props, "gcnArchName", None)  # ROCm builds only
        info["vram_total_gb"] = round(props.total_memory / 1024 ** 3, 2)
        try:
            free, _total = torch.cuda.mem_get_info(idx)
            info["vram_free_gb"] = round(free / 1024 ** 3, 2)
        except Exception as exc:
            info["vram_free_gb"] = f"unavailable ({type(exc).__name__})"
        try:
            info["arch_list"] = list(torch.cuda.get_arch_list())
        except Exception:
            info["arch_list"] = []
        flags = {}
        for label, fn in (("flash", "flash_sdp_enabled"), ("efficient", "mem_efficient_sdp_enabled"),
                          ("math", "math_sdp_enabled")):
            try:
                flags[label] = bool(getattr(torch.backends.cuda, fn)())
            except Exception:
                flags[label] = None
        info["sdp_enabled"] = flags
    return info


def derive_findings(info, tests=None):
    """Turn the raw facts into plain-language findings (list of strings)."""
    out = []
    if not info.get("cuda_available"):
        out.append("PyTorch sees NO CUDA/ROCm GPU, so the extension will run on the CPU. "
                   "With a Radeon card this usually means the PyTorch build has no ROCm support for it.")
        if info.get("directml_installed"):
            out.append("torch-directml is installed, but this extension does not use it.")
        return out

    arch = (info.get("gcn_arch") or "").split(":")[0]
    arch_list = info.get("arch_list") or []
    if info.get("torch_hip") and not arch:
        out.append("ROCm build but the GPU architecture could not be read.")
    if arch and arch_list and arch not in arch_list:
        out.append(f"The GPU architecture {arch} is NOT in this PyTorch build's compiled list {arch_list}. "
                   "Kernels for it may be missing ('invalid device function').")
    if info.get("env", {}).get("HSA_OVERRIDE_GFX_VERSION"):
        out.append("HSA_OVERRIDE_GFX_VERSION is set: the GPU is being treated as a different architecture. "
                   "That can work, but it is also a classic source of crashes.")

    fatal_seen = None
    for t in (tests or []):
        if t["ok"]:
            continue
        err = t.get("error", "")
        if fatal_seen is None and any(s in err.lower() for s in ("illegal memory", "device-side", "hip error", "unspecified launch")):
            fatal_seen = t["name"]
        name = t["name"]
        if name.startswith("sdpa_"):
            out.append(f"Attention test failed: {name} ({err}).")
        elif name == "conv3d_fp16":
            out.append("Conv3d in fp16 fails: do NOT use the FlashVDM / hierarchical decoder on this GPU.")
        elif name in ("matmul_fp16", "rmsnorm_gelu_fp16"):
            out.append(f"{name} fails: the fp16 GPU path is not usable here. Try HY3D_STRATEGY=cpu.")
        else:
            out.append(f"Test failed: {name} ({err}).")
    if fatal_seen:
        out.append(f"After '{fatal_seen}' the GPU context may be corrupted: later failures can be side effects.")

    if tests is not None:
        sdpa = [t for t in tests if t["name"].startswith("sdpa_") and t["name"].endswith(("_d64", "_d128"))]
        default_bad = any(not t["ok"] for t in sdpa if t["name"].startswith("sdpa_default_"))
        ok_backends = sorted({t["name"].split("_")[1] for t in sdpa if t["ok"] and not t["name"].startswith("sdpa_default_")})
        if default_bad and ok_backends:
            out.append(f"The default attention backend fails but {ok_backends} work: safe_sdpa switches by itself; "
                       f"you can also force one with HY3D_SDPA_BACKEND={ok_backends[0]}.")
        if tests and all(t["ok"] for t in tests):
            out.append("All probe kernels ran and matched the CPU reference. If generation still fails, the cause "
                       "is probably elsewhere (memory, driver, model loading): send the full log.")
    return out


def log_environment(emit=_stderr_emit):
    """One call, a few log lines, no GPU kernels. Never raises."""
    try:
        info = gather_environment()
    except Exception as exc:
        emit(f"[ENV] could not read the environment: {type(exc).__name__}: {exc}")
        return None
    emit(f"[ENV] python {info['python']} | {info['platform']}")
    emit(f"[ENV] torch {info['torch']} | cuda={info['torch_cuda']} hip={info['torch_hip']} | "
         f"gpu visible={info['cuda_available']}")
    if info["cuda_available"]:
        emit(f"[ENV] device: {info['device_name']} | arch {info.get('gcn_arch')} | "
             f"VRAM {info['vram_total_gb']} GB (free {info['vram_free_gb']}) | devices={info['device_count']}")
        emit(f"[ENV] torch build arch list: {info.get('arch_list')} | sdp enabled: {info.get('sdp_enabled')}")
    if info["env"]:
        emit(f"[ENV] relevant environment variables: {info['env']}")
    for line in derive_findings(info):
        emit(f"[ENV] NOTE: {line}")
    return info


# --------------------------------------------------------------------------- #
# Level 2: self-test (runs tiny kernels)                                      #
# --------------------------------------------------------------------------- #
def _backend_ctx(torch, name):
    if name == "default":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel({"flash": SDPBackend.FLASH_ATTENTION,
                            "efficient": SDPBackend.EFFICIENT_ATTENTION,
                            "math": SDPBackend.MATH}[name])
    except ImportError:
        from torch.backends.cuda import sdp_kernel
        return sdp_kernel(enable_flash=(name == "flash"), enable_math=(name == "math"),
                          enable_mem_efficient=(name == "efficient"))


def _build_tests(torch, dev, info):
    F = torch.nn.functional
    sync = torch.cuda.synchronize

    def rel_err(a, b):
        a, b = a.float().cpu(), b.float().cpu()
        return ((a - b).abs().max() / b.abs().max().clamp(min=1e-6)).item()

    def alloc_1gb():
        x = torch.empty(1024 ** 3 // 4, dtype=torch.float32, device=dev)
        x.fill_(1.0)
        sync()
        del x

    def matmul(dtype, tol):
        def run():
            torch.manual_seed(0)
            a = torch.randn(1024, 1024, device=dev, dtype=dtype)
            b = torch.randn(1024, 1024, device=dev, dtype=dtype)
            out = a @ b
            sync()
            ref = a.float().cpu() @ b.float().cpu()
            if torch.isnan(out).any().item():
                raise ValueError("output contains NaN")
            err = rel_err(out, ref)
            if err > tol:
                raise ValueError(f"wrong result: relative error {err:.3f} vs CPU")
            return f"relative error vs CPU {err:.4f}"
        return run

    def rmsnorm_gelu():
        # the same operations the DiT uses: float() -> rsqrt(mean(x^2)) -> back to fp16 -> tanh GELU
        x = torch.randn(2, 4096, 2048, device=dev, dtype=torch.float16)
        scale = torch.ones(2048, device=dev, dtype=torch.float16)
        xf = x.float()
        y = (xf * torch.rsqrt(torch.mean(xf ** 2, dim=-1, keepdim=True) + 1e-6)).to(torch.float16) * scale
        y = F.gelu(y.contiguous(), approximate="tanh")
        sync()
        if torch.isnan(y).any().item():
            raise ValueError("output contains NaN")

    def sdpa(backend, d, dtype=torch.float16, L=1024, Lk=None, tol=0.05):
        def run():
            torch.manual_seed(0)
            lk = Lk or L
            q = torch.randn(2, 16, L, d, device=dev, dtype=dtype)
            k = torch.randn(2, 16, lk, d, device=dev, dtype=dtype)
            v = torch.randn(2, 16, lk, d, device=dev, dtype=dtype)
            with _backend_ctx(torch, backend):
                out = F.scaled_dot_product_attention(q, k, v)
            sync()
            if torch.isnan(out).any().item():
                raise ValueError("output contains NaN")
            ref = F.scaled_dot_product_attention(q.float().cpu(), k.float().cpu(), v.float().cpu())
            diff = (out.float().cpu() - ref).abs().max().item()
            if diff > tol:
                raise ValueError(f"wrong result: max difference {diff:.3f} vs CPU fp32")
            return f"max difference vs CPU fp32 {diff:.4f}"
        return run

    def conv3d_fp16():
        conv = torch.nn.Conv3d(1, 1, 3, padding=1, bias=False, device=dev, dtype=torch.float16)
        conv.weight = torch.nn.Parameter(torch.ones_like(conv.weight))
        x = (torch.rand(1, 1, 48, 48, 48, device=dev) > 0.5).to(torch.float16)
        y = conv(x)
        sync()
        if torch.isnan(y).any().item():
            raise ValueError("output contains NaN")

    def index_ops():
        x = torch.arange(100000, device=dev)
        c = torch.cumsum(x, 0)
        u, counts = torch.unique(x % 7, return_counts=True)
        vals, idx = torch.topk(torch.randn(4096, device=dev), 16)
        y = torch.zeros(1000, device=dev)
        mask = torch.rand(1000, device=dev) > 0.5
        y[mask] = 1.0
        sel = torch.index_select(x, 0, torch.arange(0, 100000, 100, device=dev))
        sync()
        if int(c[-1].item()) != 99999 * 100000 // 2 or u.numel() != 7:
            raise ValueError("wrong result in cumsum/unique")
        return f"{sel.numel()} gathered, {int(counts.sum().item())} counted"

    tests = []
    if isinstance(info.get("vram_free_gb"), (int, float)) and info["vram_free_gb"] >= 3:
        tests.append(("alloc_1GB", alloc_1gb))
    tests += [("matmul_fp32", matmul(torch.float32, 0.01)),
              ("matmul_fp16", matmul(torch.float16, 0.05)),
              ("matmul_bf16", matmul(torch.bfloat16, 0.1)),
              ("rmsnorm_gelu_fp16", rmsnorm_gelu)]
    for backend in ("default", "flash", "efficient", "math"):
        for d in (64, 128):  # 64 = VAE heads, 128 = DiT heads (hidden 2048 / 16 heads)
            tests.append((f"sdpa_{backend}_fp16_d{d}", sdpa(backend, d)))
    tests += [("sdpa_default_fp16_cross_d64", sdpa("default", 64, L=2048, Lk=1024)),
              ("sdpa_default_fp32_d64", sdpa("default", 64, dtype=torch.float32, tol=0.01)),
              ("conv3d_fp16", conv3d_fp16),
              ("index_ops", index_ops)]
    return tests


def run_selftest(emit=_stderr_emit, out_path=None):
    """Run the GPU self-test. Returns the report dict. Writes <out_path> (+ .json) if given."""
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "env": None, "tests": [], "findings": []}
    try:
        import torch
        info = gather_environment()
    except Exception as exc:
        emit(f"[PROBE] cannot start: {type(exc).__name__}: {exc}")
        report["findings"] = [f"cannot start: {exc}"]
        return report
    report["env"] = info
    emit("[PROBE] ---- hardware self-test START ----")
    for line in derive_findings(info):
        emit(f"[PROBE] NOTE: {line}")
    if not info["cuda_available"]:
        report["findings"] = derive_findings(info)
        _write_report(report, out_path, emit)
        return report

    dev = torch.device("cuda")
    for name, fn in _build_tests(torch, dev, info):
        emit(f"[PROBE] running {name} ...")  # printed BEFORE the test: if the process dies, this is the culprit
        t0 = time.time()
        try:
            detail = fn()
            torch.cuda.synchronize()
            res = {"name": name, "ok": True, "ms": round((time.time() - t0) * 1000), "detail": detail or ""}
            emit(f"[PROBE] [ OK ] {name} ({res['ms']} ms) {res['detail']}")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:240] if str(exc).strip() else ''}"
            res = {"name": name, "ok": False, "ms": round((time.time() - t0) * 1000), "error": msg}
            emit(f"[PROBE] [FAIL] {name}: {msg}")
        report["tests"].append(res)
        try:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    report["findings"] = derive_findings(info, report["tests"])
    for line in report["findings"]:
        emit(f"[PROBE] FINDING: {line}")
    n_fail = sum(1 for t in report["tests"] if not t["ok"])
    emit(f"[PROBE] ---- self-test END: {len(report['tests']) - n_fail} ok, {n_fail} failed ----")
    _write_report(report, out_path, emit)
    return report


def _write_report(report, out_path, emit):
    if not out_path:
        return
    try:
        lines = [f"hy3d probe report - {report['time']}", ""]
        for k, v in (report.get("env") or {}).items():
            lines.append(f"{k}: {v}")
        lines += ["", "TESTS"]
        for t in report["tests"]:
            lines.append(f"  {'OK  ' if t['ok'] else 'FAIL'} {t['name']} ({t['ms']} ms) {t.get('detail') or t.get('error', '')}")
        lines += ["", "FINDINGS"] + [f"  - {f}" for f in report["findings"]]
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        with open(os.path.splitext(out_path)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
        emit(f"[PROBE] report written to {out_path}  <- send this file in a bug report")
    except Exception as exc:
        emit(f"[PROBE] could not write the report: {type(exc).__name__}: {exc}")


def default_report_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "hy3d_probe_report.txt")


if __name__ == "__main__":
    log_environment(lambda m: print(m, flush=True))
    run_selftest(lambda m: print(m, flush=True), out_path=default_report_path())
