"""
Hunyuan3D 2.1 Generator for Modly -- Community-optimised for AMD / low-VRAM

Model source : tencent/Hunyuan3D-2.1 (HuggingFace)
Code source  : https://github.com/PESZzzz/PESZzzz-modly-hunyuan3d-2.1

This extension uses Modly's per-node download system:
  - "Generate Mesh" node : downloads only the shape model (hunyuan3d-dit-v2-1)
  - "Texture Mesh" node  : downloads only the texture model (hunyuan3d-paintpbr-v2-1)

The hy3dshape/ source code is bundled with this extension (not downloaded
from the HF Space at install time).  Our community-optimised files live
inside hy3dshape/ replacing the upstream originals.
"""
# ============================================================================
# [COMMUNITY] How this file works
# ============================================================================
# Modly runs this file in its own subprocess.  The life of a generation is:
#
#   load()      once per session.  Checks that the machine has enough memory
#               (_check_ram_for_load, only warns), picks cuda / mps / cpu and a
#               dtype (float16 on cuda, float32 otherwise), and builds the
#               pipeline from hy3dshape/pipelines.py.  The whole load is wrapped
#               in _PeakMemory so the log shows the real RAM peak.
#   generate()  per image.  _preprocess() removes the background (rembg, with a
#               pip install of onnxruntime and a plain-PIL fallback), then the
#               pipeline samples the 3D latents and exports the mesh.  Where the
#               mesh export runs (GPU or CPU) is decided in pipelines.py by the
#               SmartDeviceManager - see the [COMMUNITY] notes there.
#   unload()    frees VRAM / RAM.
#
# Things worth knowing when you read a log from this extension:
#   - Every line written by _log() starts with [HY3D21-DEBUG ...].  They go to
#     stderr on purpose: Modly only shows stderr in its "Last output" box.
#   - "[MEM] ..." lines tell you how much RAM loading used.
#   - "Strategy=... (reason)" tells you where each part of the pipeline runs.
#   - Optional environment variables are listed at the top of
#     hy3dshape/pipelines.py (HY3D_STRATEGY, HY3D_MMAP, HY3D_LOW_PEAK_LOAD ...).
#     Set one on Windows with:  setx NAME VALUE   and restart Modly completely.
#   - HY3D_SKIP_RAM_CHECK=1 silences the memory warning before loading.
#
# Look for "[COMMUNITY]" tags in the comments below.
# ============================================================================
import gc
import io
import os
import random
import subprocess
import sys
import tempfile
import time
import threading
import traceback
import uuid
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

from services.generators.base import BaseGenerator, smooth_progress, GenerationCancelled

# ------------------------------------------------------------------ #
# Extension layout                                                   #
# ------------------------------------------------------------------ #
# The extension code (including hy3dshape/) lives next to this file.
# We add the extension directory to sys.path so Python can find our
# local hy3dshape package without needing a pip install.
# ------------------------------------------------------------------ #
_EXTENSION_DIR = Path(__file__).parent.resolve()
if str(_EXTENSION_DIR) not in sys.path:
    sys.path.insert(0, str(_EXTENSION_DIR))

# Subfolders inside the HuggingFace repo for each node
_DIT_SUBFOLDER = "hunyuan3d-dit-v2-1"
_PAINT_SUBFOLDER = "hunyuan3d-paintpbr-v2-1"


def _log(msg: str) -> None:
    """Log with timestamp and prefix for easy filtering in Modly logs."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    safe_msg = msg.encode("ascii", "replace").decode("ascii")
    # [COMMUNITY] stderr, not stdout.  Modly's "Last output" excerpt (the one
    # shown when the process dies) only contains stderr, so these lines used
    # to be invisible exactly when they were needed.
    print(f"[HY3D21-DEBUG {ts}] {safe_msg}", file=sys.stderr, flush=True)


def _mem_info() -> str:
    """Return memory info if torch is available."""
    try:
        import torch
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            return f"CUDA alloc={alloc:.1f}MB reserved={reserved:.1f}MB"
        elif sys.platform == "darwin" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "MPS active (no memory metrics available)"
        else:
            import psutil
            mem = psutil.virtual_memory()
            return f"CPU RAM used={mem.used/1024**2:.1f}MB free={mem.available/1024**2:.1f}MB"
    except Exception:
        return "Could not get memory info"


def _free_vram():
    """Free residual GPU memory to prevent hangs on laptops and AMD."""
    import torch  # [COMMUNITY] torch is imported lazily in this file; it was missing here
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# [COMMUNITY] Memory warning before loading  (_check_ram_for_load)
# =============================================================================
# Loading builds the networks in float32, which is twice the size of the fp16
# checkpoint file, so the peak is roughly 2.2 x the file size.  This function
# compares that estimate with the free RAM plus the free pagefile and writes
# a line to the log:
#     RAM check: need ~16.1 GB (checkpoint 7.3 GB), free RAM 9.0 GB, ...
# It NEVER blocks the load.  Windows can grow its pagefile on demand, so "free
# pagefile" understates what is really available; a hard stop would refuse
# loads that actually work (this was learned the hard way during testing).
# It only warns, so users know what to close if loading fails with
# "not enough memory".  It needs psutil; without it the check is skipped.
# =============================================================================
def _check_ram_for_load(weights_folder: Path) -> None:
    """
    Log (never block) how much memory the load is expected to need.

    The pipeline builds the networks in float32 (twice the size of the fp16
    checkpoint on disk), so the peak is roughly 2.2x the checkpoint size.
    This only WARNS: Windows can grow its pagefile on demand, so "free swap"
    understates what is really available and a hard stop would block loads
    that work.  Set HY3D_SKIP_RAM_CHECK=1 to silence it.
    """
    if os.environ.get("HY3D_SKIP_RAM_CHECK") == "1":
        return
    try:
        import psutil
    except ImportError:
        return
    try:
        sizes = [p.stat().st_size for p in Path(weights_folder).glob("model*")
                 if p.suffix in (".ckpt", ".safetensors")]
    except OSError:
        return
    if not sizes:
        return
    ckpt_gb = max(sizes) / 1024 ** 3
    need_gb = ckpt_gb * 2.2
    avail_gb = psutil.virtual_memory().available / 1024 ** 3
    swap_gb = psutil.swap_memory().free / 1024 ** 3
    _log(f"RAM check: need ~{need_gb:.1f} GB (checkpoint {ckpt_gb:.1f} GB), "
         f"free RAM {avail_gb:.1f} GB, free swap/pagefile {swap_gb:.1f} GB")
    if avail_gb >= need_gb:
        return
    if avail_gb + swap_gb >= need_gb:
        _log("WARNING: not enough free RAM; Windows will use the pagefile. "
             "Loading will work but be very slow.")
        return
    _log(
        f"WARNING: loading needs about {need_gb:.0f} GB (RAM + pagefile) and only "
        f"{avail_gb + swap_gb:.0f} GB are free right now. It may fail with 'not enough memory'. "
        "Close other programs (browsers, other Modly/python processes) or enlarge the Windows pagefile."
    )


# =============================================================================
# [COMMUNITY] Real RAM peak of a block of code  (_PeakMemory)
# =============================================================================
# A background thread samples this process' RAM and the free system RAM every
# 0.2 s while the block runs.  On exit it writes one line:
#     [MEM] model load: peak process RAM 11.9 GB | lowest free system RAM 1.4 GB
# On Windows it uses the exact "peak working set" reported by the OS, which is
# more reliable than sampling.  It turns "the RAM explodes when it starts" into
# a number you can compare between versions or settings.  If psutil is not
# installed it does nothing.
# =============================================================================
class _PeakMemory:
    """
    Measure the real RAM peak of a block (e.g. model loading) and log it, so
    "RAM explodes at start" becomes a number: peak of THIS process and the
    lowest free system RAM seen while it ran.
    """

    def __init__(self, label, interval=0.2):
        self.label, self.interval = label, interval
        self._stop = threading.Event()
        self._lowest_free = None
        self._max_rss = 0.0

    def _sample(self, psutil, proc):
        try:
            self._max_rss = max(self._max_rss, proc.memory_info().rss / 1024 ** 3)
            free = psutil.virtual_memory().available / 1024 ** 3
            if self._lowest_free is None or free < self._lowest_free:
                self._lowest_free = free
        except Exception:
            pass

    def __enter__(self):
        try:
            import psutil
            proc = psutil.Process()
        except Exception:
            self._thread = None
            return self
        self._psutil, self._proc = psutil, proc

        def _run():
            while not self._stop.wait(self.interval):
                self._sample(psutil, proc)

        self._sample(psutil, proc)
        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._sample(self._psutil, self._proc)
            try:
                peak = getattr(self._proc.memory_info(), "peak_wset", None)  # Windows only
                peak_gb = peak / 1024 ** 3 if peak else self._max_rss
            except Exception:
                peak_gb = self._max_rss
            _log(f"[MEM] {self.label}: peak process RAM {peak_gb:.1f} GB | "
                 f"lowest free system RAM {self._lowest_free:.1f} GB")
        return False


def _install_onnxruntime() -> bool:
    """Try to install onnxruntime-directml using the embedded Python pip."""
    _log("Attempting to install onnxruntime-directml...")
    python_exe = sys.executable
    packages = ["onnxruntime-directml", "onnxruntime"]
    for pkg in packages:
        try:
            result = subprocess.run(
                [python_exe, "-m", "pip", "install", pkg, "--quiet"],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode == 0:
                _log(f"Successfully installed {pkg}")
                return True
        except Exception as e:
            _log(f"Exception during pip install of {pkg}: {e}")
    _log("All onnxruntime installation attempts failed.")
    return False


def _remove_background_pil(img: Image.Image) -> Image.Image:
    """Simple background removal using PIL threshold."""
    _log("PIL fallback: removing background via threshold...")
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    datas = img.getdata()
    new_data = []
    threshold = 240
    for item in datas:
        r, g, b, a = item
        if r > threshold and g > threshold and b > threshold:
            new_data.append((255, 255, 255, 0))
        else:
            new_data.append(item)
    img.putdata(new_data)
    return img


class Hunyuan3D21Generator(BaseGenerator):
    MODEL_ID = "hunyuan3d-2-1"
    DISPLAY_NAME = "Hunyuan3D 2.1"
    VRAM_GB = 6

    @property
    def _weights_dir(self) -> Path:
        """model_dir = /hunyuan3d-2-1/{generate|texture}; weights = parent."""
        if self.model_dir.name in ("generate", "texture"):
            return self.model_dir.parent
        return self.model_dir

    def is_downloaded(self) -> bool:
        if self.model_dir.name == "texture":
            check_file = self.model_dir / _PAINT_SUBFOLDER / "model_index.json"
        else:
            check_file = self.model_dir / _DIT_SUBFOLDER / "config.yaml"
        result = check_file.exists()
        _log(f"is_downloaded() [{self.model_dir.name}] -> {result} (checking {check_file})")
        return result

    def load(self) -> None:
        """Load pipeline into memory from local hy3dshape package."""
        _log("=== load() START ===")
        # [COMMUNITY] faulthandler writes a Python traceback to stderr if the
        # process crashes natively (access violation, abort...).  Without it
        # such crashes end with "exit code 1" and an empty log.
        try:
            import faulthandler
            faulthandler.enable(file=sys.stderr)  # native crash -> traceback in the log
        except Exception:
            pass
        if self._model is not None:
            _log("Model already loaded, skipping load().")
            return

        import torch

        _log(f"model_dir={self.model_dir}")
        _log(f"_weights_dir={self._weights_dir}")
        _log(f"Memory BEFORE load: {_mem_info()}")

        # [COMMUNITY] Hardware report in every log (no GPU kernels are run).  It
        # answers "which GPU architecture / PyTorch build is this?", the first
        # thing a bug report needs.  HY3D_PROBE=1 also runs the GPU self-test
        # (tiny kernels, one by one; each line is printed BEFORE its test, so a
        # crash points at the culprit) and writes hy3d_probe_report.txt.
        try:
            import hw_probe
            hw_probe.log_environment(_log)
            if os.environ.get("HY3D_PROBE") == "1":
                hw_probe.run_selftest(_log, out_path=hw_probe.default_report_path())
        except Exception as e:  # diagnostics must never stop the load
            _log(f"hw_probe failed (ignored): {type(e).__name__}: {e}")

        # Ensure extension dir is in path so hy3dshape can be imported
        if str(_EXTENSION_DIR) not in sys.path:
            sys.path.insert(0, str(_EXTENSION_DIR))

        # Import the community-optimised pipeline from the bundled hy3dshape package
        try:
            _log("Importing hy3dshape.pipelines ...")
            import hy3dshape.pipelines as local_pipelines
            _log("Import successful.")
        except Exception as e:
            _log(f"FAILED to import hy3dshape.pipelines: {e}")
            raise RuntimeError(f"Failed to import hy3dshape.pipelines from {_EXTENSION_DIR}: {e}") from e

        PipelineClass = getattr(local_pipelines, "Hunyuan3DDiTFlowMatchingPipeline", None)
        if PipelineClass is None:
            raise RuntimeError("Hunyuan3DDiTFlowMatchingPipeline not found in hy3dshape.pipelines.")

        _log(f"Pipeline class found: {PipelineClass.__name__}")

        device = "cuda" if torch.cuda.is_available() else ("mps" if sys.platform == "darwin" and torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if device == "cuda" else torch.float32
        _log(f"Selected device: {device} | dtype: {dtype}")

        shape_weights_dir = self._weights_dir / "generate"
        _log(f"Loading pipeline from: {shape_weights_dir}")
        # [COMMUNITY] Only logs an estimate / warning, never stops the load.
        _check_ram_for_load(shape_weights_dir / _DIT_SUBFOLDER)

        # --- PARCHE DE COMPATIBILIDAD PARA TRANSFORMERS / MODLY ---
        # Intercepta load_state_dict para renombrar las llaves de atención al vuelo
        # [COMMUNITY] The wrapper accepts **kwargs and forwards them, so callers
        # can still pass options such as assign=True (used by the optional
        # low-peak loader in pipelines.py).  Before, any extra keyword made the
        # wrapper fail with a TypeError.
        original_load_state_dict = torch.nn.Module.load_state_dict

        def patched_load_state_dict(self_module, state_dict, strict=True, **kwargs):
            new_sd = {}
            remapped = False
            for k, v in state_dict.items():
                new_k = k
                if ".attention.attention.query." in new_k:
                    new_k = new_k.replace(".attention.attention.query.", ".attention.q_proj.")
                    remapped = True
                elif ".attention.attention.key." in new_k:
                    new_k = new_k.replace(".attention.attention.key.", ".attention.k_proj.")
                    remapped = True
                elif ".attention.attention.value." in new_k:
                    new_k = new_k.replace(".attention.attention.value.", ".attention.v_proj.")
                    remapped = True
                elif ".attention.output.dense." in new_k:
                    new_k = new_k.replace(".attention.output.dense.", ".attention.o_proj.")
                    remapped = True
                new_sd[new_k] = v
            if remapped:
                _log(f"[Patch] Remapped state_dict keys for {self_module.__class__.__name__}")
            return original_load_state_dict(self_module, new_sd, strict=strict, **kwargs)

        torch.nn.Module.load_state_dict = patched_load_state_dict
        # ---------------------------------------------------------

        try:
            # [COMMUNITY] Measures the real RAM peak of the whole model load.
            with _PeakMemory("model load"):
                self._model = PipelineClass.from_pretrained(
                    str(shape_weights_dir),
                    subfolder=_DIT_SUBFOLDER,
                    use_safetensors=False,
                    device=device,
                    dtype=dtype,
                )
            _log(f"Model loaded successfully. Memory AFTER: {_mem_info()}")
            # [COMMUNITY] One line that answers "where is each part running and
            # why?" - the first thing to ask for in a bug report.
            try:
                dm = self._model._device_mgr
                _log(
                    f"Strategy={dm.strategy} ({dm.strategy_reason}) | diffusion on {self._model.device} "
                    f"| VAE on {self._model.vae_device} | VRAM={dm.vram_gb:.1f} GB"
                )
            except Exception:
                pass
        except Exception as e:
            _log(f"FAILED to load model: {e}")
            traceback.print_exc()
            raise
        finally:
            # Restaurar la función original de PyTorch pase lo que pase
            torch.nn.Module.load_state_dict = original_load_state_dict

        _log("=== load() END ===")

    def unload(self) -> None:
        """Free VRAM/RAM allocated to the model."""
        _log("=== unload() START ===")
        _log(f"Memory BEFORE unload: {_mem_info()}")
        super().unload()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass
        _log(f"Memory AFTER unload: {_mem_info()}")
        _log("=== unload() END ===")

    def generate(
        self,
        image_bytes: bytes,
        params: dict,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        node_name = self.model_dir.name
        _log(f"=== generate() START [node={node_name}] ===")
        if node_name == "texture":
            return self._run_texture(image_bytes, params, progress_cb, cancel_event)
        return self._run_generate(image_bytes, params, progress_cb, cancel_event)

    def _run_generate(self, image_bytes, params, progress_cb, cancel_event):
        _log(f"Params: {params}")
        _log(f"image_bytes: {len(image_bytes)} bytes")
        _log(f"Memory at start: {_mem_info()}")

        import torch

        num_steps      = int(params.get("num_inference_steps", 30))
        vert_count     = int(params.get("vertex_count", 0))
        octree_res     = int(params.get("octree_resolution", 256))
        guidance_scale = float(params.get("guidance_scale", 5.0))
        seed           = int(params.get("seed", -1))
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)

        image = self._preprocess(image_bytes)
        _log(f"Preprocess done. Memory: {_mem_info()}")
        self._check_cancelled(cancel_event)

        self._report(progress_cb, 12, "Generating 3D structure with Hunyuan3D 2.1 DiT...")
        stop_evt = threading.Event()
        if progress_cb:
            t = threading.Thread(
                target=smooth_progress,
                args=(progress_cb, 12, 88, "Sampling 3D latent vectors...", stop_evt),
                daemon=True,
            )
            t.start()

        try:
            with torch.inference_mode():
                generator = torch.Generator().manual_seed(seed)
                # =========================================================
                # [COMMUNITY] Chunk size for the mesh export
                # =========================================================
                # "chunks" = how many grid points the decoder handles at once.
                # Priority: 1) a "num_chunks" value from the Modly node,
                #           2) CPU-only machine -> 8000 (the original value,
                #              known to work on 16 GB machines),
                #           3) a GPU is present -> None, so the pipeline's
                #              SmartDeviceManager picks it from the strategy
                #              (8000 / 4000 on GPU, a RAM table on CPU).
                # The old code always forced 2000 whenever CUDA existed, which
                # was far too small for a CPU export.
                # =========================================================
                _nc = params.get("num_chunks")
                if _nc not in (None, "", 0, "0"):
                    effective_chunks = int(_nc)
                else:
                    # CPU-only keeps the original value (8000); with a GPU the pipeline decides.
                    effective_chunks = 8000 if not torch.cuda.is_available() else None
                _log(f"Calling pipeline: steps={num_steps}, octree={octree_res}, chunks={effective_chunks}. Memory: {_mem_info()}")
                outputs = self._model(
                    image=image,
                    num_inference_steps=num_steps,
                    octree_resolution=octree_res,
                    guidance_scale=guidance_scale,
                    num_chunks=effective_chunks,
                    generator=generator,
                    output_type="trimesh",
                )
            mesh = outputs[0] if isinstance(outputs, list) else outputs
            _log(f"Inference done. Mesh type: {type(mesh).__name__}")
            # [COMMUNITY] Which attention backend ended up being used (see safe_attention.py).
            try:
                from hy3dshape.safe_attention import get_sdpa_status
                _log(get_sdpa_status())
            except Exception:
                pass
        finally:
            stop_evt.set()

        self._check_cancelled(cancel_event)

        if vert_count > 0 and hasattr(mesh, "vertices") and len(mesh.vertices) > vert_count:
            self._report(progress_cb, 90, "Optimizing vertex count...")
            mesh = self._decimate(mesh, vert_count)

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}.glb"
        path = self.outputs_dir / name
        mesh.export(str(path))

        self._report(progress_cb, 100, "3D Generation Complete!")
        return path

    def _run_texture(self, image_bytes, params, progress_cb, cancel_event):
        _log("=== _run_texture() START ===")
        raise NotImplementedError(
            "Hunyuan3D 2.1 texture generation is not yet available.\n"
            "Please use the 'Generate Mesh' node for shape-only output."
        )

    def _preprocess(self, image_bytes: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(image_bytes))
        if "rembg" in sys.modules:
            mod_file = getattr(sys.modules["rembg"], "__file__", "") or ""
            if "_hy3dgen" in mod_file:
                del sys.modules["rembg"]

        saved_path = list(sys.path)
        sys.path = [p for p in sys.path if not p.rstrip("\\/").endswith("_hy3dgen")]

        # [COMMUNITY] BaseException on purpose - DO NOT change it to Exception.
        # rembg can raise SystemExit (which is NOT an Exception) when
        # onnxruntime is missing.  Catching only Exception would let it kill
        # the whole extension process with "exit code 1" and no traceback;
        # catching BaseException lets us install onnxruntime or fall back to
        # the plain-PIL background removal instead.
        try:
            import rembg
            try:
                return rembg.remove(img).convert("RGBA")
            except BaseException:
                session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
                return rembg.remove(img, session=session).convert("RGBA")
        except BaseException:
            if _install_onnxruntime():
                if "rembg" in sys.modules:
                    del sys.modules["rembg"]
                if "onnxruntime" in sys.modules:
                    del sys.modules["onnxruntime"]
                import rembg
                return rembg.remove(img).convert("RGBA")
        finally:
            sys.path = saved_path

        return _remove_background_pil(img)

    def _decimate(self, mesh, target_vertices: int):
        target_faces = max(4, target_vertices * 2)
        try:
            return mesh.simplify_quadric_decimation(target_faces)
        except Exception as exc:
            _log(f"Decimation skipped: {exc}")
            return mesh
