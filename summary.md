## For *Big Brain* Programmers

If you're a real programmer (not like me), here you'll find the technical details you're looking for:

1. **Smart Device Manager (Auto-Hardware Detection)**  
   Automatically scans your machine to detect NVIDIA CUDA, AMD ROCm, Apple Silicon (MPS), or CPU-only environments, and picks a strategy based on the VRAM PyTorch reports: 8 GB or more runs everything on the GPU, less than that uses the Hybrid Strategy, and no GPU means CPU-only. The decision and the reason behind it are written to the log (`Strategy=GPU (16.0 GB VRAM >= 8.0 GB)`). Before, any AMD GPU on Windows was forced into Hybrid mode no matter how much VRAM it had; that was the cause of GitHub issue #1.

2. **Hybrid Strategy**  
   Runs heavy diffusion steps on your GPU for speed, but automatically offloads VRAM-hungry 3D Mesh Extraction to system RAM / CPU. This is the *"secret sauce"* that allows 4–8 GB VRAM laptops to complete generations without crashing. It is now used only for GPUs with less than 8 GB of VRAM (or shared-memory systems like Apple Silicon).

3. **Memory-Mapped Loading (optional)**  
   Can read the model checkpoint through virtual memory instead of copying it into RAM. It is **off by default** (`HY3D_MMAP=1` turns it on) because on Windows it was slower in my tests. Regardless of this option, each checkpoint section (DiT, VAE, conditioner) is released from RAM as soon as it has been loaded, so the next network is built with less memory in use.

4. **Anti-Memory-Bomb Patch**  
   Removes heavy `deepcopy` functions during image conditioning.

5. **Aggressive Garbage Collection**  
   Runs multi-pass memory cleanups after every generation to prevent memory leaks in continuous sessions.

6. **Smart Core Allocation**  
   Caps PyTorch thread usage to 75% of your available CPU cores instead of 100%. This keeps Windows responsive, prevents thermal throttling, and stops your entire system from freezing mid-generation. You can change it with `HY3D_CPU_THREADS`.

7. **Windows `torch.compile` Guard**  
   Automatically disables risky C++ compilation routines on every Windows system (before, only on Windows without a GPU), because they need a compiler most users don't have in their PATH and usually lead to instant application crashes.

8. **Adaptive Mesh Exporting**  
   Chooses the mesh chunk size from your strategy and your system RAM (and a safe octree resolution when none is given). The octree resolution you select in Modly always wins; this only fills in the blanks. You can force the chunk size with `HY3D_CHUNKS`.

9. **Pre-allocated Memory Tensors**  
   Replaces memory-heavy `torch.cat()` operations during 3D volume decoding with pre-allocated tensors. Eliminates 200% memory spikes that previously caused OOM crashes.

10. **Immediate Tensor Destruction**  
    Forces explicit `del` of intermediate chunk queries, directional tensors, and matrix logits inside loops.

11. **Fast GPU-to-CPU Hand-off**  
    Offloads 3D grid logits to system RAM and immediately purges GPU tensors *before* running CPU Marching Cubes algorithms.

12. **Hierarchical Octree Cleanup**  
    Clears PyTorch caching pools (`free_memory()`) between multi-resolution refinement levels to survive high-resolution 3D exports.

13. **GPU Export with Automatic CPU Fallback**  
    If the mesh export fails on the GPU (out of memory, or an operator your PyTorch build doesn't support, which is common on AMD under Windows), the log shows the real reason (`[EXPORT] GPU decode failed ...`) and the same export is finished on the CPU instead of crashing or hanging.

14. **Float32 CPU Export**  
    When the mesh export runs on the CPU, the VAE is converted to `float32`. Half precision is fast on GPUs but extremely slow on CPUs, and it was the reason a hybrid export could run for hours.

15. **Export Heartbeat**  
    Long CPU exports write a line to the log every 30 seconds with the percentage of the 3D grid already decoded, so a slow export never looks like a frozen one.

16. **Memory Measurement**  
    The log shows how much RAM each loading stage uses (`[MEM] DiT loaded: ...`) and the real peak of the whole load (`[MEM] model load: peak process RAM ...`). Useful to compare settings or to see where your RAM goes when the extension starts.

17. **Low-Peak Model Loading (experimental)**  
    Builds the big DiT network on PyTorch's `meta` device (no memory) and attaches the checkpoint tensors directly, instead of creating a `float32` copy next to the checkpoint. It lowers the loading peak, especially with a GPU. It is **off by default** (`HY3D_LOW_PEAK_LOAD=1`), and if anything fails it falls back to the normal loader by itself and says so in the log.

18. **Optional Switches (environment variables)**  
    `HY3D_STRATEGY=gpu|hybrid|cpu`, `HY3D_MIN_VRAM_GB`, `HY3D_CHUNKS`, `HY3D_CPU_THREADS`, `HY3D_MMAP`, `HY3D_LOW_PEAK_LOAD`, `HY3D_KV_CACHE` (experimental reuse of attention K/V while decoding), `HY3D_DISABLE_COMPILE` and `HY3D_SKIP_RAM_CHECK`. On Windows set one with `setx NAME VALUE` and restart Modly completely.

19. **Testing Status (the honest part)**  
    Tested: Windows, Ryzen 5, 16 GB RAM, no GPU (CPU-only path). **Not tested yet: AMD GPUs** (strategy `gpu`, GPU export and the GPU-to-CPU fallback were only checked with simulated objects). If you try it on a Radeon, please open an issue with the `Strategy=...` line and any `[EXPORT] GPU decode failed` line from your log.

---
> 💡 *You'll find detailed explanations inside the codebase files, tagged with `[COMMUNITY]` comments.*
