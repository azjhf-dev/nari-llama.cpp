# Hardware run: NariQ trellis ops on an RDNA3 GPU (7900 XTX)

Nothing here has been run on AMD hardware yet. Software-Vulkan (llvmpipe) results only.
Run these on the real box and keep the full output.

1. Driver check: `vulkaninfo --summary` (needs RADV/Mesa or AMDVLK; the device line should name the Radeon RX 7900 XTX).
2. Toolchain and build (Ubuntu 22.04-like, no root, 16GB+ RAM recommended):

       git clone -b rdna3-vulkan https://github.com/azjhf-dev/nari-llama.cpp && cd nari-llama.cpp
       bash nariq/rdna3/setup-toolchain.sh
       bash nariq/rdna3/check.sh
       cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build --target test-trellis -j

3. Correctness, the pass line is the final message:

       ./build/bin/test-trellis Vulkan0
       # expect: TRL1-6: CPU embeddings/bands and backend products/transforms/permutations/batches passed

4. Report back: `vulkaninfo --summary`, the check.sh output, and the test-trellis output (or the first failure line).

Model perplexity/KL runs come after step 3 passes. Qwen3.8-27B-NariQ needs VRAM for weights plus context; fit is not yet established.
