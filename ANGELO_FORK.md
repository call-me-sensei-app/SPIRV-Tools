# Angelo SPIRV-Tools Performance Fork (`angelo/main`)

High-performance, upstream-tracked fork of `KhronosGroup/SPIRV-Tools` (`spirv-opt`) targeting **mobile Vulkan (low-spec Android Adreno/Mali)** and **Apple Metal (iOS/macOS via SPIRV-Cross)** shader cooking and GPU occupancy.

- **`main`**: Pure, untouched mirror of `KhronosGroup/SPIRV-Tools` (`main`) for 1-click GitHub Sync Fork.
- **`angelo/main`** *(default)*: Clean patch stack branched from upstream `4f82367`.

---

## Verified Idle Benchmarks (Apple M4 Pro, 7 Mobile Game-Engine HLSL Shaders)

Every optimized `.spv` passes **independent upstream `spirv-val`**, `spirv-cross --msl --msl-version 20400 --msl-ios`, and Apple's **`xcrun --sdk iphoneos metal -c`** compiler plus `spirv_opt_cli_tools_tests`.

| Metric (7-Shader Aggregate) | Upstream `4f82367` | `angelo/main` | Improvement |
| :--- | ---: | ---: | ---: |
| `spirv-opt -O` total compile time | `41.89 ms` | **`37.27 ms`** | **`1.113×` faster** |
| Non-debug SPIR-V instructions | `4,075` | **`2,963`** | **`-27.3%` (`1.266×`)** |
| ALU + Memory + Branch instructions | `3,134` | **`2,021`** | **`-35.5%` (`1.370×`)** |
| Register Pressure Proxy (geomean) | `31.75` | **`24.60`** | **`-22.5%` (`1.291×`)** |
| `mobile_skinning_vert` peak live scalars | `66` | **`39`** | **`-40.9%`** |
| Apple iPhone Metal `.air` total bytecode | `66,512 B` | **`60,064 B`** | **`-9.7%` (`1.088×`)** |
| **Combined Geomean Score** | `1.000×` | **`1.154×`** | **`+15.4%`** |

---

## Included Optimizations
1. **Core Optimizer Engine Speedups:** Dense/inline `DefUseManager`, tighter `BasicBlock`/`Function`/`Module`/`Instruction` layouts, `PassManager` analysis-preservation propagation, and CLI allocator tuning (`1.33×` standalone `spirv-opt` speedup before adding extra quality passes).
2. **Mobile GPU Quality & Register-Pressure Passes (integrated into `-O`):**
   - `LocalImageRedundancyEliminationPass` (`--local-image-redundancy-elimination`): Deduplicates repeated image/sampler loads and `OpSampledImage` handles within basic blocks.
   - `ShaderCleanupPass` (`--shader-cleanup`): Read-only access-path & texture-sample CSE, trampoline block cleanup, vector lane extraction forwarding.
   - `LoopRerollPass` (`--loop-reroll`): Re-rolls unrolled static loop slices (multi-light, skinning, bloom, wave loops) while verifying dynamic access-chain legality, slashing shader size and live register count.
   - `LateShaderPass` (`--late-shader`): Compacts vector assembly, resource handles, and redundant component loads.
   - `RegisterPressureSchedulePass` + `RegisterPressureSchedulingPass` (`--register-pressure-scheduling`): Sinks and reorders side-effect-free instructions to minimize peak live SSA values for higher wave occupancy on register-limited mobile GPUs.

---

## Building

```bash
cmake -G Ninja -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPIRV-Headers_SOURCE_DIR=/path/to/SPIRV-Headers
ninja -C build spirv-opt spirv-val spirv-dis spirv-as
```

## Syncing Upstream Fixes

```bash
git remote add upstream https://github.com/KhronosGroup/SPIRV-Tools.git 2>/dev/null || true
git fetch upstream
git checkout main && git merge --ff-only upstream/main && git push origin main
git checkout angelo/main && git rebase upstream/main
```
