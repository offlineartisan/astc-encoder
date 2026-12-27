# FLOW_LEDGER — ARM-software/astc-encoder

## Step 1: Baseline & Exploration
- Cloned `ARM-software/astc-encoder` at `506714d` (`main`).
- Confirmed `Apache-2.0` license in `LICENSE.txt` and `Source/astcenc_lz_optimize.cpp`.
- Built unmodified upstream baseline (`build-base`): `cmake -B build-base -G Ninja -DCMAKE_BUILD_TYPE=Release -DASTCENC_ISA_AVX2=ON -DASTCENC_UNITTEST=OFF -DASTCENC_CLI=ON -DASTCENC_WERROR=OFF && cmake --build build-base -j3` (13s, GNU 16.2.1).
- Baseline flags for `astcenc_lz_optimize.cpp`: `-O3 -DNDEBUG -std=c++20 -flto=auto -ffp-contract=off -fno-math-errno -mavx2 -mbmi -mbmi2 -mpopcnt -mf16c`.
- Verified `vfloat8::operator+` is `_mm256_add_ps` and `operator*` is `_mm256_mul_ps` (unfused IEEE-754 binary32).
- Golden CLI baseline (`Test/Images/Khronos/LDR-RGBA/ldr-rgba-base.png`, `6x6 -fastest -rdo-lambda 10 -j 1`):
  - SHA-256: `030c7f5ade47109ca47d43df2ccc2d183fb93840e53c2f327b285e22937cf3c3`
  - Coding time: `0.6695 s` (total `0.7275 s`), output `457K`.
- Preliminary pinned CPU-0 standalone benchmark (`conv_orig` vs `conv_opt2`, 31 rounds, 50 iters/round, AMD Ryzen 9 7900X3D, load avg ~13):
  - 0-byte `memcmp` diff on all 12 cases.
  - GCC 16.2.1 AVX2: 1.191x–3.781x median (1.307x–2.849x min) across all 12 cases.
  - Clang AVX2: 1.064x–2.694x median (1.068x–1.856x min) across all 12 cases.

## Step 2: Portable Rattle Proofs & FFI Bridge
- Crates: `//base:astc_encoder_base`, `//opt:astc_encoder_opt`, `//:astc_encoder_bridge`, `//:libastc_encoder_rattle.so` (133 KiB, zero heap allocation via `[f32x8; 15]`).
- All crates use `#![targets("x86_64-linux")]`, `#![total]`, `proved = True` (default), **0 axioms**, **0 `unsafe` blocks**, and **0 `dsp_core` duplicates** (`dup_scan.py --min 2`).
- Reuses `@rattle_dsp_proofs//dsp_core`: `add32`, `div32`, `fir_mac32`, `fir_mac_f32x8`, `scale_f32x8`, `load_f32x8`, `store_f32x8`, `clane_f32`, `lane_f32`, `zero32`, `canon`, `SimdLanes`.
- Proved theorems & kernels:
  - `mul_one_rounded`: `mul fmt one32 x ≡ rounded fmt x` for all non-sNaN floats (including `±0.0`, subnormals, `±∞`, canonical NaN).
  - `x_split_bounds`: border/interior partition bounds for `safe_width > 0`.
  - `conv_x_bound_eq_uncond_all`, `conv_x_bound_skip_suffix`, `conv_x_bound_skip_prefix_zero`, `conv_x_bound_eq_uncond_mid`: branchless X border & narrow-row tap-range equivalence.
  - `conv_x_left_border_opt`, `conv_x_right_border_opt`, `conv_x_mid_scalar_opt`, `conv_x_narrow_opt`: exact `canonicalize` parity with `conv_x_pixel_spec` / `conv_x_pixel_base`.
  - `conv_x_interior_f32x8_opt`: pre-broadcast `vweights` + hoisted `base_off = x - radius`, exact per-lane parity with `conv_x_interior_f32x8_base`.
  - `conv_yz_interior_f32x8_opt`: pre-broadcast `vweights` + hoisted `src += stride` (peeled final tap) + omitted `1.0f * sum` multiply, exact per-lane parity with `conv_tap_sum`.
  - `conv_yz_border_f32x8_opt`: pre-broadcast `vweights` + hoisted `src += stride` (peeled final tap) + `overall_scale * sum`, exact per-lane parity with `conv_yz_f32x8_base`.
- Verification:
  - `bazel test --nocache_test_results //base/... //opt/...`: 2/2 PASSED.
  - `bazel build //:astc_encoder_bridge //:libastc_encoder_rattle.so`: PASSED.
  - `objdump -d bazel-bin/libastc_encoder_rattle.so`: 261 `ymm`/`xmm` instructions; only 2 `ud2` in cold `_overflow`/`_panic` stubs (0 in hot loops).
  - FFI parity harness (`rattle_opt/harness/parity_and_bench.cpp`): `PASS: 0-bit diff across all Rattle FFI base/opt vs reference parity checks` (23 widths × 8 radii including `r=0,1,2,3,4,5,6,7`, 2D Y, 3D Z).
  - Rattle planted-bug check: changing `base_off + t` to `base_off + t + 1` in `opt/src/lib.rt` caused `bazel build //opt:astc_encoder_opt` to fail with 2 proof errors (`conv_x_interior_f32x8_opt-load_f32x8-v-requires` and loop preservation). Restored clean file and verified rebuild passed.
