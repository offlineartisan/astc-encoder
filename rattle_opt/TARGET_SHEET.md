# TARGET_SHEET — ARM-software/astc-encoder

- **Upstream:** `ARM-software/astc-encoder`
- **Default / PR base branch:** `main` (HEAD `506714d`)
- **Checkout:** `/home/offlineartisan/code/rattle-scratchpad/astc-encoder`
- **Root license:** `Apache-2.0` (`LICENSE.txt`)
- **Target file license:** `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`, `Source/astcenc_lz_optimize.cpp:1-17`)
- **AI policy:** No AI ban in `CONTRIBUTING.md`, `README.md`, or `.github/`. `CONTRIBUTING.md` allows direct PRs for minor optimizations and bug fixes without a prior issue.
- **CLA / DCO:** None required (`CONTRIBUTING.md`: Apache-2.0 contribution licensing, no copyright assignment, no DCO requirement).
- **Formatter / style:** Matches surrounding C++20 code (tabs, Allman braces, `-Wall -Wextra -Wpedantic -Werror -Wshadow -Wdouble-promotion` with `-ffp-contract=off -fno-math-errno`).
- **Open overlapping PRs:** Only `#874` (`fix/block-info-hdr-in-ldr`), unrelated.

## Target

- **Function:** `apply_1d_convolution_3d` (`Source/astcenc_lz_optimize.cpp:2013-2145`)
- **Shipped callers:** `separable_convolve_3d()` (`Source/astcenc_lz_optimize.cpp:2161-2184`) ← `lz_rdo_setup()` (`Source/astcenc_lz_optimize.cpp:2375, 2408`) ← CLI `-rdo-lambda <v>` (`ASTCENC_FLG_USE_LZ_RDO`).
- **Contract regime:** `Regime B` (exact non-FMA IEEE-754 `binary32` operation order, `-ffp-contract=off`, 0 ULP).
- **Architecture:** Architecture-agnostic `vfloat` abstraction (`CONTRIBUTING.md` SIMD policy).
- **Planned optimization:**
  1. In `direction == 0`, pre-broadcast kernel weights once across rows and split the pixel loop into:
     - narrow row (`safe_width == 0`): branch-free clamped `[k_min, k_max]` scalar loop;
     - wide row (`safe_width > 0`): branch-free left border (`x < radius`), branch-free interior SIMD (`x < safe_end`), branch-free right interior scalar tail (`x < xdim - radius`), and branch-free right border (`x < xdim`).
  2. In `direction != 0`, pre-broadcast kernel weights once across slices/rows, hoist base source pointer `base_src = input + row_index + k0 * stride`, step `src += stride` (peeling the last tap to avoid forming a pointer past the end of the buffer), and split interior (`k0 == -radius && k1 == radius`, skipping the identity `1.0f * sum` multiply) from border (`overall_scale * sum`).
