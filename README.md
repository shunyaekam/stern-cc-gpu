# Stern-CC-GPU

**Fast CUDA Canteaut–Chabaud + Stern (`p = 2 + 2`, `L = 16`) + `O(1)` logical-syndrome-filtered GF(2) distance upper-bound finder for CSS qLDPC codes.**

Drop-in compatible with the `RISGPU01` binary format used by [`unitaryfoundation/qldpc-challenge`](https://github.com/unitaryfoundation/qldpc-challenge) (`verify/ris_gpu.cu` / `verify/ris_gpu.py`).

## Why Stern-CC-GPU?

Standard Random Information Set (RIS) GPU kernels (`verify/ris_gpu.cu`) perform a full `O(k · n · nw)` Gaussian elimination per trial, keep all `n` columns in shared memory, scan a small prefix of row pairs (`--pair-depth`), and test every candidate codeword against `k` logical dual rows (`k · nw` ops per candidate).

`Stern-CC-GPU` combines five well-known coding-theory and GPU techniques into a single header-free CUDA binary:

1. **Host-precomputed `O(1)` logical syndrome `S`:** Precomputes `S[r, j] = <W_null[r], W_logical[j]> mod 2` once on the host and maintains it linearly during RREF and Canteaut–Chabaud swaps. Rejects trivial stabilizers in `O(ceil(k / 64))` bitwise ops (e.g., 3 `uint64` XOR/ORs for `k = 166`) before any popcount.
2. **Compact padded-SoA redundancy matrix `Q`:** Stores only the `r = n - k_null` redundancy columns in shared memory (`nw_Q = ceil(r / 64)` words, odd-padded row stride). For `n = 996, k = 166`, shared memory drops from `77.5 KB` (`ris_gpu.cu`) to `52.4 KB`, enabling execution on 64 KB-SMEM GPUs (e.g., T4) where `ris_gpu.cu` cannot launch.
3. **Warp-reduced parallel RREF + Lemire shuffle:** Parallel pivot search via `__shfl_down_sync` and division-free Fisher–Yates permutation.
4. **Canteaut–Chabaud incremental swaps (`c = 2`):** Exploits bit-`j` invariance on `Q` to step the Markov chain in shared memory without rerunning full RREF.
5. **100% all-pairs weight-2 scan + Stern `p = 2 + 2` (`L = 16`, 4 slots/bucket):** Evaluates all pairs in both halves and probes a 16-bit collision table per step.

## Benchmarks (NVIDIA L4, drop-in `RISGPU01` inputs)

Compared apples-to-apples against `unitaryfoundation/qldpc-challenge`'s `verify/ris_gpu.cu` (`--pair-depth 32`, `8,192` trials):

| Code (`[[n, k, d]]`) | `ris_gpu.cu` best weight | `ris_gpu.cu` time | `Stern-CC-GPU` best weight | `Stern-CC-GPU` time | Shared Memory (`Stern-CC` vs `ris_gpu`) |
| --- | --- | --- | --- | --- | --- |
| `[[840, 146, 26]]` | `102` | `0.75 s` | **`26`** (exact) | **`0.59 s`** | `44.5 KB` vs `66.1 KB` |
| `[[996, 166, 38]]` | `122` (X) / `134` (Z) | `1.05 s` | **`62`** | **`0.78 s`** | `52.4 KB` vs `77.5 KB` |
| `[[448, 8, 38]]` | — | — | **`38`** (exact) | **`2.10 s`** (`135.7k` steps/s) | fits < 64 KB |

> **Scope & honesty note:** `Stern-CC-GPU` is an **upper-bound** (heuristic) minimum-weight logical finder, not a lower-bound certifier. Because `p = 2 + 2` ISD searches weight-`<= 4` projections onto the `k_null` information bits, its per-step hit probability scales with `C(k_null, 4) C(n - k_null, d - 4) / C(n, d)`: it excels at fast screening and codes up to `n ~ 840` / `d <= 30`, whereas at `n ~ 950+` and `d >= 34` it should be paired with block-column restricted runs and local stabilizer-flip searchers (such as `sisyphus-qec` and `verify/gate_changed.py`).

## Build & Run

```bash
nvcc -O3 -arch=native stern_cc_gpu.cu -o stern_cc_gpu
```

Generate a `RISGPU01` binary from any CSS code (`H_X`, `H_Z`) using `unitaryfoundation/qldpc-challenge`'s `verify/ris_gpu.py`, then run:

```bash
./stern_cc_gpu input.risgpu --chains 512 --cc-steps 64 --swaps 2 --batches 16 --seed 42
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--chains N` | `512` | Independent CUDA-block Markov chains per batch |
| `--cc-steps M` | `64` | Canteaut–Chabaud + Stern steps per chain per batch |
| `--swaps C` | `2` | Incremental column swaps per CC step |
| `--batches B` | `1` | Sequential batches (re-seeded per batch) |
| `--target D` | `-1` | Early-stop grid as soon as a logical of weight `< D` is found |
| `--seed S` | `42` | 64-bit RNG seed |

The host always re-verifies the returned witness weight and logical anticommutation against `W_logical` and exits non-zero (`1`) if verification fails.

## Credits

- `RISGPU01` binary interface and baseline reference: [`unitaryfoundation/qldpc-challenge`](https://github.com/unitaryfoundation/qldpc-challenge) (`verify/ris_gpu.cu`, inspired by Muzhou Ma's `sqetch`, MIT License).
- Algorithmic foundations: Stern (1989) birthday-collision ISD; Canteaut & Chabaud (1998) incremental column-swap ISD.

## License

MIT — see [LICENSE](LICENSE).
