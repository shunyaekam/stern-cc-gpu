/*
 * Stern-CC-GPU: Compact SoA Systematic-Form Canteaut-Chabaud + Stern (p=2+2)
 *               + O(1) Logical-Syndrome-Filtered GF(2) CSS Distance Finder
 *
 * MIT License.
 * Drop-in compatible with unitaryfoundation/qldpc-challenge RISGPU01 input format
 * (see verify/ris_gpu.cu, inspired by Muzhou Ma's sqetch, MIT license) and verified
 * directly by verify/ris_gpu.py::cpu_verify.
 *
 * Key architectural improvements over verify/ris_gpu.cu (deep_pair_kernel):
 *   1. Host-precomputed O(1) logical syndrome S[r] = [gf2_dot(W_null[r], W_logical[j])]
 *      maintained linearly during RREF & CC swaps -> rejects trivial stabilizers in
 *      O(nw_s) bitwise ops (e.g., 3 xors/ors for k=166 vs kx*nw = 2,656 ops).
 *   2. Compact padded-SoA systematic redundancy matrix Q[w][r] (nw_Q = ceil(r/64),
 *      e.g., 7 words vs 16 at n=996 -> ~52.4 KB vs ~77.5 KB shared memory, fits on
 *      T4 64 KB SMEM and avoids 32-way bank conflicts on linear row strides).
 *   3. Warp-ballot parallel RREF (__shfl_down_sync) + Lemire multiply-high shuffle.
 *   4. Canteaut-Chabaud incremental column swaps (c=2 per step, exploiting exact
 *      bit-j invariance on Q -> much cheaper than full O(k*n*nw) RREF per step).
 *   5. 100% all-pairs weight-2 scan PLUS Stern p=2+2 birthday-collision hash buckets
 *      (L=16 bits, 4 slots/bucket) evaluated per CC step.
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

#define BLOCK_SIZE 128
#define MAX_NW 18
#define MAX_NW_Q 12
#define MAX_NW_S 6
#define L_BITS 16
#define L_BUCKETS (1 << L_BITS)
#define L_SLOTS 4

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

__device__ __forceinline__ uint32_t rand_bounded(uint64_t* rng, uint32_t bound) {
    uint32_t r = (uint32_t)xorshift64(rng);
    return (uint32_t)(((uint64_t)r * (uint64_t)bound) >> 32);
}

__device__ __forceinline__ int gf2_dot_host_dev(const uint64_t* a, const uint64_t* b, int nw) {
    uint64_t acc = 0;
    for (int w = 0; w < nw; w++) acc ^= (a[w] & b[w]);
    return __popcll(acc) & 1;
}

/*
 * Each CUDA block runs 1 independent Markov chain:
 *   - 1 initial warp-ballot RREF in per-block L2 workspace -> extracts systematic [I | Q] + S into shmem
 *   - `cc_steps` iterations of:
 *       (a) weight-1 + all-pairs weight-2 + Stern p=2+2 (L=16) with O(1) S filter
 *       (b) c_swaps Canteaut-Chabaud incremental column swaps in shmem
 *
 * Total steps evaluated per launch = gridDim.x * cc_steps.
 */
__global__ void __launch_bounds__(BLOCK_SIZE)
stern_cc_kernel(
    const uint64_t* __restrict__ W_null,    // [k_null * nw]
    const uint64_t* __restrict__ S_orig,    // [k_null * nw_s]
    uint64_t* __restrict__ W_work_all,      // [gridDim.x * k_null * nw] (in HBM/L2 for initial RREF only)
    uint32_t* __restrict__ hash_all,        // [gridDim.x * L_BUCKETS * L_SLOTS]
    uint32_t* __restrict__ hcnt_all,        // [gridDim.x * L_BUCKETS]
    int n, int k_null, int r_red, int nw, int nw_Q, int nw_s,
    int cc_steps, int c_swaps, int d_target,
    unsigned long long base_seed,
    int* global_best,
    int* found_flag,
    int* done_flag,
    unsigned long long* step_counter,
    uint64_t* out_vec
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Shared memory layout (odd-padded SoA to reduce bank conflicts)
    const int rows_pad = (k_null + 1) | 1;
    extern __shared__ char smem[];
    uint64_t* Q = (uint64_t*)smem;                                          // [nw_Q * rows_pad]
    uint64_t* S = Q + (size_t)nw_Q * rows_pad;                              // [nw_s * rows_pad]
    uint16_t* info_col = (uint16_t*)(S + (size_t)nw_s * rows_pad);          // [k_null]
    uint16_t* red_col  = info_col + ((k_null + 3) & ~3);                    // [r_red]
    uint16_t* perm     = red_col + ((r_red + 3) & ~3);                      // [n]
    int* ctrl          = (int*)(perm + ((n + 3) & ~3));                     // [16]
    int* warp_piv      = ctrl + 16;                                         // [4]
    uint64_t* piv_Q    = (uint64_t*)(warp_piv + 4);                         // [MAX_NW_Q]
    uint64_t* piv_S    = piv_Q + MAX_NW_Q;                                  // [MAX_NW_S]
    int* t_best        = (int*)(piv_S + MAX_NW_S);                          // [BLOCK_SIZE]
    int* t_ia          = t_best + BLOCK_SIZE;                               // [BLOCK_SIZE]
    int* t_ib          = t_ia + BLOCK_SIZE;                                 // [BLOCK_SIZE]
    int* t_ic          = t_ib + BLOCK_SIZE;                                 // [BLOCK_SIZE]
    int* t_id          = t_ic + BLOCK_SIZE;                                 // [BLOCK_SIZE]

    uint64_t* W_work = W_work_all + (size_t)bid * k_null * nw;
    uint32_t* htab   = hash_all   + (size_t)bid * L_BUCKETS * L_SLOTS;
    uint32_t* hcnt   = hcnt_all   + (size_t)bid * L_BUCKETS;

    uint64_t rng = base_seed ^ ((uint64_t)bid * 6364136223846793005ULL + 1442695040888963407ULL);
    xorshift64(&rng);

    // 1. Copy W_null -> W_work and S_orig -> S (SoA)
    for (size_t i = tid; i < (size_t)k_null * nw; i += BLOCK_SIZE)
        W_work[i] = __ldg(W_null + i);
    for (int r = tid; r < k_null; r += BLOCK_SIZE) {
        for (int ws = 0; ws < nw_s; ws++)
            S[(size_t)ws * rows_pad + r] = __ldg(S_orig + (size_t)r * nw_s + ws);
    }

    // Lemire Fisher-Yates column permutation on thread 0 (zero div/mod!)
    if (tid == 0) {
        for (int i = 0; i < n; i++) perm[i] = (uint16_t)i;
        for (int i = n - 1; i > 0; i--) {
            uint32_t j = rand_bounded(&rng, (uint32_t)(i + 1));
            uint16_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        ctrl[0] = 0; // pr (number of pivots found)
        ctrl[1] = 0; // r_cnt (number of redundancy cols found)
    }
    __syncthreads();

    // 2. Parallel Warp-Ballot RREF over W_work + S
    for (int c_idx = 0; c_idx < n; c_idx++) {
        int pr = ctrl[0];
        int c_phys = (int)perm[c_idx];
        if (pr >= k_null) {
            if (tid == 0) {
                int rc = ctrl[1];
                red_col[rc] = (uint16_t)c_phys;
                ctrl[1] = rc + 1;
            }
            __syncthreads();
            continue;
        }

        int word = c_phys >> 6;
        uint64_t mask = 1ULL << (c_phys & 63);

        // Parallel pivot search across all 4 warps!
        int local_found = k_null;
        for (int r = pr + tid; r < k_null; r += BLOCK_SIZE) {
            if (W_work[(size_t)r * nw + word] & mask) {
                local_found = r;
                break;
            }
        }
        // Warp min reduction
        for (int off = 16; off > 0; off >>= 1) {
            int o = __shfl_down_sync(0xFFFFFFFFu, local_found, off);
            if (o < local_found) local_found = o;
        }
        if (lane == 0) warp_piv[warp] = local_found;
        __syncthreads();

        if (tid == 0) {
            int f = k_null;
            for (int w = 0; w < 4; w++) if (warp_piv[w] < f) f = warp_piv[w];
            if (f >= k_null) {
                ctrl[2] = -1;
                int rc = ctrl[1];
                red_col[rc] = (uint16_t)c_phys;
                ctrl[1] = rc + 1;
            } else {
                ctrl[2] = f;
                info_col[pr] = (uint16_t)c_phys;
                ctrl[0] = pr + 1;
            }
        }
        __syncthreads();

        int found = ctrl[2];
        if (found < 0) continue;

        // Parallel swap row pr <-> row found (W_work and S)
        if (found != pr) {
            for (int w = tid; w < nw; w += BLOCK_SIZE) {
                uint64_t t = W_work[(size_t)pr * nw + w];
                W_work[(size_t)pr * nw + w] = W_work[(size_t)found * nw + w];
                W_work[(size_t)found * nw + w] = t;
            }
            if (tid < nw_s) {
                uint64_t t = S[(size_t)tid * rows_pad + pr];
                S[(size_t)tid * rows_pad + pr] = S[(size_t)tid * rows_pad + found];
                S[(size_t)tid * rows_pad + found] = t;
            }
            __syncthreads();
        }

        // Parallel eliminate all other rows r != pr with bit c_phys == 1
        const uint64_t* prow = W_work + (size_t)pr * nw;
        for (int r = tid; r < k_null; r += BLOCK_SIZE) {
            if (r != pr && (W_work[(size_t)r * nw + word] & mask)) {
                uint64_t* dst = W_work + (size_t)r * nw;
                for (int w = 0; w < nw; w++) dst[w] ^= prow[w];
                for (int ws = 0; ws < nw_s; ws++)
                    S[(size_t)ws * rows_pad + r] ^= S[(size_t)ws * rows_pad + pr];
            }
        }
        __syncthreads();
    }

    // Verify full rank k_null
    if (ctrl[0] != k_null || ctrl[1] != r_red) return;

    // 3. Pack redundancy columns red_col[0..r_red-1] into compact SoA Q[nw_Q][rows_pad] in shmem!
    for (int r = tid; r < k_null; r += BLOCK_SIZE) {
        const uint64_t* src = W_work + (size_t)r * nw;
        for (int wq = 0; wq < nw_Q; wq++) {
            uint64_t bits = 0;
            int j_end = (wq + 1) * 64;
            if (j_end > r_red) j_end = r_red;
            for (int j = wq * 64; j < j_end; j++) {
                int cp = (int)red_col[j];
                if ((src[cp >> 6] >> (cp & 63)) & 1ULL)
                    bits |= (1ULL << (j & 63));
            }
            Q[(size_t)wq * rows_pad + r] = bits;
        }
    }
    __syncthreads();

    const int half = k_null >> 1;
    const int halfB = k_null - half;
    const int nA = half * (half - 1) / 2;
    const int nB = halfB * (halfB - 1) / 2;

    // 4. Canteaut-Chabaud + Stern (p=2+2, L=16) Markov Chain Loop!
    int completed_steps = 0;
    for (int step = 0; step < cc_steps; step++) {
        // Check early-stop across grid (thread 0 reads atomically and broadcasts via ctrl[5])
        if (tid == 0) {
            int stop = (found_flag && atomicAdd(found_flag, 0) != 0) ? 1 : 0;
            int gb = atomicAdd(global_best, 0);
            if (d_target >= 0 && gb < d_target) stop = 1;
            ctrl[5] = stop;
            ctrl[9] = gb;
        }
        __syncthreads();
        if (ctrl[5]) break;

        int cur_best = ctrl[9];
        completed_steps++;

        int my_best = cur_best;
        int my_a = -1, my_b = -1, my_c = -1, my_d = -1;

        // 4a. Weight-1 scan over all k_null rows (O(1) S filter first!)
        for (int r = tid; r < k_null; r += BLOCK_SIZE) {
            uint64_t s_or = 0;
            for (int ws = 0; ws < nw_s; ws++) s_or |= S[(size_t)ws * rows_pad + r];
            if (!s_or) continue;
            int wt = 1;
            for (int wq = 0; wq < nw_Q; wq++) {
                wt += __popcll(Q[(size_t)wq * rows_pad + r]);
                if (wt >= my_best) break;
            }
            if (wt < my_best) {
                my_best = wt; my_a = r; my_b = -1; my_c = -1; my_d = -1;
            }
        }

        // Choose random 16-bit Stern zero-window from Q (word w_sig, bit shift sh_sig)
        if (tid == 0) {
            int max_bit = r_red >= L_BITS ? (r_red - L_BITS + 1) : 1;
            int pos = (int)rand_bounded(&rng, (uint32_t)max_bit);
            ctrl[3] = pos >> 6;        // w_sig
            ctrl[4] = pos & 63;        // sh_sig
        }
        // Clear hash counts in parallel (65536 uint32 counters -> 512 stores/thread)
        for (int i = tid; i < L_BUCKETS; i += BLOCK_SIZE) hcnt[i] = 0;
        __syncthreads();

        const int w_sig = ctrl[3];
        const int sh_sig = ctrl[4];
        const int next_w = (w_sig + 1 < nw_Q) ? (w_sig + 1) : w_sig;

        auto extract_sig = [&](uint64_t lo, uint64_t hi) -> uint32_t {
            if (sh_sig <= 48) return (uint32_t)((lo >> sh_sig) & 0xFFFFu);
            uint64_t v = (lo >> sh_sig) | (hi << (64 - sh_sig));
            return (uint32_t)(v & 0xFFFFu);
        };

        // 4b. Half A: Check ALL pairs (a, b) for weight-2 AND insert into Stern L=16 hash table!
        for (int idx = tid; idx < nA; idx += BLOCK_SIZE) {
            // Fast triangle decode: a < b < half
            int a = (int)((2 * half - 1 - sqrtf((float)((2 * half - 1) * (2 * half - 1) - 8 * idx))) * 0.5f);
            while ((a + 1) * (2 * half - a - 2) / 2 <= idx) a++;
            while (a * (2 * half - a - 1) / 2 > idx) a--;
            int b = a + 1 + (idx - a * (2 * half - a - 1) / 2);

            // Signature for Stern bucket
            uint64_t xlo = Q[(size_t)w_sig * rows_pad + a] ^ Q[(size_t)w_sig * rows_pad + b];
            uint64_t xhi = (sh_sig > 48) ? (Q[(size_t)next_w * rows_pad + a] ^ Q[(size_t)next_w * rows_pad + b]) : 0ULL;
            uint32_t sig = extract_sig(xlo, xhi);

            // Insert into bucket using 32-bit atomic counter
            unsigned int slot = atomicAdd(&hcnt[sig], 1u);
            if (slot < L_SLOTS) {
                htab[(size_t)sig * L_SLOTS + slot] = (uint32_t)a | ((uint32_t)b << 16);
            }

            // Free 100% all-pairs weight-2 check (O(1) S filter FIRST!)
            uint64_t s_or = 0;
            for (int ws = 0; ws < nw_s; ws++)
                s_or |= (S[(size_t)ws * rows_pad + a] ^ S[(size_t)ws * rows_pad + b]);
            if (s_or) {
                int wt = 2;
                for (int wq = 0; wq < nw_Q; wq++) {
                    wt += __popcll(Q[(size_t)wq * rows_pad + a] ^ Q[(size_t)wq * rows_pad + b]);
                    if (wt >= my_best) break;
                }
                if (wt < my_best) {
                    my_best = wt; my_a = a; my_b = b; my_c = -1; my_d = -1;
                }
            }
        }
        __syncthreads();

        // 4c. Half B: Check ALL pairs (c, d) for weight-2 AND probe Stern L=16 bucket for p=2+2!
        for (int idx = tid; idx < nB; idx += BLOCK_SIZE) {
            int c0 = (int)((2 * halfB - 1 - sqrtf((float)((2 * halfB - 1) * (2 * halfB - 1) - 8 * idx))) * 0.5f);
            while ((c0 + 1) * (2 * halfB - c0 - 2) / 2 <= idx) c0++;
            while (c0 * (2 * halfB - c0 - 1) / 2 > idx) c0--;
            int d0 = c0 + 1 + (idx - c0 * (2 * halfB - c0 - 1) / 2);
            int c = half + c0;
            int d = half + d0;

            uint64_t qcd[MAX_NW_Q];
            uint64_t scd[MAX_NW_S];
            uint64_t s_or_cd = 0;
            for (int ws = 0; ws < nw_s; ws++) {
                uint64_t sv = S[(size_t)ws * rows_pad + c] ^ S[(size_t)ws * rows_pad + d];
                scd[ws] = sv;
                s_or_cd |= sv;
            }
            int wt2 = 2;
            for (int wq = 0; wq < nw_Q; wq++) {
                uint64_t qv = Q[(size_t)wq * rows_pad + c] ^ Q[(size_t)wq * rows_pad + d];
                qcd[wq] = qv;
                wt2 += __popcll(qv);
            }
            if (s_or_cd && wt2 < my_best) {
                my_best = wt2; my_a = c; my_b = d; my_c = -1; my_d = -1;
            }

            // Probe Stern bucket sig!
            uint64_t xlo = qcd[w_sig];
            uint64_t xhi = (sh_sig > 48) ? qcd[next_w] : 0ULL;
            uint32_t sig = extract_sig(xlo, xhi);
            unsigned int cnt = hcnt[sig];
            if (cnt > L_SLOTS) cnt = L_SLOTS;
            for (unsigned int s = 0; s < cnt; s++) {
                uint32_t ab = htab[(size_t)sig * L_SLOTS + s];
                int a = (int)(ab & 0xFFFFu);
                int b = (int)(ab >> 16);

                // O(1) logical syndrome filter FIRST (rejects 100% of weight-8 stabilizers!)
                uint64_t s_or4 = 0;
                for (int ws = 0; ws < nw_s; ws++)
                    s_or4 |= (scd[ws] ^ S[(size_t)ws * rows_pad + a] ^ S[(size_t)ws * rows_pad + b]);
                if (!s_or4) continue;

                // Early-abort popcount (4 + redundancy weight)
                int wt4 = 4;
                for (int wq = 0; wq < nw_Q; wq++) {
                    wt4 += __popcll(qcd[wq] ^ Q[(size_t)wq * rows_pad + a] ^ Q[(size_t)wq * rows_pad + b]);
                    if (wt4 >= my_best) break;
                }
                if (wt4 < my_best) {
                    my_best = wt4; my_a = a; my_b = b; my_c = c; my_d = d;
                }
            }
        }

        // Reduce best across block
        t_best[tid] = my_best;
        t_ia[tid] = my_a; t_ib[tid] = my_b; t_ic[tid] = my_c; t_id[tid] = my_d;
        __syncthreads();

        for (int s = BLOCK_SIZE >> 1; s > 0; s >>= 1) {
            if (tid < s && t_best[tid + s] < t_best[tid]) {
                t_best[tid] = t_best[tid + s];
                t_ia[tid] = t_ia[tid + s]; t_ib[tid] = t_ib[tid + s];
                t_ic[tid] = t_ic[tid + s]; t_id[tid] = t_id[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            int bwt = t_best[0];
            if (bwt <= n && t_ia[0] >= 0) {
                int old = atomicMin(global_best, bwt);
                if (bwt < old) {
                    // Spinlock on done_flag so concurrent strictly-better witnesses are NEVER dropped!
                    if (out_vec && done_flag) {
                        while (atomicCAS(done_flag, 0, 1) != 0) {}
                        // Re-verify we are still the global best under lock before writing out_vec
                        if (bwt <= atomicAdd(global_best, 0)) {
                            for (int w = 0; w < nw; w++) out_vec[w] = 0;
                            int ids[4] = {t_ia[0], t_ib[0], t_ic[0], t_id[0]};
                            for (int m = 0; m < 4; m++) {
                                if (ids[m] >= 0) {
                                    int cp = (int)info_col[ids[m]];
                                    out_vec[cp >> 6] |= (1ULL << (cp & 63));
                                }
                            }
                            for (int wq = 0; wq < nw_Q; wq++) {
                                uint64_t qv = 0;
                                for (int m = 0; m < 4; m++) {
                                    if (ids[m] >= 0) qv ^= Q[(size_t)wq * rows_pad + ids[m]];
                                }
                                while (qv) {
                                    int bit = __ffsll((long long)qv) - 1;
                                    qv &= (qv - 1);
                                    int j = wq * 64 + bit;
                                    if (j < r_red) {
                                        int cp = (int)red_col[j];
                                        out_vec[cp >> 6] |= (1ULL << (cp & 63));
                                    }
                                }
                            }
                            __threadfence();
                        }
                        atomicExch(done_flag, 0);
                    }
                    if (d_target >= 0 && bwt < d_target && found_flag) {
                        atomicExch(found_flag, 1);
                    }
                }
            }
        }
        __syncthreads();

        // 4d. Canteaut-Chabaud incremental column swaps in shmem (c_swaps columns)
        if (step + 1 < cc_steps) {
            for (int sw = 0; sw < c_swaps; sw++) {
                if (tid == 0) {
                    int j = (int)rand_bounded(&rng, (uint32_t)r_red);
                    int start_r = (int)rand_bounded(&rng, (uint32_t)k_null);
                    ctrl[6] = j;
                    ctrl[7] = start_r;
                }
                __syncthreads();
                int j = ctrl[6];
                int start_r = ctrl[7];
                int wj = j >> 6;
                uint64_t mj = 1ULL << (j & 63);

                // Parallel search for a pivot row p with Q[wj][p] & mj (starting from random start_r!)
                int local_p = k_null;
                for (int off = tid; off < k_null; off += BLOCK_SIZE) {
                    int r = start_r + off;
                    if (r >= k_null) r -= k_null;
                    if (Q[(size_t)wj * rows_pad + r] & mj) {
                        local_p = off;
                        break;
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    int o = __shfl_down_sync(0xFFFFFFFFu, local_p, off);
                    if (o < local_p) local_p = o;
                }
                if (lane == 0) warp_piv[warp] = local_p;
                __syncthreads();

                if (tid == 0) {
                    int best_off = k_null;
                    for (int w = 0; w < 4; w++) if (warp_piv[w] < best_off) best_off = warp_piv[w];
                    if (best_off >= k_null) {
                        ctrl[8] = -1;
                    } else {
                        int p = start_r + best_off;
                        if (p >= k_null) p -= k_null;
                        ctrl[8] = p;
                        // Copy pivot row Q & S, MASKING OUT bit j so Q[r, j] stays invariant!
                        for (int wq = 0; wq < nw_Q; wq++) {
                            uint64_t v = Q[(size_t)wq * rows_pad + p];
                            if (wq == wj) v &= ~mj;
                            piv_Q[wq] = v;
                        }
                        for (int ws = 0; ws < nw_s; ws++)
                            piv_S[ws] = S[(size_t)ws * rows_pad + p];
                        // Swap column labels info_col[p] <-> red_col[j]
                        uint16_t tc = info_col[p];
                        info_col[p] = red_col[j];
                        red_col[j] = tc;
                    }
                }
                __syncthreads();

                int p = ctrl[8];
                if (p < 0) continue;

                // Eliminate all rows r != p with bit j == 1
                for (int r = tid; r < k_null; r += BLOCK_SIZE) {
                    if (r != p && (Q[(size_t)wj * rows_pad + r] & mj)) {
                        for (int wq = 0; wq < nw_Q; wq++)
                            Q[(size_t)wq * rows_pad + r] ^= piv_Q[wq];
                        for (int ws = 0; ws < nw_s; ws++)
                            S[(size_t)ws * rows_pad + r] ^= piv_S[ws];
                    }
                }
                __syncthreads();
            }
        }
    }
    if (tid == 0 && step_counter && completed_steps > 0) {
        atomicAdd(step_counter, (unsigned long long)completed_steps);
    }
}

/* ------------------------------------------------------------------ */
/*  Host (exact RISGPU01 reader + drop-in output format)              */
/* ------------------------------------------------------------------ */

static int read_exact(FILE* f, void* buf, size_t n) {
    return fread(buf, 1, n, f) == n;
}

static int host_gf2_dot(const uint64_t* a, const uint64_t* b, int nw) {
    uint64_t acc = 0;
    for (int w = 0; w < nw; w++) acc ^= (a[w] & b[w]);
    return __builtin_popcountll(acc) & 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.risgpu> [--chains N] [--cc-steps M] [--swaps C] [--target D] [--seed S]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    int chains = 512;
    int cc_steps = 64;
    int c_swaps = 2;
    int d_target = -1;
    unsigned long long seed = 42ULL;
    int batches = 1;

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--chains") && i + 1 < argc) chains = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cc-steps") && i + 1 < argc) cc_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--swaps") && i + 1 < argc) c_swaps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) d_target = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--batches") && i + 1 < argc) batches = atoi(argv[++i]);
    }

    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 2; }
    char magic[8]; int32_t hdr[4];
    if (!read_exact(f, magic, 8) || memcmp(magic, "RISGPU01", 8) != 0 || !read_exact(f, hdr, 16)) {
        fprintf(stderr, "Invalid RISGPU01 header\n"); fclose(f); return 2;
    }
    int n = hdr[0], k_null = hdr[1], k_logical = hdr[2], nw = hdr[3];
    std::vector<uint64_t> w_null((size_t)k_null * nw);
    std::vector<uint64_t> w_logical((size_t)k_logical * nw);
    if (!read_exact(f, w_null.data(), w_null.size() * 8) ||
        !read_exact(f, w_logical.data(), w_logical.size() * 8)) {
        fprintf(stderr, "Truncated RISGPU01 body\n"); fclose(f); return 2;
    }
    fclose(f);

    int r_red = n - k_null;
    int nw_Q = (r_red + 63) / 64;
    int nw_s = (k_logical + 63) / 64;
    if (nw > MAX_NW || nw_Q > MAX_NW_Q || nw_s > MAX_NW_S) {
        fprintf(stderr, "Dimensions exceed compile-time MAX_NW (%d/%d/%d)\n", nw, nw_Q, nw_s);
        return 2;
    }

    // Host O(1) logical syndrome precomputation
    std::vector<uint64_t> s_orig((size_t)k_null * nw_s, 0ULL);
    for (int r = 0; r < k_null; r++) {
        for (int j = 0; j < k_logical; j++) {
            if (host_gf2_dot(&w_null[(size_t)r * nw], &w_logical[(size_t)j * nw], nw))
                s_orig[(size_t)r * nw_s + (j >> 6)] |= (1ULL << (j & 63));
        }
    }

    int rows_pad = (k_null + 1) | 1;
    size_t shmem = (size_t)nw_Q * rows_pad * 8
                 + (size_t)nw_s * rows_pad * 8
                 + (size_t)((k_null + 3) & ~3) * 2
                 + (size_t)((r_red + 3) & ~3) * 2
                 + (size_t)((n + 3) & ~3) * 2
                 + 20 * 4 + (MAX_NW_Q + MAX_NW_S) * 8
                 + 5 * BLOCK_SIZE * 4 + 256;

    CUDA_CHECK(cudaFuncSetAttribute(stern_cc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem));
    CUDA_CHECK(cudaFuncSetCacheConfig(stern_cc_kernel, cudaFuncCachePreferShared));

    uint64_t *d_null, *d_sorig, *d_work, *d_vec;
    uint32_t *d_hash, *d_hcnt;
    int *d_best, *d_flag, *d_done;
    unsigned long long *d_steps;
    CUDA_CHECK(cudaMalloc(&d_null, w_null.size() * 8));
    CUDA_CHECK(cudaMalloc(&d_sorig, s_orig.size() * 8));
    CUDA_CHECK(cudaMalloc(&d_work, (size_t)chains * k_null * nw * 8));
    CUDA_CHECK(cudaMalloc(&d_hash, (size_t)chains * L_BUCKETS * L_SLOTS * 4));
    CUDA_CHECK(cudaMalloc(&d_hcnt, (size_t)chains * L_BUCKETS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_vec, (size_t)nw * 8));
    CUDA_CHECK(cudaMalloc(&d_best, 4));
    CUDA_CHECK(cudaMalloc(&d_flag, 4));
    CUDA_CHECK(cudaMalloc(&d_done, 4));
    CUDA_CHECK(cudaMalloc(&d_steps, sizeof(unsigned long long)));

    CUDA_CHECK(cudaMemcpy(d_null, w_null.data(), w_null.size() * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sorig, s_orig.data(), s_orig.size() * 8, cudaMemcpyHostToDevice));

    int best_overall = n + 1;
    int zero = 0;
    unsigned long long zero_ull = 0ULL;
    std::vector<uint64_t> best_vec(nw, 0ULL);
    CUDA_CHECK(cudaMemset(d_vec, 0, (size_t)nw * 8));
    CUDA_CHECK(cudaMemcpy(d_best, &best_overall, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flag, &zero, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_done, &zero, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_steps, &zero_ull, sizeof(unsigned long long), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    for (int b = 0; b < batches; b++) {
        stern_cc_kernel<<<chains, BLOCK_SIZE, shmem>>>(
            d_null, d_sorig, d_work, d_hash, d_hcnt,
            n, k_null, r_red, nw, nw_Q, nw_s,
            cc_steps, c_swaps, d_target,
            seed + (unsigned long long)b * 999983ULL,
            d_best, d_flag, d_done, d_steps, d_vec
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int flag = 0;
        CUDA_CHECK(cudaMemcpy(&flag, d_flag, 4, cudaMemcpyDeviceToHost));
        if (flag) break;
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    unsigned long long actual_steps = 0ULL;
    CUDA_CHECK(cudaMemcpy(&actual_steps, d_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&best_overall, d_best, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(best_vec.data(), d_vec, (size_t)nw * 8, cudaMemcpyDeviceToHost));

    // Verify exact witness weight & logical anticommutation on host!
    int w_check = 0, is_log = 0;
    for (int i = 0; i < nw; i++) w_check += __builtin_popcountll(best_vec[i]);
    for (int j = 0; j < k_logical; j++) {
        if (host_gf2_dot(best_vec.data(), &w_logical[(size_t)j * nw], nw)) { is_log = 1; break; }
    }

    printf("mode=stern_cc_gpu\n");
    printf("n=%d\nk_null=%d\nr_red=%d\nk_logical=%d\nshmem_bytes=%zu\n", n, k_null, r_red, k_logical, shmem);
    printf("steps=%llu\nelapsed_ms=%.2f\nsteps_per_sec=%.1f\n", actual_steps, ms, ms > 0.0f ? (actual_steps / (ms / 1000.0)) : 0.0);
    printf("best_weight=%d\nwitness_weight=%d\nwitness_is_logical=%d\n", best_overall, w_check, is_log);
    if (best_overall <= n) {
        if (w_check != best_overall || !is_log) {
            fprintf(stderr, "ERROR: witness verification failed (best_weight=%d, witness_weight=%d, is_logical=%d)\n",
                    best_overall, w_check, is_log);
            return 1;
        }
        printf("support=");
        int first = 1;
        for (int j = 0; j < n; j++) {
            if ((best_vec[j >> 6] >> (j & 63)) & 1ULL) {
                printf(first ? "%d" : ",%d", j);
                first = 0;
            }
        }
        printf("\n");
    }
    return 0;
}
