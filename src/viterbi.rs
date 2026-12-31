//! Viterbi convolutional decoder — rate-1/2, K=7 (CCSDS/NASA/3GPP standard).
//!
//! Implements the classic Viterbi algorithm with Add-Compare-Select (ACS) trellis
//! search for binary convolutional codes of rate 1/2.  The standard K=7 code
//! (generators $G_0 = 0o133$, $G_1 = 0o171$) is the baseline convolutional
//! code of CCSDS 131.0-B-3 ("TM Synchronization and Channel Coding") — the
//! same code NASA/JPL flew on Voyager and Cassini, and the code many 3GPP
//! profiles also use (LTE PDCCH tail-biting variant, Turbo component
//! encoder, etc.). See "CCSDS conformance" below for exactly what that
//! does and does not cover.
//!
//! # Algorithm
//!
//! For a constraint length $K$ and rate $1/2$ code, the encoder maintains a
//! $(K-1)$-bit shift register.  At each step, one input bit and the register
//! produce two output bits via
//! $$
//!   c_0 = \bigoplus_{i=0}^{K-1} u_{n-i} \cdot g_0^{(i)}, \quad
//!   c_1 = \bigoplus_{i=0}^{K-1} u_{n-i} \cdot g_1^{(i)}
//! $$
//! where $g_0, g_1$ are the generator polynomials in binary.
//!
//! The decoder recovers the maximum-likelihood input *sequence* by searching
//! all $2^{K-1}$ states with an ACS forward pass followed by a traceback.
//! "Maximum likelihood" is a claim with limits — it is sequence-optimal
//! rather than bit-optimal, holds only under the channel model each branch
//! metric assumes, and does not extend to the tail-biting decoder; see
//! "What 'maximum likelihood' means here" below before relying on it.
//!
//! # Trellis intuition: Add-Compare-Select (ACS)
//!
//! A convolutional trellis is a graph with one node per encoder state at
//! each time step and one edge per possible input bit leaving each node.
//! Exactly two edges *converge* on every state (one for input 0, one for
//! input 1, from two different predecessor states): the decoder's entire
//! job, at every state and every step, is to keep only the better of the
//! two incoming paths and remember which one won.
//!
//! Below is a simplified $K=3$ (4-state) slice of the real trellis, showing
//! the two edges that converge on destination state $0$ (the actual $K=7$
//! trellis has 64 states and up to 128 edges per step, built the same way
//! by `TrellisTable::build`, but the ACS step performed at every single
//! state is exactly this):
//!
//! ```text
//!   step t (states, path metric so far)          step t+1
//!
//!   state 0 (metric M0) ──input 0──┐
//!                                   ├──▶ state 0:  candidates =
//!   state 1 (metric M1) ──input 0──┘        M0 + bm(0→0),  M1 + bm(1→0)
//!                                            new metric = best(candidates)
//!                                            traceback[0] = winning predecessor
//! ```
//!
//! * **Add**: extend each candidate path by its branch metric (`M_i + bm`) —
//!   Hamming distance for hard decisions, max-log-MAP correlation for soft.
//! * **Compare**: rank the two (in general, $2^{K-1}$-many across all
//!   destination states) candidates that land on this state.
//! * **Select**: keep only the winner's metric and record its predecessor in
//!   the traceback table; the loser is discarded entirely. Discarding
//!   losers at every step is exactly what keeps Viterbi decoding linear in
//!   trellis size rather than exponential in sequence length.
//!
//! Repeating ACS at all $2^{K-1}$ states for every received symbol, then
//! walking the traceback table backward from the known terminal state
//! (state 0, since frames are zero-terminated — see below), recovers the
//! maximum-likelihood input sequence.
//!
//! # Zero termination
//!
//! [`ViterbiDecoder::encode`]/[`decode_hard`](ViterbiDecoder::decode_hard)/
//! [`decode_soft`](ViterbiDecoder::decode_soft) assume the encoder starts
//! *and* ends in state 0 (zero-terminated frame): $(K-1)$ tail zeros are
//! appended to the information bits before encoding, and the decoder
//! exploits this by always starting its traceback from state 0 at the end
//! of the trellis.
//!
//! # Tail-biting (WAVA)
//!
//! [`ViterbiDecoder::encode_tail_biting`]/
//! [`decode_hard_tail_biting`](ViterbiDecoder::decode_hard_tail_biting)/
//! [`decode_soft_tail_biting`](ViterbiDecoder::decode_soft_tail_biting)
//! implement the other framing convention this module's header names as a
//! target use case: LTE PDCCH/PBCH-style tail-biting, where the encoder's
//! register is *pre-loaded* with the last $K-1$ message bits (instead of
//! being reset to 0) so that the trellis's start and end state coincide —
//! but that shared state is data-dependent and unknown to the receiver, so
//! the zero-terminated decoder's "always trace back from state 0" shortcut
//! does not apply.
//!
//! The decoder instead runs the **Wrap-Around Viterbi Algorithm (WAVA)**
//! (Cox & Sundberg, *"An efficient adaptive circular Viterbi algorithm for
//! decoding generalized tailbiting convolutional codes"*, IEEE Trans.
//! Vehicular Technology, 1994): initialize every state's path metric
//! equally (the true start state is unknown), run the ordinary ACS
//! recursion once across the full block, and check whether the state with
//! the best final metric is *self-consistent* — whether tracing back from
//! it through that pass reproduces that same state as the implied starting
//! state. A self-consistent path is, by construction, a closed loop around
//! the circular trellis and therefore a valid tail-biting codeword. If the
//! check fails, the previous pass's ending metrics are carried forward
//! (never reset) as the next pass's starting metrics — equivalent to
//! continuing around the same circular trellis for another lap — and the
//! consistency check is retried, up to a small capped number of laps before
//! settling for the best candidate found. This wrapper reuses the exact
//! same per-step ACS kernels (scalar and AVX2/NEON) as the zero-terminated
//! path; only the initial metric vector and the number of passes differ.
//!
//! # What "maximum likelihood" means here, and where it stops applying
//!
//! "Maximum likelihood" above is a precise claim with precise limits, and
//! the differences matter when choosing between this decoder and the
//! [`crate::turbo`] BCJR:
//!
//! * **Sequence, not bit.** Viterbi is maximum-likelihood *sequence*
//!   detection (MLSD): it returns the single most likely transmitted
//!   sequence, minimizing the probability that the whole sequence is wrong.
//!   It does **not** minimize the per-bit error probability, and it produces
//!   no per-bit reliability. The decoder that minimizes bit error
//!   probability is the bitwise-MAP (BCJR) decoder in [`crate::turbo`],
//!   which computes a posterior for each bit separately. The two disagree:
//!   the bit-by-bit most likely values need not form the most likely
//!   sequence, nor vice versa. Use Viterbi when the whole frame is accepted
//!   or rejected together; use BCJR when soft output feeds a further
//!   decoding stage.
//!
//! * **Only under the metric's own channel model.** ML is a statement
//!   relative to a channel. The hard-decision path's Hamming-distance
//!   metric is the ML metric for a binary symmetric channel with crossover
//!   probability $p < 1/2$, and for nothing else — feed it the output of a
//!   channel it does not describe and "minimum Hamming distance" stops
//!   coinciding with "most likely". The soft path's correlation metric is
//!   the ML metric for BPSK over AWGN, which is where the LLRs from
//!   `crate::channel_sim::AwgnChannel` (not linked: absent under the `no_std` feature) come from. Hard decisions on a
//!   soft channel discard information and cost roughly 2 dB; that is a
//!   property of quantizing the input, not a defect in the search.
//!
//! * **Not for tail-biting.** The WAVA decoder above is explicitly **not**
//!   guaranteed maximum-likelihood. Exact ML decoding of a tail-biting code
//!   means finding the best circular path over all $2^{K-1}$ possible start
//!   states, which costs a full Viterbi pass per start state. WAVA is a
//!   well-founded approximation to that: when its self-consistency check
//!   succeeds the path it returns is a valid tail-biting codeword and is
//!   usually the ML one, but when the lap cap is reached it returns the best
//!   candidate found rather than a certified optimum, and the returned bits
//!   carry no flag distinguishing the two cases. The gap is small in
//!   practice and is why WAVA is used in preference to the exhaustive
//!   search, but it is a gap.
//!
//! # CCSDS conformance
//!
//! `ViterbiDecoder::new(k)` for `k` in `{3, 5, 7, 9}` (see the
//! `default_generators` polynomial table further down this file) selects
//! exactly the connection
//! polynomials CCSDS 131.0-B-3 §3 ("Convolutional Coding") specifies for
//! its rate-1/2 convolutional code family — most notably `k = 7`
//! (`G1 = 0o171`, `G2 = 0o133`), the historical "Voyager code" and the
//! baseline every CCSDS mission profile built on this family starts from.
//! That is a citable fact about the generator polynomials matching the
//! published standard, not a claim this has been checked bit-for-bit
//! against real CCSDS reference vectors or flight hardware — no such
//! vectors were available to test against here.
//!
//! CCSDS 131.0-B-3 concatenates this convolutional code with an *outer*
//! Reed-Solomon (255,223) code at a specific interleaving depth. That outer
//! code is a real, evaluation-based RS construction — a different
//! mathematical object from [`crate::reed_solomon`]'s Cauchy-matrix erasure
//! code (see that module's docs), so it needed its own implementation:
//! [`crate::ccsds_rs::CcsdsReedSolomon`], verified against an independent
//! third-party known-answer test vector. What this crate does **not**
//! cover: CCSDS 131.0-B-3 additionally specifies frame synchronization
//! markers and a pseudo-randomization (scrambling) sequence applied to the
//! channel symbols — neither is implemented here or anywhere else in this
//! crate. A caller wanting full CCSDS 131.0-B-3 interoperability needs that
//! framing and derandomization from elsewhere; this crate provides
//! conformant inner (convolutional) and outer (Reed-Solomon) codes.
//!
//! # Examples
//!
//! ```
//! use syndrome::viterbi::ViterbiDecoder;
//!
//! let dec = ViterbiDecoder::new(7).unwrap();
//! let info: Vec<u8> = vec![1, 0, 1, 1, 0, 0, 1];
//! let coded = dec.encode(&info);
//! let decoded = dec.decode_hard(&coded);
//! assert_eq!(decoded, info);
//! ```

use crate::alloc_prelude::*;
use crate::error::FecError;

/// Largest constraint length accepted by [`ViterbiDecoder::new`]/
/// [`ViterbiDecoder::with_generators`].
///
/// The trellis has $2^{K-1}$ states, so construction cost and per-step ACS
/// work both grow exponentially in $K$. `K = 16` already means $2^{15} =
/// 32768$ states — far beyond any practical Viterbi decoder (real-world
/// codes stop at $K=9$; $K=7$ is the CCSDS/NASA/3GPP standard) — so it is used
/// as a hard ceiling: values above it are almost certainly a corrupted
/// parameter, not a legitimate request, and left unchecked they are either
/// an outright panic (`k >= 64`, left-shift-by->=bit-width in
/// `default_generators`'s fallback arm) or an uncontrolled
/// resource-exhaustion vector (`10 <= k < 64`, exponential trellis
/// allocation).
pub const MAX_CONSTRAINT_LENGTH: usize = 16;

// ---------------------------------------------------------------------------
// Trellis transition table (built once at construction)
// ---------------------------------------------------------------------------

/// Precomputed trellis: for each (state, input_bit) pair stores the next
/// state and both output bits.  Indexed as `table[state * 2 + input_bit]`.
struct TrellisTable {
    n_states: usize,
    next_state: Vec<u16>,
    out0: Vec<u8>,
    out1: Vec<u8>,
    /// Butterfly-reorganised branch tables used by the AVX2 ACS kernel.
    /// Built on every target (cheap, construction-time only) but only read
    /// by the x86_64 kernels.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    bfly: ButterflyTables,
}

/// Branch-output tables reorganised into the "butterfly" layout consumed by
/// the vectorised ACS kernel.
///
/// # Butterfly structure
///
/// For a rate-1/2 code the next-state function is
/// $$
///   \mathrm{ns}(s, b) = (b \ll (K-2)) \mathrel{|} (s \gg 1),
/// $$
/// i.e. the two states $2j$ and $2j+1$ (same $j = s \gg 1$) are the *only*
/// predecessors of next-states $j$ (via input $b=0$) and $\mathrm{half}+j$
/// (via input $b=1$).  Grouping the trellis by $j = 0 \dots \mathrm{half}-1$
/// turns the per-bit ACS update into `half` independent 2-way compare-selects,
/// which vectorise cleanly across 8-wide SIMD lanes when `half` is a multiple
/// of 8 (true for K=7, where `half = 32`).
///
/// Layout: `out0_even[b * half + j]` is the `out0` value for source state
/// $2j$ with input `b`; `out0_odd`/`out1_odd` are the same for source state
/// $2j+1$.  Built for any even `n_states`, but only consumed by the AVX2
/// kernel when `n_states == 64` (K=7); other constraint lengths use the
/// scalar fallback and never read these tables.
// Only the x86_64 ACS kernels read these tables; other targets build them at
// construction time but decode via the scalar path.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
struct ButterflyTables {
    /// `n_states / 2` (0 when `n_states == 1`, i.e. K=1).
    half: usize,
    out0_even: Vec<i32>,
    out1_even: Vec<i32>,
    out0_odd: Vec<i32>,
    out1_odd: Vec<i32>,
    /// $\pm 1$ branch-sign tables ($1 - 2 \cdot \mathrm{out}$) for the
    /// soft-decision (max-log-MAP) AVX2 kernel, precomputed once here
    /// (construction time) rather than once per [`ViterbiDecoder::decode_soft_avx2`]
    /// call: they are a pure function of `out0_even`/`out1_even`/`out0_odd`/
    /// `out1_odd`, which never change after construction, so recomputing
    /// them on every decode call was pure waste.
    sign0_even: Vec<f32>,
    sign1_even: Vec<f32>,
    sign0_odd: Vec<f32>,
    sign1_odd: Vec<f32>,
}

impl ButterflyTables {
    /// Reorganise the state-major `out0`/`out1` tables into the butterfly
    /// (predecessor-pair-major) layout described on [`ButterflyTables`].
    fn build(n_states: usize, out0: &[u8], out1: &[u8]) -> Self {
        let half = n_states / 2;
        let mut out0_even = vec![0i32; 2 * half];
        let mut out1_even = vec![0i32; 2 * half];
        let mut out0_odd = vec![0i32; 2 * half];
        let mut out1_odd = vec![0i32; 2 * half];
        for j in 0..half {
            let s_even = 2 * j;
            let s_odd = 2 * j + 1;
            for b in 0..2usize {
                out0_even[b * half + j] = out0[s_even * 2 + b] as i32;
                out1_even[b * half + j] = out1[s_even * 2 + b] as i32;
                out0_odd[b * half + j] = out0[s_odd * 2 + b] as i32;
                out1_odd[b * half + j] = out1[s_odd * 2 + b] as i32;
            }
        }
        let to_sign =
            |out: &[i32]| -> Vec<f32> { out.iter().map(|&o| 1.0 - 2.0 * o as f32).collect() };
        let sign0_even = to_sign(&out0_even);
        let sign1_even = to_sign(&out1_even);
        let sign0_odd = to_sign(&out0_odd);
        let sign1_odd = to_sign(&out1_odd);
        ButterflyTables {
            half,
            out0_even,
            out1_even,
            out0_odd,
            out1_odd,
            sign0_even,
            sign1_even,
            sign0_odd,
            sign1_odd,
        }
    }
}

impl TrellisTable {
    /// Build for constraint length `k` and 32-bit generator polynomials `g0`/`g1`.
    ///
    /// For K=7 (standard): `g0=0o133`, `g1=0o171`.
    fn build(k: usize, g0: u32, g1: u32) -> Self {
        // n_states = 2^(K-1); state stores the last K-1 input bits.
        let n_states = if k >= 1 { 1usize << (k - 1) } else { 1 };
        let mask = if k < 32 { (1u32 << k) - 1 } else { u32::MAX };
        let mut next_state = vec![0u16; n_states * 2];
        let mut out0 = vec![0u8; n_states * 2];
        let mut out1 = vec![0u8; n_states * 2];

        for s in 0..n_states {
            for b in 0..2usize {
                // full shift register: new bit `b` enters the MSB.
                let full = (((b << (k - 1)) | s) as u32) & mask;
                // Next state drops the oldest bit (LSB of full after shift).
                let ns = (full >> 1) as u16;
                let o0 = ((full & g0).count_ones() & 1) as u8;
                let o1 = ((full & g1).count_ones() & 1) as u8;
                next_state[s * 2 + b] = ns;
                out0[s * 2 + b] = o0;
                out1[s * 2 + b] = o1;
            }
        }
        let bfly = ButterflyTables::build(n_states, &out0, &out1);
        TrellisTable {
            n_states,
            next_state,
            out0,
            out1,
            bfly,
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 add-compare-select kernel (x86_64, K=7 / 64-state specific)
// ---------------------------------------------------------------------------
//
// This module vectorises the butterfly ACS recursion described on
// [`ButterflyTables`]. Each call processes one trellis step (one received
// bit pair) for all 64 states, expressed as 4 groups of 8 lanes over the
// `half = 32` predecessor pairs.
//
// # Deinterleave trick
//
// The predecessor metrics `cur_met[2j]` / `cur_met[2j+1]` are adjacent pairs
// in the natural (state-indexed) metric array, so reading 8 lanes worth of
// `j` requires deinterleaving 16 consecutive `cur_met` entries into their
// even- and odd-indexed halves. `_mm256_permutevar8x32_{ps,epi32}` extracts
// the even (or odd) elements from each 8-wide half independently (fast,
// single-cycle-throughput shuffle — no AVX2 gather instruction needed), and
// `_mm256_insertf128_{ps,si256}` stitches the two 4-lane results back into
// one 8-lane vector. Destination writes need no such trick: the two
// butterfly outputs (`b=0` group and `b=1` group) land on the *contiguous*
// natural state ranges `0..32` and `32..64` respectively.
#[cfg(target_arch = "x86_64")]
mod avx2_acs {
    use super::ButterflyTables;
    use core::arch::x86_64::*;

    /// Number of butterfly pairs processed for K=7 (`half = 32`, 4 lanes of 8).
    const N_CHUNKS: usize = 4;

    /// Deinterleave 16 consecutive `f32`s starting at `src[base..base+16]`
    /// into their even-indexed and odd-indexed 8-wide halves.
    ///
    /// Returns `(even, odd)` where `even` lane `i` = `src[base + 2*i]` and
    /// `odd` lane `i` = `src[base + 2*i + 1]`, for `i` in `0..8`.
    ///
    /// # Safety
    ///
    /// Caller must guarantee AVX2 support and `src.len() >= base + 16`.
    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave16_ps(src: &[f32], base: usize) -> (__m256, __m256) {
        unsafe {
            let idx_even = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
            let idx_odd = _mm256_set_epi32(7, 5, 3, 1, 7, 5, 3, 1);
            let r0 = _mm256_loadu_ps(src.as_ptr().add(base));
            let r1 = _mm256_loadu_ps(src.as_ptr().add(base + 8));
            let e0 = _mm256_permutevar8x32_ps(r0, idx_even);
            let e1 = _mm256_permutevar8x32_ps(r1, idx_even);
            let o0 = _mm256_permutevar8x32_ps(r0, idx_odd);
            let o1 = _mm256_permutevar8x32_ps(r1, idx_odd);
            let even = _mm256_insertf128_ps(e0, _mm256_castps256_ps128(e1), 1);
            let odd = _mm256_insertf128_ps(o0, _mm256_castps256_ps128(o1), 1);
            (even, odd)
        }
    }

    /// Integer counterpart of [`deinterleave16_ps`] for the hard-decision path.
    ///
    /// # Safety
    ///
    /// Caller must guarantee AVX2 support and `src.len() >= base + 16`.
    #[target_feature(enable = "avx2")]
    unsafe fn deinterleave16_epi32(src: &[i32], base: usize) -> (__m256i, __m256i) {
        unsafe {
            let idx_even = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
            let idx_odd = _mm256_set_epi32(7, 5, 3, 1, 7, 5, 3, 1);
            let r0 = _mm256_loadu_si256(src.as_ptr().add(base) as *const __m256i);
            let r1 = _mm256_loadu_si256(src.as_ptr().add(base + 8) as *const __m256i);
            let e0 = _mm256_permutevar8x32_epi32(r0, idx_even);
            let e1 = _mm256_permutevar8x32_epi32(r1, idx_even);
            let o0 = _mm256_permutevar8x32_epi32(r0, idx_odd);
            let o1 = _mm256_permutevar8x32_epi32(r1, idx_odd);
            let even = _mm256_insertf128_si256(e0, _mm256_castsi256_si128(e1), 1);
            let odd = _mm256_insertf128_si256(o0, _mm256_castsi256_si128(o1), 1);
            (even, odd)
        }
    }

    /// One AVX2 trellis step of the soft-decision (max-log-MAP) ACS recursion.
    ///
    /// `cur_met`/`nxt_met` are length-64 metric arrays (natural state order).
    /// `traceback_row` is the length-64 traceback row for this step (previous
    /// state that won each next-state). `sign*_{even,odd}` are the
    /// precomputed $\pm 1$ branch-sign tables (length `2*half`, see
    /// [`ButterflyTables`] layout) built once per `decode_soft` call from the
    /// integer `out0`/`out1` tables. `l0`/`l1` are this step's received LLRs.
    ///
    /// # Safety
    ///
    /// Caller must guarantee AVX2 support at runtime and `bfly.half == 32`
    /// (K=7 / 64 states); all slice arguments must have the lengths
    /// documented above.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn acs_step_soft(
        cur_met: &[f32],
        nxt_met: &mut [f32],
        traceback_row: &mut [u16],
        bfly: &ButterflyTables,
        sign0_even: &[f32],
        sign1_even: &[f32],
        sign0_odd: &[f32],
        sign1_odd: &[f32],
        l0: f32,
        l1: f32,
    ) {
        unsafe {
            debug_assert_eq!(bfly.half, N_CHUNKS * 8);
            let half = bfly.half;
            let l0v = _mm256_set1_ps(l0);
            let l1v = _mm256_set1_ps(l1);
            let one = _mm256_set1_epi32(1);
            let iota = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

            for c in 0..N_CHUNKS {
                let base16 = c * 16;
                let (even_v, odd_v) = deinterleave16_ps(cur_met, base16);
                let j_base = _mm256_add_epi32(iota, _mm256_set1_epi32((c * 8) as i32));
                let state_base = _mm256_slli_epi32(j_base, 1); // 2*j

                for b in 0..2usize {
                    let off = b * half + c * 8;
                    let s0e = _mm256_loadu_ps(sign0_even[off..].as_ptr());
                    let s1e = _mm256_loadu_ps(sign1_even[off..].as_ptr());
                    let s0o = _mm256_loadu_ps(sign0_odd[off..].as_ptr());
                    let s1o = _mm256_loadu_ps(sign1_odd[off..].as_ptr());

                    let bm_even = _mm256_add_ps(_mm256_mul_ps(s0e, l0v), _mm256_mul_ps(s1e, l1v));
                    let bm_odd = _mm256_add_ps(_mm256_mul_ps(s0o, l0v), _mm256_mul_ps(s1o, l1v));

                    let cand_even = _mm256_add_ps(even_v, bm_even);
                    let cand_odd = _mm256_add_ps(odd_v, bm_odd);

                    // Strict '>' matches the scalar tie-break: the even (2j)
                    // predecessor always arrives first, so ties keep it.
                    let mask = _mm256_cmp_ps(cand_odd, cand_even, _CMP_GT_OQ);
                    let winner = _mm256_blendv_ps(cand_even, cand_odd, mask);

                    let dest = b * half + c * 8;
                    _mm256_storeu_ps(nxt_met[dest..].as_mut_ptr(), winner);

                    let mask_i = _mm256_castps_si256(mask);
                    let winner_bit = _mm256_and_si256(mask_i, one);
                    let pred_state = _mm256_add_epi32(state_base, winner_bit);

                    let mut tmp = [0i32; 8];
                    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, pred_state);
                    for i in 0..8 {
                        traceback_row[dest + i] = tmp[i] as u16;
                    }
                }
            }
        }
    }

    /// One AVX2 trellis step of the hard-decision (Hamming-metric) ACS
    /// recursion. Mirrors [`acs_step_soft`] with `i32` metrics: branch
    /// metrics are `(r ^ out)` summed (values in `{0, 1, 2}`), and the
    /// merge picks the *smaller* candidate (min, not max), again breaking
    /// ties toward the even predecessor to match the scalar reference.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`acs_step_soft`].
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn acs_step_hard(
        cur_met: &[i32],
        nxt_met: &mut [i32],
        traceback_row: &mut [u16],
        bfly: &ButterflyTables,
        r0: i32,
        r1: i32,
    ) {
        unsafe {
            debug_assert_eq!(bfly.half, N_CHUNKS * 8);
            let half = bfly.half;
            let r0v = _mm256_set1_epi32(r0);
            let r1v = _mm256_set1_epi32(r1);
            let one = _mm256_set1_epi32(1);
            let iota = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

            for c in 0..N_CHUNKS {
                let base16 = c * 16;
                let (even_v, odd_v) = deinterleave16_epi32(cur_met, base16);
                let j_base = _mm256_add_epi32(iota, _mm256_set1_epi32((c * 8) as i32));
                let state_base = _mm256_slli_epi32(j_base, 1); // 2*j

                for b in 0..2usize {
                    let off = b * half + c * 8;
                    let o0e = _mm256_loadu_si256(bfly.out0_even[off..].as_ptr() as *const __m256i);
                    let o1e = _mm256_loadu_si256(bfly.out1_even[off..].as_ptr() as *const __m256i);
                    let o0o = _mm256_loadu_si256(bfly.out0_odd[off..].as_ptr() as *const __m256i);
                    let o1o = _mm256_loadu_si256(bfly.out1_odd[off..].as_ptr() as *const __m256i);

                    let bm_even =
                        _mm256_add_epi32(_mm256_xor_si256(r0v, o0e), _mm256_xor_si256(r1v, o1e));
                    let bm_odd =
                        _mm256_add_epi32(_mm256_xor_si256(r0v, o0o), _mm256_xor_si256(r1v, o1o));

                    let cand_even = _mm256_add_epi32(even_v, bm_even);
                    let cand_odd = _mm256_add_epi32(odd_v, bm_odd);

                    // odd wins only if strictly smaller (min-metric, tie -> even).
                    let mask = _mm256_cmpgt_epi32(cand_even, cand_odd);
                    let winner = _mm256_blendv_epi8(cand_even, cand_odd, mask);

                    let dest = b * half + c * 8;
                    _mm256_storeu_si256(nxt_met[dest..].as_mut_ptr() as *mut __m256i, winner);

                    let winner_bit = _mm256_and_si256(mask, one);
                    let pred_state = _mm256_add_epi32(state_base, winner_bit);

                    let mut tmp = [0i32; 8];
                    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, pred_state);
                    for i in 0..8 {
                        traceback_row[dest + i] = tmp[i] as u16;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEON add-compare-select kernel (AArch64, K=7 / 64-state specific)
// ---------------------------------------------------------------------------
//
// NEON counterpart of `avx2_acs`, vectorising the same butterfly recursion
// (see [`ButterflyTables`]) at 4-wide (`float32x4_t`/`int32x4_t`) instead of
// AVX2's 8-wide, so `half = 32` splits into 8 groups of 4 instead of 4
// groups of 8. NEON is mandatory on AArch64, so no runtime detection is
// required (unlike the AVX2 kernel, which is gated behind
// `is_x86_feature_detected!`).
//
// # Deinterleave
//
// AVX2 deinterleaves the even/odd predecessor-metric pairs with
// `_mm256_permutevar8x32_*` + `_mm256_insertf128_*` (no native gather).
// NEON's structured load `vld2q_{f32,s32}` performs the same even/odd
// deinterleave directly in one instruction: loading 8 consecutive elements
// as `vld2q_f32` yields `(even, odd)` where `even[i] = src[2*i]` and
// `odd[i] = src[2*i + 1]`, exactly the layout this recursion needs.
#[cfg(target_arch = "aarch64")]
mod neon_acs {
    use super::ButterflyTables;
    use core::arch::aarch64::*;

    /// Number of butterfly groups processed for K=7 (`half = 32`, 8 lanes of 4).
    const N_CHUNKS: usize = 8;

    /// One NEON trellis step of the soft-decision (max-log-MAP) ACS
    /// recursion. Mirrors [`super::avx2_acs::acs_step_soft`] at 4-wide.
    ///
    /// # Safety
    ///
    /// NEON is guaranteed on AArch64; no runtime detection is required.
    /// `bfly.half` must equal `N_CHUNKS * 4` (K=7 / 64 states); all slice
    /// arguments must have the lengths documented on
    /// [`super::avx2_acs::acs_step_soft`].
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn acs_step_soft(
        cur_met: &[f32],
        nxt_met: &mut [f32],
        traceback_row: &mut [u16],
        bfly: &ButterflyTables,
        sign0_even: &[f32],
        sign1_even: &[f32],
        sign0_odd: &[f32],
        sign1_odd: &[f32],
        l0: f32,
        l1: f32,
    ) {
        // Rust 2024: explicit unsafe block required even inside `unsafe fn`.
        unsafe {
            debug_assert_eq!(bfly.half, N_CHUNKS * 4);
            let half = bfly.half;
            let l0v = vdupq_n_f32(l0);
            let l1v = vdupq_n_f32(l1);
            let one = vdupq_n_s32(1);
            let iota4 = [0i32, 1, 2, 3];
            let iota = vld1q_s32(iota4.as_ptr());

            for c in 0..N_CHUNKS {
                let base8 = c * 8;
                let deint = vld2q_f32(cur_met.as_ptr().add(base8));
                let even_v = deint.0;
                let odd_v = deint.1;
                let j_base = vaddq_s32(iota, vdupq_n_s32((c * 4) as i32));
                let state_base = vshlq_n_s32::<1>(j_base); // 2*j

                for b in 0..2usize {
                    let off = b * half + c * 4;
                    let s0e = vld1q_f32(sign0_even[off..].as_ptr());
                    let s1e = vld1q_f32(sign1_even[off..].as_ptr());
                    let s0o = vld1q_f32(sign0_odd[off..].as_ptr());
                    let s1o = vld1q_f32(sign1_odd[off..].as_ptr());

                    let bm_even = vaddq_f32(vmulq_f32(s0e, l0v), vmulq_f32(s1e, l1v));
                    let bm_odd = vaddq_f32(vmulq_f32(s0o, l0v), vmulq_f32(s1o, l1v));

                    let cand_even = vaddq_f32(even_v, bm_even);
                    let cand_odd = vaddq_f32(odd_v, bm_odd);

                    // Strict '>' matches the scalar tie-break: the even (2j)
                    // predecessor always arrives first, so ties keep it.
                    let mask = vcgtq_f32(cand_odd, cand_even);
                    let winner = vbslq_f32(mask, cand_odd, cand_even);

                    let dest = b * half + c * 4;
                    vst1q_f32(nxt_met[dest..].as_mut_ptr(), winner);

                    let mask_i = vreinterpretq_s32_u32(mask);
                    let winner_bit = vandq_s32(mask_i, one);
                    let pred_state = vaddq_s32(state_base, winner_bit);

                    let mut tmp = [0i32; 4];
                    vst1q_s32(tmp.as_mut_ptr(), pred_state);
                    for i in 0..4 {
                        traceback_row[dest + i] = tmp[i] as u16;
                    }
                }
            }
        }
    }

    /// One NEON trellis step of the hard-decision (Hamming-metric) ACS
    /// recursion. Mirrors [`super::avx2_acs::acs_step_hard`] at 4-wide:
    /// branch metrics are `(r ^ out)` summed (values in `{0, 1, 2}`), and the
    /// merge picks the *smaller* candidate (min, not max), again breaking
    /// ties toward the even predecessor to match the scalar reference.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`acs_step_soft`].
    pub(super) unsafe fn acs_step_hard(
        cur_met: &[i32],
        nxt_met: &mut [i32],
        traceback_row: &mut [u16],
        bfly: &ButterflyTables,
        r0: i32,
        r1: i32,
    ) {
        // Rust 2024: explicit unsafe block required even inside `unsafe fn`.
        unsafe {
            debug_assert_eq!(bfly.half, N_CHUNKS * 4);
            let half = bfly.half;
            let r0v = vdupq_n_s32(r0);
            let r1v = vdupq_n_s32(r1);
            let one = vdupq_n_s32(1);
            let iota4 = [0i32, 1, 2, 3];
            let iota = vld1q_s32(iota4.as_ptr());

            for c in 0..N_CHUNKS {
                let base8 = c * 8;
                let deint = vld2q_s32(cur_met.as_ptr().add(base8));
                let even_v = deint.0;
                let odd_v = deint.1;
                let j_base = vaddq_s32(iota, vdupq_n_s32((c * 4) as i32));
                let state_base = vshlq_n_s32::<1>(j_base);

                for b in 0..2usize {
                    let off = b * half + c * 4;
                    let o0e = vld1q_s32(bfly.out0_even[off..].as_ptr());
                    let o1e = vld1q_s32(bfly.out1_even[off..].as_ptr());
                    let o0o = vld1q_s32(bfly.out0_odd[off..].as_ptr());
                    let o1o = vld1q_s32(bfly.out1_odd[off..].as_ptr());

                    let bm_even = vaddq_s32(veorq_s32(r0v, o0e), veorq_s32(r1v, o1e));
                    let bm_odd = vaddq_s32(veorq_s32(r0v, o0o), veorq_s32(r1v, o1o));

                    let cand_even = vaddq_s32(even_v, bm_even);
                    let cand_odd = vaddq_s32(odd_v, bm_odd);

                    // odd wins only if strictly smaller (min-metric, tie -> even).
                    let mask = vcgtq_s32(cand_even, cand_odd);
                    let winner = vbslq_s32(mask, cand_odd, cand_even);

                    let dest = b * half + c * 4;
                    vst1q_s32(nxt_met[dest..].as_mut_ptr(), winner);

                    let mask_i = vreinterpretq_s32_u32(mask);
                    let winner_bit = vandq_s32(mask_i, one);
                    let pred_state = vaddq_s32(state_base, winner_bit);

                    let mut tmp = [0i32; 4];
                    vst1q_s32(tmp.as_mut_ptr(), pred_state);
                    for i in 0..4 {
                        traceback_row[dest + i] = tmp[i] as u16;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Generator polynomial defaults
// ---------------------------------------------------------------------------

/// Select standard generator polynomials for a given constraint length.
///
/// | K | G0 (octal) | G1 (octal) | Standard |
/// |---|-----------|-----------|----------|
/// | 3 | 7 | 5 | CCSDS R=1/2 K=3 |
/// | 5 | 23 | 35 | CCSDS R=1/2 K=5 |
/// | 7 | 133 | 171 | CCSDS/NASA/3GPP R=1/2 K=7 (the CCSDS 131.0-B-3 baseline) |
/// | 9 | 561 | 753 | CCSDS R=1/2 K=9 |
fn default_generators(k: usize) -> (u32, u32) {
    match k {
        1 => (0b1, 0b1),
        2 => (0b11, 0b10),
        3 => (0o7, 0o5),
        4 => (0o17, 0o13),
        5 => (0o23, 0o35),
        6 => (0o53, 0o75),
        7 => (0o133, 0o171),
        8 => (0o247, 0o371),
        9 => (0o561, 0o753),
        _ => {
            let g0 = ((1u64 << k) - 1) as u32;
            let g1 = ((1u64 << k) - 1) as u32 >> 1 | 1;
            (g0, g1)
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar ACS step (shared reference kernel)
// ---------------------------------------------------------------------------
//
// These two functions are the state-by-state (non-butterfly-grouped) ACS
// recursion for one trellis step, extracted so both the zero-terminated
// scalar decoders (`decode_hard_scalar`/`decode_soft_scalar`) and the
// tail-biting WAVA scalar decoders below call the exact same reference
// logic rather than duplicating it. The two call sites differ only in how
// `cur_met` is initialised before the recursion runs (state 0 known vs. all
// states equally likely) and in how many times the recursion is repeated
// over the same input, never in the per-step math itself.

/// One scalar trellis step of the hard-decision (Hamming-metric) ACS
/// recursion. `cur_met`/`nxt_met` are length-`n_states` metric arrays;
/// `traceback_row` is the length-`n_states` traceback row for this step
/// (previous state that won each next-state). `r0`/`r1` are this step's
/// received hard bits. Mirrors [`avx2_acs::acs_step_hard`] /
/// [`neon_acs::acs_step_hard`] one state at a time instead of in
/// butterfly-grouped SIMD lanes.
fn acs_step_hard_scalar(
    trellis: &TrellisTable,
    cur_met: &[u32],
    nxt_met: &mut [u32],
    traceback_row: &mut [u16],
    r0: u8,
    r1: u8,
) {
    const INF: u32 = u32::MAX / 2;
    nxt_met.iter_mut().for_each(|m| *m = INF);
    for s in 0..trellis.n_states {
        if cur_met[s] == INF {
            continue;
        }
        for b in 0..2usize {
            let ns = trellis.next_state[s * 2 + b] as usize;
            let o0 = trellis.out0[s * 2 + b];
            let o1 = trellis.out1[s * 2 + b];
            let bm = ((r0 ^ o0) + (r1 ^ o1)) as u32;
            let new = cur_met[s].saturating_add(bm);
            if new < nxt_met[ns] {
                nxt_met[ns] = new;
                traceback_row[ns] = s as u16;
            }
        }
    }
}

/// One scalar trellis step of the soft-decision (max-log-MAP) ACS
/// recursion. Mirrors [`acs_step_hard_scalar`] with $\pm 1$-weighted LLR
/// branch metrics $\mathrm{bm} = (1-2c_0)L_0 + (1-2c_1)L_1$ in place of
/// Hamming distance, and a max- rather than min-merge. Mirrors
/// [`avx2_acs::acs_step_soft`] / [`neon_acs::acs_step_soft`] one state at a
/// time instead of in butterfly-grouped SIMD lanes.
fn acs_step_soft_scalar(
    trellis: &TrellisTable,
    cur_met: &[f32],
    nxt_met: &mut [f32],
    traceback_row: &mut [u16],
    l0: f32,
    l1: f32,
) {
    nxt_met.iter_mut().for_each(|m| *m = f32::NEG_INFINITY);
    for s in 0..trellis.n_states {
        if cur_met[s] == f32::NEG_INFINITY {
            continue;
        }
        for b in 0..2usize {
            let ns = trellis.next_state[s * 2 + b] as usize;
            let o0 = trellis.out0[s * 2 + b] as f32;
            let o1 = trellis.out1[s * 2 + b] as f32;
            let bm = (1.0 - 2.0 * o0) * l0 + (1.0 - 2.0 * o1) * l1;
            let new = cur_met[s] + bm;
            if new > nxt_met[ns] {
                nxt_met[ns] = new;
                traceback_row[ns] = s as u16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decode scratch (preallocated, shared by every decode path)
// ---------------------------------------------------------------------------

/// Preallocated scratch shared by `decode_hard`/`decode_soft` (scalar,
/// AVX2, and NEON variants) and their tail-biting/WAVA counterparts
/// (`decode_{hard,soft}_tail_biting_{scalar,avx2,neon}`, which run the same
/// per-step recursion for possibly several laps over this same scratch
/// rather than needing scratch of their own), replacing the original
/// per-call `vec![...; n_states]` / `vec![0u8; n_states * t_max]`
/// allocations (mirrors the pattern already used by
/// [`crate::turbo::TurboDecoder`]'s constructor-time scratch).
///
/// `cur_met_*`/`nxt_met_*` are exactly `n_states` long, fixed for the
/// lifetime of a [`ViterbiDecoder`] (constraint length never changes after
/// construction), so they are allocated once, here, and never resized.
/// `traceback` is `n_states * t_max` long, and `t_max` (the frame's trellis
/// length) varies call to call, so it instead **grows on demand**
/// ([`ViterbiScratch::ensure_traceback`]): repeated calls at a steady frame
/// length -- the common case for a streaming decoder processing same-size
/// blocks -- allocate nothing after the first call; only a call needing a
/// *longer* frame than any seen so far triggers a (one-time, amortized)
/// growth.
///
/// Separate `u32`/`i32`/`f32` metric arrays are kept because the four
/// decode paths use different metric domains (hard-decision Hamming
/// distance is unsigned/`u32` in the scalar kernel and `i32` in the AVX2
/// kernel -- see [`ViterbiDecoder::decode_hard_avx2`]'s doc comment for why
/// they differ; soft-decision max-log-MAP is `f32` in both). `traceback` is
/// `u16` in all four paths (state indices need up to 15 bits at
/// `MAX_CONSTRAINT_LENGTH`, so `u8` is not wide enough) and is safe to
/// share: only one decode call runs at a time (no concurrent aliasing) and
/// each call fully overwrites every position it later reads before reading
/// it.
struct ViterbiScratch {
    cur_met_u32: Vec<u32>,
    nxt_met_u32: Vec<u32>,
    // i32 metrics feed only the x86_64 AVX2 hard-decision kernel; other
    // targets allocate them (tiny: n_states elements) but never read them.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    cur_met_i32: Vec<i32>,
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    nxt_met_i32: Vec<i32>,
    cur_met_f32: Vec<f32>,
    nxt_met_f32: Vec<f32>,
    traceback: Vec<u16>,
}

impl ViterbiScratch {
    fn new(n_states: usize) -> Self {
        Self {
            cur_met_u32: vec![0u32; n_states],
            nxt_met_u32: vec![0u32; n_states],
            cur_met_i32: vec![0i32; n_states],
            nxt_met_i32: vec![0i32; n_states],
            cur_met_f32: vec![0.0f32; n_states],
            nxt_met_f32: vec![0.0f32; n_states],
            traceback: Vec::new(),
        }
    }

    /// Ensure `traceback` holds at least `needed` bytes, growing (not
    /// shrinking) it if the current call's frame is longer than any seen so
    /// far. A no-op -- no allocation -- whenever `needed` is within the
    /// buffer's already-grown length.
    #[inline]
    fn ensure_traceback(&mut self, needed: usize) {
        if self.traceback.len() < needed {
            self.traceback.resize(needed, 0u16);
        }
    }
}

// ---------------------------------------------------------------------------
// Public decoder struct
// ---------------------------------------------------------------------------

/// Rate-1/2 Viterbi convolutional decoder.
///
/// Decodes both zero-terminated frames ([`decode_hard`](Self::decode_hard)/
/// [`decode_soft`](Self::decode_soft), encoded with [`encode`](Self::encode))
/// and tail-biting frames
/// ([`decode_hard_tail_biting`](Self::decode_hard_tail_biting)/
/// [`decode_soft_tail_biting`](Self::decode_soft_tail_biting), encoded with
/// [`encode_tail_biting`](Self::encode_tail_biting); see the module doc's
/// "Tail-biting (WAVA)" section). Supports both hard-decision
/// (Hamming-metric) and soft-decision (max-log-MAP branch metric) modes in
/// either framing.
pub struct ViterbiDecoder {
    /// Constraint length $K$.  The encoder register holds $K-1$ bits.
    pub constraint_length: usize,
    trellis: TrellisTable,
    /// Preallocated ACS/traceback scratch (see [`ViterbiScratch`]). Behind a
    /// `RefCell` because `decode_hard`/`decode_soft` take `&self` (preserving
    /// their public signature); borrowing is uncontended (single-threaded,
    /// non-reentrant use per call).
    scratch: core::cell::RefCell<ViterbiScratch>,
}

/// Maximum number of WAVA "laps" (full passes around the circular block,
/// each continuing rather than resetting the ACS metrics — see the module
/// doc's "Tail-biting (WAVA)" section) attempted before giving up on
/// self-consistency and returning the best candidate found. 4 laps is the
/// usual figure cited for WAVA in the tail-biting decoding literature:
/// self-consistency is overwhelmingly reached within the first 1-2 laps in
/// practice (this crate's own tests never need more), so this is a safety
/// cap on pathological inputs, not a tuned performance parameter.
const WAVA_MAX_LAPS: usize = 4;

impl ViterbiDecoder {
    /// Create a decoder for a rate-1/2, constraint-length `k` code using the
    /// standard generator polynomials for that `k` (see `default_generators`).
    ///
    /// # Arguments
    ///
    /// * `k` - Constraint length (`1..=`[`MAX_CONSTRAINT_LENGTH`]).  K=7 uses
    ///   generators 0o133/0o171.
    ///
    /// # Returns
    ///
    /// A ready-to-use [`ViterbiDecoder`] with a precomputed $2^{k-1}$-state
    /// trellis (see the private `TrellisTable::build`).
    ///
    /// # Errors
    ///
    /// Returns [`FecError::InvalidParam`] if `k == 0` or
    /// `k > MAX_CONSTRAINT_LENGTH`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// assert_eq!(dec.constraint_length, 7);
    /// assert!(ViterbiDecoder::new(0).is_err());
    /// assert!(ViterbiDecoder::new(65).is_err());
    /// ```
    pub fn new(k: usize) -> Result<Self, FecError> {
        Self::check_k(k)?;
        let (g0, g1) = default_generators(k);
        let trellis = TrellisTable::build(k, g0, g1);
        let scratch = core::cell::RefCell::new(ViterbiScratch::new(trellis.n_states));
        Ok(Self {
            constraint_length: k,
            trellis,
            scratch,
        })
    }

    /// Create a decoder with explicit generator polynomials.
    ///
    /// # Arguments
    ///
    /// * `k`  - Constraint length (`1..=`[`MAX_CONSTRAINT_LENGTH`]).
    /// * `g0` - First generator polynomial (K-bit integer, MSB = current input).
    /// * `g1` - Second generator polynomial.
    ///
    /// # Returns
    ///
    /// A ready-to-use [`ViterbiDecoder`] using the given generators.
    ///
    /// # Errors
    ///
    /// Returns [`FecError::InvalidParam`] if `k == 0` or
    /// `k > MAX_CONSTRAINT_LENGTH`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::with_generators(7, 0o133, 0o171).unwrap();
    /// assert_eq!(dec.constraint_length, 7);
    /// ```
    pub fn with_generators(k: usize, g0: u32, g1: u32) -> Result<Self, FecError> {
        Self::check_k(k)?;
        let trellis = TrellisTable::build(k, g0, g1);
        let scratch = core::cell::RefCell::new(ViterbiScratch::new(trellis.n_states));
        Ok(Self {
            constraint_length: k,
            trellis,
            scratch,
        })
    }

    /// Validate `k` is within `1..=MAX_CONSTRAINT_LENGTH`, shared by
    /// [`ViterbiDecoder::new`] and [`ViterbiDecoder::with_generators`].
    fn check_k(k: usize) -> Result<(), FecError> {
        if k == 0 || k > MAX_CONSTRAINT_LENGTH {
            return Err(FecError::InvalidParam(
                "Viterbi constraint length must be in 1..=16",
            ));
        }
        Ok(())
    }

    /// Encode `info` bits as a zero-terminated rate-1/2 convolutional stream.
    ///
    /// Appends $K-1$ tail zeros after `info` to force the encoder to end in
    /// state 0, then outputs pairs `(c0, c1)` for each input bit.
    ///
    /// # Arguments
    ///
    /// * `info` - Information bits (values `0`/`1`), any length.
    ///
    /// # Returns
    ///
    /// A `Vec<u8>` of length `2 * (info.len() + K - 1)`, values in `{0, 1}`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let coded = dec.encode(&[1, 0, 1]);
    /// assert_eq!(coded.len(), 2 * (3 + 6));  // 3 info + 6 tail
    /// ```
    pub fn encode(&self, info: &[u8]) -> Vec<u8> {
        let k = self.constraint_length;
        let total = info.len() + k.saturating_sub(1);
        let mut coded = Vec::with_capacity(total * 2);
        let mut state = 0usize;
        for i in 0..total {
            let b = if i < info.len() {
                (info[i] & 1) as usize
            } else {
                0
            };
            let o0 = self.trellis.out0[state * 2 + b];
            let o1 = self.trellis.out1[state * 2 + b];
            coded.push(o0);
            coded.push(o1);
            state = self.trellis.next_state[state * 2 + b] as usize;
        }
        coded
    }

    /// Encode `info` bits as a **tail-biting** rate-1/2 convolutional stream
    /// (LTE PDCCH/PBCH-style — see the module doc's "Tail-biting" section).
    ///
    /// Unlike [`encode`](Self::encode), no tail bits are appended: the
    /// encoder's $(K-1)$-bit shift register is instead *pre-loaded*, before
    /// the first bit is encoded, with the last $K-1$ bits of `info` (the
    /// standard tail-biting construction). Concretely, per the state
    /// convention `TrellisTable::build` uses (new input enters the *most
    /// significant* bit, oldest retained bit is the least significant —
    /// $\mathrm{ns}(s, b) = (b \ll (K-2)) \mathrel{|} (s \gg 1)$), the
    /// preload state's bit $i$ (for $i = 0 \dots K-2$) is set to
    /// `info[info.len() - (K-1) + i]`, i.e. the same $(K-1)$-bit value the
    /// shift register would hold immediately *after* encoding those bits in
    /// their normal position at the end of the message.
    ///
    /// Because a shift register's state after $\geq K-1$ steps depends only
    /// on the most recent $K-1$ inputs (not on the state it started in),
    /// encoding the full message from this preload deterministically ends
    /// back in that same preload state — the defining property of a
    /// tail-biting code: the trellis's start and end state coincide, even
    /// though the receiver does not know in advance what that state is (see
    /// [`decode_hard_tail_biting`](Self::decode_hard_tail_biting) /
    /// [`decode_soft_tail_biting`](Self::decode_soft_tail_biting), which
    /// recover it via the Wrap-Around Viterbi Algorithm).
    ///
    /// A public method (rather than test-only) because callers implementing
    /// a tail-biting profile (e.g. LTE PDCCH) need to produce tail-biting
    /// codewords, not just decode them.
    ///
    /// # Arguments
    ///
    /// * `info` - Information bits (values `0`/`1`); length must be at least
    ///   $K-1$ (there must be enough bits to pre-load the register).
    ///
    /// # Returns
    ///
    /// A `Vec<u8>` of length `2 * info.len()` — no tail overhead, unlike
    /// [`encode`](Self::encode).
    ///
    /// # Errors
    ///
    /// Returns [`FecError::InvalidParam`] if `info.len() < K - 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info: Vec<u8> = vec![1, 0, 1, 1, 0, 0, 1, 0, 1];
    /// let coded = dec.encode_tail_biting(&info).unwrap();
    /// assert_eq!(coded.len(), 2 * info.len()); // no tail, unlike `encode`
    /// ```
    pub fn encode_tail_biting(&self, info: &[u8]) -> Result<Vec<u8>, FecError> {
        let k = self.constraint_length;
        let reg_len = k.saturating_sub(1);
        if info.len() < reg_len {
            return Err(FecError::InvalidParam(
                "tail-biting encode requires at least K-1 info bits to pre-load the register",
            ));
        }
        let n = info.len();
        let mut state = 0usize;
        // Bit i of the preload state = info[n - reg_len + i]: bit (reg_len-1)
        // (MSB) is the *last* message bit (most recently shifted in, per
        // `TrellisTable::build`'s `ns = (b << (K-2)) | (s >> 1)` convention),
        // bit 0 (LSB) is the oldest of the K-1 retained bits.
        for i in 0..reg_len {
            let bit = (info[n - reg_len + i] & 1) as usize;
            state |= bit << i;
        }
        let mut coded = Vec::with_capacity(n * 2);
        for &bit in info {
            let b = (bit & 1) as usize;
            let o0 = self.trellis.out0[state * 2 + b];
            let o1 = self.trellis.out1[state * 2 + b];
            coded.push(o0);
            coded.push(o1);
            state = self.trellis.next_state[state * 2 + b] as usize;
        }
        Ok(coded)
    }

    /// Hard-decision Viterbi decode.
    ///
    /// `coded` must contain flat pairs `[c0, c1, c0, c1, …]` of 0/1 values
    /// (length must be a multiple of 2).  The frame must be zero-terminated:
    /// the encoder appended $K-1$ tail zeros, so `coded.len()/2 ≥ K-1`.
    ///
    /// # Arguments
    ///
    /// * `coded` - Flat `[c0, c1, c0, c1, ...]` pairs of 0/1 values, length a
    ///   multiple of 2 (see the zero-termination requirement above).
    ///
    /// # Returns
    ///
    /// Decoded information bits (length = `coded.len()/2 - (K-1)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info = vec![1u8, 1, 0, 1, 0, 0, 1, 1];
    /// let coded = dec.encode(&info);
    /// assert_eq!(dec.decode_hard(&coded), info);
    /// ```
    pub fn decode_hard(&self, coded: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_hard_into(coded, &mut out);
        out
    }

    /// [`decode_hard`](Self::decode_hard) into a buffer the caller reuses.
    ///
    /// Once the decoder and `out` have seen a frame this long, the call does
    /// not allocate.
    ///
    /// # Arguments
    ///
    /// * `coded` - As for [`decode_hard`](Self::decode_hard).
    /// * `out` - Replaced by the decoded bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    ///
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let coded = dec.encode(&[1, 0, 1, 1]);
    /// let mut out = Vec::with_capacity(4);
    /// dec.decode_hard_into(&coded, &mut out);
    /// assert_eq!(out, [1, 0, 1, 1]);
    /// ```
    pub fn decode_hard_into(&self, coded: &[u8], out: &mut Vec<u8>) {
        #[cfg(target_arch = "x86_64")]
        if self.trellis.n_states == 64 && crate::simd_avx2::avx2_available() {
            return self.decode_hard_avx2(coded, out);
        }
        #[cfg(target_arch = "aarch64")]
        if self.trellis.n_states == 64 {
            return self.decode_hard_neon(coded, out);
        }
        self.decode_hard_scalar(coded, out)
    }

    /// Scalar reference implementation of hard-decision decode (see
    /// [`decode_hard`](Self::decode_hard)). Kept `pub(crate)` so tests can
    /// compare it directly against [`decode_hard_avx2`](Self::decode_hard_avx2).
    pub(crate) fn decode_hard_scalar(&self, coded: &[u8], out: &mut Vec<u8>) {
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        const INF: u32 = u32::MAX / 2;
        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_u32.iter_mut().for_each(|m| *m = INF);
        scratch.cur_met_u32[0] = 0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_u32,
            nxt_met_u32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_u32.as_mut_slice(), nxt_met_u32.as_mut_slice());

        // traceback[t * n_states + s] = previous state that led to s at step t.
        for t in 0..t_max {
            let r0 = coded[2 * t] & 1;
            let r1 = coded[2 * t + 1] & 1;
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            acs_step_hard_scalar(&self.trellis, cur_met, nxt_met, row, r0, r1);
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// AVX2-vectorised hard-decision decode for the K=7 (64-state) trellis.
    ///
    /// Uses `i32` Hamming path metrics (branch metrics are in `{0, 1, 2}`
    /// per step, so `i32` gives enormous headroom against overflow for any
    /// realistic frame length — a `u16` metric would need explicit
    /// saturation logic to stay safe on long frames, which AVX2 cannot do
    /// for `epi32`-width lanes without extra instructions, so plain
    /// non-saturating `i32` addition was chosen for simplicity and safety
    /// margin). See [`avx2_acs::acs_step_hard`] and [`ButterflyTables`] for
    /// the vectorisation strategy.
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_hard`](Self::decode_hard) after checking
    /// `n_states == 64` and `crate::simd_avx2::avx2_available()`; exposed as
    /// `pub(crate)` for the equivalence tests, which perform the same check.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn decode_hard_avx2(&self, coded: &[u8], out: &mut Vec<u8>) {
        debug_assert_eq!(self.trellis.n_states, 64, "AVX2 ACS path requires K=7");
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        // Generous headroom sentinel; see doc comment above for why `i32`
        // (not saturating, not `u16`) is safe here.
        const INF: i32 = i32::MAX / 4;
        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_i32.iter_mut().for_each(|m| *m = INF);
        scratch.cur_met_i32[0] = 0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_i32,
            nxt_met_i32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_i32.as_mut_slice(), nxt_met_i32.as_mut_slice());
        let bfly = &self.trellis.bfly;

        for t in 0..t_max {
            let r0 = (coded[2 * t] & 1) as i32;
            let r1 = (coded[2 * t + 1] & 1) as i32;
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            // SAFETY: caller guarantees AVX2 support (checked in
            // `decode_hard`/test callers); `bfly.half == 32` for n_states==64.
            unsafe {
                avx2_acs::acs_step_hard(cur_met, nxt_met, row, bfly, r0, r1);
            }
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// NEON-vectorised hard-decision decode for the K=7 (64-state) trellis.
    ///
    /// AArch64 counterpart of [`decode_hard_avx2`](Self::decode_hard_avx2);
    /// same `i32` metric domain and rationale (see that method's doc
    /// comment). See [`neon_acs::acs_step_hard`] and [`ButterflyTables`] for
    /// the vectorisation strategy.
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_hard`](Self::decode_hard) after checking
    /// `n_states == 64`; exposed as `pub(crate)` for the equivalence tests,
    /// which perform the same check. NEON is mandatory on AArch64, so no
    /// runtime feature check is needed here (unlike the AVX2 path).
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn decode_hard_neon(&self, coded: &[u8], out: &mut Vec<u8>) {
        debug_assert_eq!(self.trellis.n_states, 64, "NEON ACS path requires K=7");
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        // Generous headroom sentinel; see `decode_hard_avx2`'s doc comment
        // for why `i32` (not saturating, not `u16`) is safe here.
        const INF: i32 = i32::MAX / 4;
        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_i32.iter_mut().for_each(|m| *m = INF);
        scratch.cur_met_i32[0] = 0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_i32,
            nxt_met_i32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_i32.as_mut_slice(), nxt_met_i32.as_mut_slice());
        let bfly = &self.trellis.bfly;

        for t in 0..t_max {
            let r0 = (coded[2 * t] & 1) as i32;
            let r1 = (coded[2 * t + 1] & 1) as i32;
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            // SAFETY: NEON is mandatory on AArch64; `bfly.half == 32` for
            // n_states==64.
            unsafe {
                neon_acs::acs_step_hard(cur_met, nxt_met, row, bfly, r0, r1);
            }
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// Soft-decision Viterbi decode (max-log-MAP branch metric).
    ///
    /// `llr` contains paired LLR values `[L0, L1, L0, L1, …]` where
    /// $L_i > 0$ means bit $i$ is likely 0, $L_i < 0$ means likely 1.
    /// (Standard log-likelihood ratio convention.)
    ///
    /// The branch metric is $\sum_j (1 - 2\thinspace c_j)\thinspace L_j$ (maximized), which
    /// is the max-log-MAP approximation.
    ///
    /// # Arguments
    ///
    /// * `llr` - Flat `[L0, L1, L0, L1, ...]` paired LLR values (see the
    ///   sign convention above), length a multiple of 2.
    ///
    /// # Returns
    ///
    /// Decoded information bits (length = `llr.len()/2 - (K-1)`).
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info = vec![0u8; 8];
    /// let coded = dec.encode(&info);
    /// // Convert to soft LLR (error-free channel: 0→+10.0, 1→-10.0)
    /// let llr: Vec<f32> = coded.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
    /// assert_eq!(dec.decode_soft(&llr), info);
    /// ```
    pub fn decode_soft(&self, llr: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_soft_into(llr, &mut out);
        out
    }

    /// [`decode_soft`](Self::decode_soft) into a buffer the caller reuses.
    ///
    /// Once the decoder and `out` have seen a frame this long, the call does
    /// not allocate.
    ///
    /// # Arguments
    ///
    /// * `llr` - As for [`decode_soft`](Self::decode_soft).
    /// * `out` - Replaced by the decoded bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    ///
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let coded = dec.encode(&[1, 0, 1, 1]);
    /// let llr: Vec<f32> = coded.iter().map(|&b| if b == 0 { 1.0 } else { -1.0 }).collect();
    /// let mut out = Vec::with_capacity(4);
    /// dec.decode_soft_into(&llr, &mut out);
    /// assert_eq!(out, [1, 0, 1, 1]);
    /// ```
    pub fn decode_soft_into(&self, llr: &[f32], out: &mut Vec<u8>) {
        #[cfg(target_arch = "x86_64")]
        if self.trellis.n_states == 64 && crate::simd_avx2::avx2_available() {
            return self.decode_soft_avx2(llr, out);
        }
        #[cfg(target_arch = "aarch64")]
        if self.trellis.n_states == 64 {
            return self.decode_soft_neon(llr, out);
        }
        self.decode_soft_scalar(llr, out)
    }

    /// Scalar reference implementation of soft-decision decode (see
    /// [`decode_soft`](Self::decode_soft)). Kept `pub(crate)` so tests can
    /// compare it directly against [`decode_soft_avx2`](Self::decode_soft_avx2).
    pub(crate) fn decode_soft_scalar(&self, llr: &[f32], out: &mut Vec<u8>) {
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        let mut scratch = self.scratch.borrow_mut();
        scratch
            .cur_met_f32
            .iter_mut()
            .for_each(|m| *m = f32::NEG_INFINITY);
        scratch.cur_met_f32[0] = 0.0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());

        for t in 0..t_max {
            let l0 = llr[2 * t];
            let l1 = llr[2 * t + 1];
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            acs_step_soft_scalar(&self.trellis, cur_met, nxt_met, row, l0, l1);
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// AVX2-vectorised soft-decision (max-log-MAP) decode for the K=7
    /// (64-state) trellis.
    ///
    /// The branch metric $\mathrm{bm} = (1-2c_0)L_0 + (1-2c_1)L_1$ is fused
    /// directly into the vectorised ACS step (via precomputed $\pm 1$ sign
    /// tables built once per call below) rather than computed in a separate
    /// pass — profiling showed the scalar branch-metric arithmetic is not a
    /// separable cost, it is interleaved with the compare-select on every
    /// trellis edge, so fusing it avoids an extra memory round-trip.
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_soft`](Self::decode_soft) after checking
    /// `n_states == 64` and `crate::simd_avx2::avx2_available()`; exposed as
    /// `pub(crate)` for the equivalence tests, which perform the same check.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn decode_soft_avx2(&self, llr: &[f32], out: &mut Vec<u8>) {
        debug_assert_eq!(self.trellis.n_states, 64, "AVX2 ACS path requires K=7");
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        let bfly = &self.trellis.bfly;
        // bm = sign0*l0 + sign1*l1 replaces the per-edge (1-2*out)*L scalar
        // formula with a fused multiply-add over constant vectors; the sign
        // tables themselves are precomputed once at construction time (see
        // `ButterflyTables::build`), not re-derived on every decode call.
        let mut scratch = self.scratch.borrow_mut();
        scratch
            .cur_met_f32
            .iter_mut()
            .for_each(|m| *m = f32::NEG_INFINITY);
        scratch.cur_met_f32[0] = 0.0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());

        for t in 0..t_max {
            let l0 = llr[2 * t];
            let l1 = llr[2 * t + 1];
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            // SAFETY: caller guarantees AVX2 support (checked in
            // `decode_soft`/test callers); `bfly.half == 32` for n_states==64.
            unsafe {
                avx2_acs::acs_step_soft(
                    cur_met,
                    nxt_met,
                    row,
                    bfly,
                    &bfly.sign0_even,
                    &bfly.sign1_even,
                    &bfly.sign0_odd,
                    &bfly.sign1_odd,
                    l0,
                    l1,
                );
            }
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// NEON-vectorised soft-decision (max-log-MAP) decode for the K=7
    /// (64-state) trellis.
    ///
    /// AArch64 counterpart of [`decode_soft_avx2`](Self::decode_soft_avx2);
    /// same fused branch-metric strategy (see that method's doc comment).
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_soft`](Self::decode_soft) after checking
    /// `n_states == 64`; exposed as `pub(crate)` for the equivalence tests,
    /// which perform the same check. NEON is mandatory on AArch64, so no
    /// runtime feature check is needed here (unlike the AVX2 path).
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn decode_soft_neon(&self, llr: &[f32], out: &mut Vec<u8>) {
        debug_assert_eq!(self.trellis.n_states, 64, "NEON ACS path requires K=7");
        let k = self.constraint_length;
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        let tail = k.saturating_sub(1);
        let n_info = t_max.saturating_sub(tail);
        if n_info == 0 {
            out.clear();
            return;
        }

        let bfly = &self.trellis.bfly;
        let mut scratch = self.scratch.borrow_mut();
        scratch
            .cur_met_f32
            .iter_mut()
            .for_each(|m| *m = f32::NEG_INFINITY);
        scratch.cur_met_f32[0] = 0.0;
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());

        for t in 0..t_max {
            let l0 = llr[2 * t];
            let l1 = llr[2 * t + 1];
            let row = &mut traceback[t * n_states..(t + 1) * n_states];
            // SAFETY: NEON is mandatory on AArch64; `bfly.half == 32` for
            // n_states==64.
            unsafe {
                neon_acs::acs_step_soft(
                    cur_met,
                    nxt_met,
                    row,
                    bfly,
                    &bfly.sign0_even,
                    &bfly.sign1_even,
                    &bfly.sign0_odd,
                    &bfly.sign1_odd,
                    l0,
                    l1,
                );
            }
            core::mem::swap(&mut cur_met, &mut nxt_met);
        }

        self.traceback_from_zero(t_max, n_info, &traceback[..n_states * t_max], out);
    }

    /// Hard-decision Viterbi decode of a **tail-biting** frame (LTE
    /// PDCCH/PBCH-style; see the module doc's "Tail-biting (WAVA)" section).
    ///
    /// Unlike [`decode_hard`](Self::decode_hard), `coded` carries no
    /// zero-tail (it must be the direct output of
    /// [`encode_tail_biting`](Self::encode_tail_biting) or an equivalent
    /// tail-biting encoder) and the trellis's start/end state is not
    /// assumed to be 0 — it is recovered by the Wrap-Around Viterbi
    /// Algorithm (WAVA), which runs the same ACS recursion used by
    /// [`decode_hard`](Self::decode_hard) for up to four circular passes
    /// over `coded` until the best-metric final state is self-consistent
    /// with its own traceback.
    ///
    /// # Arguments
    ///
    /// * `coded` - Flat `[c0, c1, c0, c1, ...]` pairs of 0/1 values, length
    ///   a multiple of 2, with **no** zero-tail appended.
    ///
    /// # Returns
    ///
    /// Decoded information bits, length `coded.len()/2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info: Vec<u8> = vec![1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1];
    /// let coded = dec.encode_tail_biting(&info).unwrap();
    /// assert_eq!(dec.decode_hard_tail_biting(&coded), info);
    /// ```
    pub fn decode_hard_tail_biting(&self, coded: &[u8]) -> Vec<u8> {
        #[cfg(target_arch = "x86_64")]
        if self.trellis.n_states == 64 && crate::simd_avx2::avx2_available() {
            return self.decode_hard_tail_biting_avx2(coded);
        }
        #[cfg(target_arch = "aarch64")]
        if self.trellis.n_states == 64 {
            return self.decode_hard_tail_biting_neon(coded);
        }
        self.decode_hard_tail_biting_scalar(coded)
    }

    /// Scalar reference implementation of tail-biting hard-decision decode
    /// (see [`decode_hard_tail_biting`](Self::decode_hard_tail_biting)).
    /// Kept `pub(crate)` so tests can compare it directly against the
    /// AVX2/NEON variants, mirroring
    /// [`decode_hard_scalar`](Self::decode_hard_scalar). Calls the exact
    /// same [`acs_step_hard_scalar`] kernel `decode_hard_scalar` uses — the
    /// only differences are the initial metric vector (every state starts
    /// equally likely here, since the true start state is unknown, versus
    /// "state 0 only" there) and that the recursion may run for more than
    /// one pass over `coded` (a WAVA "lap") when the first pass's
    /// best-metric state is not yet self-consistent.
    pub(crate) fn decode_hard_tail_biting_scalar(&self, coded: &[u8]) -> Vec<u8> {
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let mut scratch = self.scratch.borrow_mut();
        // WAVA: the true start state is unknown, so every state starts
        // equally likely (contrast decode_hard_scalar's "state 0 only" init).
        scratch.cur_met_u32.iter_mut().for_each(|m| *m = 0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_u32,
            nxt_met_u32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_u32.as_mut_slice(), nxt_met_u32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let r0 = coded[2 * t] & 1;
                let r1 = coded[2 * t + 1] & 1;
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                acs_step_hard_scalar(&self.trellis, cur_met, nxt_met, row, r0, r1);
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] < cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break; // self-consistent circular path: done
            }
            // Renormalize before the next lap (a uniform shift changes no
            // ACS comparison's outcome) to keep metrics bounded across laps.
            let floor = cur_met[best_state];
            cur_met
                .iter_mut()
                .for_each(|m| *m = m.saturating_sub(floor));
        }
        decoded
    }

    /// AVX2-vectorised tail-biting hard-decision decode for the K=7
    /// (64-state) trellis. Same WAVA lap structure as
    /// [`decode_hard_tail_biting_scalar`](Self::decode_hard_tail_biting_scalar);
    /// each step calls the identical [`avx2_acs::acs_step_hard`] kernel
    /// used by [`decode_hard_avx2`](Self::decode_hard_avx2) (no duplicated
    /// kernel), simply run repeatedly over the same input with the
    /// previous lap's ending metrics carried forward as the next lap's
    /// starting metrics.
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_hard_tail_biting`](Self::decode_hard_tail_biting)
    /// after checking `n_states == 64` and `crate::simd_avx2::avx2_available()`;
    /// exposed as `pub(crate)` for the equivalence tests, which perform the
    /// same check.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn decode_hard_tail_biting_avx2(&self, coded: &[u8]) -> Vec<u8> {
        debug_assert_eq!(self.trellis.n_states, 64, "AVX2 ACS path requires K=7");
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_i32.iter_mut().for_each(|m| *m = 0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_i32,
            nxt_met_i32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_i32.as_mut_slice(), nxt_met_i32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];
        let bfly = &self.trellis.bfly;

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let r0 = (coded[2 * t] & 1) as i32;
                let r1 = (coded[2 * t + 1] & 1) as i32;
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                // SAFETY: caller guarantees AVX2 support (checked in
                // `decode_hard_tail_biting`/test callers); `bfly.half == 32`.
                unsafe {
                    avx2_acs::acs_step_hard(cur_met, nxt_met, row, bfly, r0, r1);
                }
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] < cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break;
            }
            let floor = cur_met[best_state];
            cur_met.iter_mut().for_each(|m| *m -= floor);
        }
        decoded
    }

    /// NEON-vectorised tail-biting hard-decision decode for the K=7
    /// (64-state) trellis. AArch64 counterpart of
    /// [`decode_hard_tail_biting_avx2`](Self::decode_hard_tail_biting_avx2);
    /// same WAVA lap structure and rationale, calling the identical
    /// [`neon_acs::acs_step_hard`] kernel used by
    /// [`decode_hard_neon`](Self::decode_hard_neon).
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_hard_tail_biting`](Self::decode_hard_tail_biting)
    /// after checking `n_states == 64`; exposed as `pub(crate)` for the
    /// equivalence tests, which perform the same check. NEON is mandatory
    /// on AArch64, so no runtime feature check is needed here.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn decode_hard_tail_biting_neon(&self, coded: &[u8]) -> Vec<u8> {
        debug_assert_eq!(self.trellis.n_states, 64, "NEON ACS path requires K=7");
        let n_states = self.trellis.n_states;
        let t_max = coded.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_i32.iter_mut().for_each(|m| *m = 0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_i32,
            nxt_met_i32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_i32.as_mut_slice(), nxt_met_i32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];
        let bfly = &self.trellis.bfly;

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let r0 = (coded[2 * t] & 1) as i32;
                let r1 = (coded[2 * t + 1] & 1) as i32;
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                // SAFETY: NEON is mandatory on AArch64; `bfly.half == 32`.
                unsafe {
                    neon_acs::acs_step_hard(cur_met, nxt_met, row, bfly, r0, r1);
                }
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] < cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break;
            }
            let floor = cur_met[best_state];
            cur_met.iter_mut().for_each(|m| *m -= floor);
        }
        decoded
    }

    /// Soft-decision Viterbi decode (max-log-MAP branch metric) of a
    /// **tail-biting** frame; see [`decode_hard_tail_biting`](Self::decode_hard_tail_biting)
    /// for the framing contract and [`decode_soft`](Self::decode_soft) for
    /// the LLR sign convention and branch-metric formula, both unchanged
    /// here — only the initial metrics and the (possibly repeated) WAVA lap
    /// structure differ.
    ///
    /// # Arguments
    ///
    /// * `llr` - Flat `[L0, L1, L0, L1, ...]` paired LLR values (see
    ///   [`decode_soft`](Self::decode_soft)'s sign convention), length a
    ///   multiple of 2, with **no** zero-tail appended.
    ///
    /// # Returns
    ///
    /// Decoded information bits, length `llr.len()/2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info: Vec<u8> = vec![1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1];
    /// let coded = dec.encode_tail_biting(&info).unwrap();
    /// let llr: Vec<f32> = coded.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
    /// assert_eq!(dec.decode_soft_tail_biting(&llr), info);
    /// ```
    pub fn decode_soft_tail_biting(&self, llr: &[f32]) -> Vec<u8> {
        #[cfg(target_arch = "x86_64")]
        if self.trellis.n_states == 64 && crate::simd_avx2::avx2_available() {
            return self.decode_soft_tail_biting_avx2(llr);
        }
        #[cfg(target_arch = "aarch64")]
        if self.trellis.n_states == 64 {
            return self.decode_soft_tail_biting_neon(llr);
        }
        self.decode_soft_tail_biting_scalar(llr)
    }

    /// Scalar reference implementation of tail-biting soft-decision decode
    /// (see [`decode_soft_tail_biting`](Self::decode_soft_tail_biting)).
    /// Kept `pub(crate)` so tests can compare it directly against the
    /// AVX2/NEON variants. Calls the exact same [`acs_step_soft_scalar`]
    /// kernel `decode_soft_scalar` uses; see
    /// [`decode_hard_tail_biting_scalar`](Self::decode_hard_tail_biting_scalar)'s
    /// doc comment for how the WAVA wrapper differs from the single-pass
    /// zero-terminated decoders.
    pub(crate) fn decode_soft_tail_biting_scalar(&self, llr: &[f32]) -> Vec<u8> {
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let mut scratch = self.scratch.borrow_mut();
        // WAVA: every state starts equally likely (contrast
        // decode_soft_scalar's "state 0 only" init); no state is ever
        // unreachable here, so unlike decode_soft_scalar there is no
        // `f32::NEG_INFINITY` sentinel to seed.
        scratch.cur_met_f32.iter_mut().for_each(|m| *m = 0.0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let l0 = llr[2 * t];
                let l1 = llr[2 * t + 1];
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                acs_step_soft_scalar(&self.trellis, cur_met, nxt_met, row, l0, l1);
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] > cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break;
            }
            // Renormalize before the next lap; see
            // `decode_hard_tail_biting_scalar`'s matching comment.
            let ceiling = cur_met[best_state];
            cur_met.iter_mut().for_each(|m| *m -= ceiling);
        }
        decoded
    }

    /// AVX2-vectorised tail-biting soft-decision (max-log-MAP) decode for
    /// the K=7 (64-state) trellis. Same WAVA lap structure as
    /// [`decode_soft_tail_biting_scalar`](Self::decode_soft_tail_biting_scalar);
    /// each step calls the identical [`avx2_acs::acs_step_soft`] kernel
    /// used by [`decode_soft_avx2`](Self::decode_soft_avx2) (no duplicated
    /// kernel).
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_soft_tail_biting`](Self::decode_soft_tail_biting)
    /// after checking `n_states == 64` and `crate::simd_avx2::avx2_available()`;
    /// exposed as `pub(crate)` for the equivalence tests, which perform the
    /// same check.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn decode_soft_tail_biting_avx2(&self, llr: &[f32]) -> Vec<u8> {
        debug_assert_eq!(self.trellis.n_states, 64, "AVX2 ACS path requires K=7");
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let bfly = &self.trellis.bfly;
        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_f32.iter_mut().for_each(|m| *m = 0.0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let l0 = llr[2 * t];
                let l1 = llr[2 * t + 1];
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                // SAFETY: caller guarantees AVX2 support (checked in
                // `decode_soft_tail_biting`/test callers); `bfly.half == 32`.
                unsafe {
                    avx2_acs::acs_step_soft(
                        cur_met,
                        nxt_met,
                        row,
                        bfly,
                        &bfly.sign0_even,
                        &bfly.sign1_even,
                        &bfly.sign0_odd,
                        &bfly.sign1_odd,
                        l0,
                        l1,
                    );
                }
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] > cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break;
            }
            let ceiling = cur_met[best_state];
            cur_met.iter_mut().for_each(|m| *m -= ceiling);
        }
        decoded
    }

    /// NEON-vectorised tail-biting soft-decision (max-log-MAP) decode for
    /// the K=7 (64-state) trellis. AArch64 counterpart of
    /// [`decode_soft_tail_biting_avx2`](Self::decode_soft_tail_biting_avx2);
    /// same WAVA lap structure and rationale, calling the identical
    /// [`neon_acs::acs_step_soft`] kernel used by
    /// [`decode_soft_neon`](Self::decode_soft_neon).
    ///
    /// # Safety requirement (caller-enforced)
    ///
    /// Only called from [`decode_soft_tail_biting`](Self::decode_soft_tail_biting)
    /// after checking `n_states == 64`; exposed as `pub(crate)` for the
    /// equivalence tests, which perform the same check. NEON is mandatory
    /// on AArch64, so no runtime feature check is needed here.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn decode_soft_tail_biting_neon(&self, llr: &[f32]) -> Vec<u8> {
        debug_assert_eq!(self.trellis.n_states, 64, "NEON ACS path requires K=7");
        let n_states = self.trellis.n_states;
        let t_max = llr.len() / 2;
        if t_max == 0 {
            return vec![];
        }

        let bfly = &self.trellis.bfly;
        let mut scratch = self.scratch.borrow_mut();
        scratch.cur_met_f32.iter_mut().for_each(|m| *m = 0.0);
        scratch.ensure_traceback(n_states * t_max);
        let ViterbiScratch {
            cur_met_f32,
            nxt_met_f32,
            traceback,
            ..
        } = &mut *scratch;
        let (mut cur_met, mut nxt_met) = (cur_met_f32.as_mut_slice(), nxt_met_f32.as_mut_slice());
        let tb = &mut traceback[..n_states * t_max];

        let mut decoded = Vec::new();
        for _lap in 0..WAVA_MAX_LAPS {
            for t in 0..t_max {
                let l0 = llr[2 * t];
                let l1 = llr[2 * t + 1];
                let row = &mut tb[t * n_states..(t + 1) * n_states];
                // SAFETY: NEON is mandatory on AArch64; `bfly.half == 32`.
                unsafe {
                    neon_acs::acs_step_soft(
                        cur_met,
                        nxt_met,
                        row,
                        bfly,
                        &bfly.sign0_even,
                        &bfly.sign1_even,
                        &bfly.sign0_odd,
                        &bfly.sign1_odd,
                        l0,
                        l1,
                    );
                }
                core::mem::swap(&mut cur_met, &mut nxt_met);
            }

            let mut best_state = 0usize;
            for s in 1..n_states {
                if cur_met[s] > cur_met[best_state] {
                    best_state = s;
                }
            }
            let (bits, implied_start) = self.wava_traceback(t_max, best_state, tb);
            decoded = bits;
            if implied_start == best_state {
                break;
            }
            let ceiling = cur_met[best_state];
            cur_met.iter_mut().for_each(|m| *m -= ceiling);
        }
        decoded
    }

    /// Decode hard-decision coded bits (alias for [`ViterbiDecoder::decode_hard`]).
    ///
    /// Kept for backward compatibility with the original stub API; see
    /// [`decode_hard`](Self::decode_hard) for the full contract (argument
    /// layout, zero-termination requirement, return value).
    ///
    /// # Arguments
    ///
    /// * `bits` - Same layout as [`decode_hard`](Self::decode_hard)'s `coded`.
    ///
    /// # Returns
    ///
    /// Same as [`decode_hard`](Self::decode_hard).
    ///
    /// # Examples
    ///
    /// ```
    /// use syndrome::viterbi::ViterbiDecoder;
    /// let dec = ViterbiDecoder::new(7).unwrap();
    /// let info = vec![1u8, 0, 1, 1];
    /// let coded = dec.encode(&info);
    /// assert_eq!(dec.decode(&coded), info);
    /// ```
    pub fn decode(&self, bits: &[u8]) -> Vec<u8> {
        self.decode_hard(bits)
    }

    // ---- private -----------------------------------------------------------

    /// Walk the traceback table from state 0 backward to recover decoded bits.
    ///
    /// `t_max` trellis steps; `n_info` is how many decoded bits to keep
    /// (steps 0..n_info); tail steps (n_info..t_max) are discarded.
    fn traceback_from_zero(
        &self,
        t_max: usize,
        n_info: usize,
        traceback: &[u16],
        decoded: &mut Vec<u8>,
    ) {
        let n_states = self.trellis.n_states;
        decoded.clear();
        decoded.resize(n_info, 0);
        let mut s = 0usize; // zero-terminated: start traceback at state 0

        for t in (0..t_max).rev() {
            let ps = traceback[t * n_states + s] as usize;
            // Recover input bit: check which branch (b=0 or b=1) from `ps` leads to `s`.
            let b = if self.trellis.next_state[ps * 2] as usize == s {
                0u8
            } else {
                1u8
            };
            if t < n_info {
                decoded[t] = b;
            }
            s = ps;
        }
    }

    /// Trace back `t_max` steps from `start_state` through a `traceback`
    /// table (`n_states` columns per step, `t_max` rows — the layout
    /// documented on [`decode_hard_scalar`](Self::decode_hard_scalar)),
    /// returning the recovered bits — all `t_max` of them, since a
    /// tail-biting frame carries no discardable zero-tail (contrast
    /// [`traceback_from_zero`](Self::traceback_from_zero), which drops the
    /// last `K-1`) — and the state the walk lands on at time 0 (the
    /// *implied start state*).
    ///
    /// A tail-biting path is self-consistent exactly when this implied
    /// start state equals `start_state`: that means the traced path forms a
    /// closed loop around the circular trellis, exactly what a genuine
    /// tail-biting encoding produces (see the module doc's "Tail-biting
    /// (WAVA)" section). Shared by every `decode_{hard,soft}_tail_biting_*`
    /// variant (scalar, AVX2, NEON), since they all build an
    /// identically-shaped traceback table regardless of metric domain.
    fn wava_traceback(
        &self,
        t_max: usize,
        start_state: usize,
        traceback: &[u16],
    ) -> (Vec<u8>, usize) {
        let n_states = self.trellis.n_states;
        let mut decoded = vec![0u8; t_max];
        let mut s = start_state;

        for t in (0..t_max).rev() {
            let ps = traceback[t * n_states + s] as usize;
            let b = if self.trellis.next_state[ps * 2] as usize == s {
                0u8
            } else {
                1u8
            };
            decoded[t] = b;
            s = ps;
        }
        (decoded, s)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn create_decoder() {
        let d = ViterbiDecoder::new(7).unwrap();
        assert_eq!(d.constraint_length, 7);
    }

    proptest! {
        #[test]
        fn decode_empty_returns_empty(k in 1usize..=MAX_CONSTRAINT_LENGTH) {
            let d = ViterbiDecoder::new(k).unwrap();
            let out = d.decode(&[]);
            prop_assert!(out.is_empty());
        }
    }

    #[test]
    fn encode_decode_hard_roundtrip_k7() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let info: Vec<u8> = vec![1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1];
        let coded = dec.encode(&info);
        // Encoded length = 2 * (n_info + K - 1)
        assert_eq!(coded.len(), 2 * (info.len() + 6));
        let decoded = dec.decode_hard(&coded);
        assert_eq!(decoded, info, "hard decode must exactly recover info bits");
    }

    #[test]
    fn encode_decode_hard_roundtrip_large_k() {
        // n_states = 2^(k-1) exceeds u8::MAX (256) once k >= 10, which used
        // to truncate `TrellisTable::next_state` and the traceback buffer
        // to u8 and silently corrupt every next-state above 255. Covers the
        // full advertised range up to MAX_CONSTRAINT_LENGTH so this gap
        // (previously untested: the proptest above stopped at k=9) cannot
        // regress silently again.
        for k in 10..=MAX_CONSTRAINT_LENGTH {
            let dec = ViterbiDecoder::new(k).unwrap();
            let info: Vec<u8> = (0..40).map(|i| ((i * 7) % 3 == 0) as u8).collect();
            let coded = dec.encode(&info);
            let decoded = dec.decode_hard(&coded);
            assert_eq!(decoded, info, "hard decode round-trip failed for k={k}");
        }
    }

    #[test]
    fn encode_decode_soft_roundtrip_k7() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let info: Vec<u8> = vec![1, 0, 1, 1, 0, 0, 1];
        let coded = dec.encode(&info);
        // Error-free soft channel: 0-bit → +8.0 LLR, 1-bit → -8.0 LLR.
        let llr: Vec<f32> = coded
            .iter()
            .map(|&b| if b == 0 { 8.0 } else { -8.0 })
            .collect();
        let decoded = dec.decode_soft(&llr);
        assert_eq!(decoded, info, "soft decode must exactly recover info bits");
    }

    #[test]
    fn single_bit_error_corrected_k7() {
        // Introduce a single coded-bit error; K=7 code can correct it.
        let dec = ViterbiDecoder::new(7).unwrap();
        let info: Vec<u8> = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 0];
        let mut coded = dec.encode(&info);
        coded[4] ^= 1; // flip one bit
        let decoded = dec.decode_hard(&coded);
        assert_eq!(
            decoded, info,
            "one-bit error must be corrected by K=7 decoder"
        );
    }

    #[test]
    fn all_zeros_encodes_to_all_zeros() {
        // All-zero input → all-zero codeword for any linear code.
        let dec = ViterbiDecoder::new(7).unwrap();
        let coded = dec.encode(&[0u8; 8]);
        assert!(coded.iter().all(|&b| b == 0));
    }

    #[test]
    fn with_generators_k7_standard() {
        // Explicit generators must produce same result as default K=7.
        let dec1 = ViterbiDecoder::new(7).unwrap();
        let dec2 = ViterbiDecoder::with_generators(7, 0o133, 0o171).unwrap();
        let info: Vec<u8> = vec![1, 0, 0, 1, 1, 0, 1];
        assert_eq!(dec1.encode(&info), dec2.encode(&info));
        let coded = dec1.encode(&info);
        assert_eq!(dec1.decode_hard(&coded), dec2.decode_hard(&coded));
    }

    proptest! {
        #[test]
        fn encode_decode_roundtrip_arbitrary_bits(
            bits in prop::collection::vec(0u8..=1u8, 1..=32)
        ) {
            let dec = ViterbiDecoder::new(7).unwrap();
            let coded = dec.encode(&bits);
            let decoded = dec.decode_hard(&coded);
            prop_assert_eq!(decoded, bits);
        }
    }

    // -----------------------------------------------------------------------
    // AVX2 vs. scalar equivalence (K=7 / 64-state ACS kernel)
    // -----------------------------------------------------------------------
    //
    // These tests only exercise the AVX2 path on hosts that actually have
    // AVX2 at runtime (checked explicitly, never assumed from
    // `target_feature` at compile time) so they degrade gracefully to a
    // no-op on non-AVX2 x86_64 hosts and are entirely absent on other
    // architectures.

    /// Small deterministic PRNG (splitmix64) so the equivalence tests are
    /// reproducible without adding a dependency on `rand`.
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn decode_soft_avx2_matches_scalar_on_random_noisy_llrs() {
        if !crate::simd_avx2::avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0xC0FF_EE00_1234_5678u64;
        for trial in 0..50 {
            let len = 100 + (splitmix64(&mut seed) as usize % 1901); // 100..=2000
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let coded = dec.encode(&info);
            // Noisy soft channel: correct-sign LLR plus continuous noise in
            // [-1.2, 1.2), occasionally flipping the sign outright so both
            // decoders see genuinely ambiguous (tie-adjacent) metrics.
            let llr: Vec<f32> = coded
                .iter()
                .map(|&b| {
                    let base = if b == 0 { 3.0 } else { -3.0 };
                    let noise = (splitmix64(&mut seed) % 2401) as f32 / 1000.0 - 1.2;
                    base + noise
                })
                .collect();
            let mut scalar = Vec::new();
            dec.decode_soft_scalar(&llr, &mut scalar);
            let mut avx2 = Vec::new();
            dec.decode_soft_avx2(&llr, &mut avx2);
            assert_eq!(
                scalar, avx2,
                "trial {trial} (len={len}) soft decode mismatch between scalar and AVX2"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn decode_hard_avx2_matches_scalar_on_random_bit_flips() {
        if !crate::simd_avx2::avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        for trial in 0..50 {
            let len = 100 + (splitmix64(&mut seed) as usize % 1901); // 100..=2000
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let mut coded = dec.encode(&info);
            // Flip roughly 5% of coded bits at pseudo-random positions.
            for bit in coded.iter_mut() {
                if splitmix64(&mut seed).is_multiple_of(20) {
                    *bit ^= 1;
                }
            }
            let mut scalar = Vec::new();
            dec.decode_hard_scalar(&coded, &mut scalar);
            let mut avx2 = Vec::new();
            dec.decode_hard_avx2(&coded, &mut avx2);
            assert_eq!(
                scalar, avx2,
                "trial {trial} (len={len}) hard decode mismatch between scalar and AVX2"
            );
        }
    }

    // -----------------------------------------------------------------------
    // NEON vs. scalar equivalence (K=7 / 64-state ACS kernel)
    // -----------------------------------------------------------------------
    //
    // NEON is mandatory on AArch64 (no runtime detection to skip), so these
    // tests run unconditionally there and are entirely absent on other
    // architectures — mirrors the AVX2 equivalence tests above.

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn decode_soft_neon_matches_scalar_on_random_noisy_llrs() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0xC0FF_EE00_1234_5678u64;
        for trial in 0..50 {
            let len = 100 + (splitmix64(&mut seed) as usize % 1901); // 100..=2000
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let coded = dec.encode(&info);
            // Noisy soft channel: correct-sign LLR plus continuous noise in
            // [-1.2, 1.2), occasionally flipping the sign outright so both
            // decoders see genuinely ambiguous (tie-adjacent) metrics.
            let llr: Vec<f32> = coded
                .iter()
                .map(|&b| {
                    let base = if b == 0 { 3.0 } else { -3.0 };
                    let noise = (splitmix64(&mut seed) % 2401) as f32 / 1000.0 - 1.2;
                    base + noise
                })
                .collect();
            let mut scalar = Vec::new();
            dec.decode_soft_scalar(&llr, &mut scalar);
            let mut neon = Vec::new();
            dec.decode_soft_neon(&llr, &mut neon);
            assert_eq!(
                scalar, neon,
                "trial {trial} (len={len}) soft decode mismatch between scalar and NEON"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn decode_hard_neon_matches_scalar_on_random_bit_flips() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        for trial in 0..50 {
            let len = 100 + (splitmix64(&mut seed) as usize % 1901); // 100..=2000
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let mut coded = dec.encode(&info);
            // Flip roughly 5% of coded bits at pseudo-random positions.
            for bit in coded.iter_mut() {
                if splitmix64(&mut seed).is_multiple_of(20) {
                    *bit ^= 1;
                }
            }
            let mut scalar = Vec::new();
            dec.decode_hard_scalar(&coded, &mut scalar);
            let mut neon = Vec::new();
            dec.decode_hard_neon(&coded, &mut neon);
            assert_eq!(
                scalar, neon,
                "trial {trial} (len={len}) hard decode mismatch between scalar and NEON"
            );
        }
    }

    #[test]
    fn decode_soft_moderate_noise_roundtrip_still_passes() {
        // Round-trip correctness at moderate noise (not just error-free or
        // single-bit-flip): a fixed, reproducible noisy LLR channel that
        // stays well within the K=7 code's correction capability.
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0xFEED_FACE_C0DE_BEEFu64;
        let info: Vec<u8> = (0..500)
            .map(|_| (splitmix64(&mut seed) & 1) as u8)
            .collect();
        let coded = dec.encode(&info);
        let llr: Vec<f32> = coded
            .iter()
            .map(|&b| {
                let base = if b == 0 { 4.0 } else { -4.0 };
                let noise = (splitmix64(&mut seed) % 3001) as f32 / 1000.0 - 1.5;
                base + noise
            })
            .collect();
        let decoded = dec.decode_soft(&llr);
        assert_eq!(
            decoded, info,
            "moderate-noise soft decode must still recover info bits"
        );
    }

    // -----------------------------------------------------------------------
    // Tail-biting (WAVA) encode/decode
    // -----------------------------------------------------------------------

    #[test]
    fn tail_biting_encode_requires_min_length() {
        // K=7 needs at least K-1=6 info bits to pre-load the register.
        let dec = ViterbiDecoder::new(7).unwrap();
        assert!(dec.encode_tail_biting(&[1, 0, 1, 0, 1]).is_err()); // 5 bits, too short
        assert!(dec.encode_tail_biting(&[1, 0, 1, 0, 1, 0]).is_ok()); // exactly K-1
    }

    #[test]
    fn tail_biting_encode_final_state_matches_preload_all_64_states() {
        // Mechanical property test (independent of decoding): for K=7 (64
        // states), construct messages whose last K-1=6 bits are set to
        // encode each of the 64 possible preload states, then independently
        // replay the encoder's own state transitions forward (via
        // `trellis.next_state`, not `encode_tail_biting`'s internal
        // formula) to confirm the final register state always equals the
        // preloaded one -- the defining property of tail-biting.
        let dec = ViterbiDecoder::new(7).unwrap();
        let reg_len = 6usize;
        let mut seed = 0xABCD_1234_5678_EF01u64;
        for state_val in 0usize..64 {
            for _trial in 0..3 {
                let len = 20 + (splitmix64(&mut seed) as usize % 80); // 20..=99
                let mut info: Vec<u8> = (0..len)
                    .map(|_| (splitmix64(&mut seed) & 1) as u8)
                    .collect();
                // Force the last reg_len bits to encode `state_val` per the
                // documented preload convention: bit i = info[n-reg_len+i].
                let n = info.len();
                for i in 0..reg_len {
                    info[n - reg_len + i] = ((state_val >> i) & 1) as u8;
                }
                let coded = dec.encode_tail_biting(&info).unwrap();
                assert_eq!(coded.len(), 2 * info.len());

                // Independently replay the shift register forward from the
                // documented preload state and confirm it lands back there.
                let mut replay_state = state_val;
                for &bit in &info {
                    let b = (bit & 1) as usize;
                    replay_state = dec.trellis.next_state[replay_state * 2 + b] as usize;
                }
                assert_eq!(
                    replay_state, state_val,
                    "tail-biting final state must equal preload state {state_val}"
                );
            }
        }
    }

    #[test]
    fn tail_biting_hard_wava_exact_recovery_all_64_start_states() {
        // Primary correctness bar: noiseless tail-biting round trip via the
        // WAVA decoder, across every one of the 64 possible K=7 start
        // states, for several random messages per state.
        let dec = ViterbiDecoder::new(7).unwrap();
        let reg_len = 6usize;
        let mut seed = 0x0BAD_F00D_1357_2468u64;
        for state_val in 0usize..64 {
            for _trial in 0..3 {
                let len = 20 + (splitmix64(&mut seed) as usize % 80); // 20..=99
                let mut info: Vec<u8> = (0..len)
                    .map(|_| (splitmix64(&mut seed) & 1) as u8)
                    .collect();
                let n = info.len();
                for i in 0..reg_len {
                    info[n - 1 - i] = ((state_val >> i) & 1) as u8;
                }
                let coded = dec.encode_tail_biting(&info).unwrap();
                let decoded = dec.decode_hard_tail_biting(&coded);
                assert_eq!(
                    decoded, info,
                    "hard WAVA decode must exactly recover info bits for start state {state_val}"
                );
            }
        }
    }

    #[test]
    fn tail_biting_soft_wava_exact_recovery_all_64_start_states() {
        // Noiseless soft-decision counterpart of the hard-decision test
        // above, using the same error-free-LLR convention as
        // `encode_decode_soft_roundtrip_k7`.
        let dec = ViterbiDecoder::new(7).unwrap();
        let reg_len = 6usize;
        let mut seed = 0x1122_3344_5566_7788u64;
        for state_val in 0usize..64 {
            for _trial in 0..2 {
                let len = 20 + (splitmix64(&mut seed) as usize % 80); // 20..=99
                let mut info: Vec<u8> = (0..len)
                    .map(|_| (splitmix64(&mut seed) & 1) as u8)
                    .collect();
                let n = info.len();
                for i in 0..reg_len {
                    info[n - 1 - i] = ((state_val >> i) & 1) as u8;
                }
                let coded = dec.encode_tail_biting(&info).unwrap();
                let llr: Vec<f32> = coded
                    .iter()
                    .map(|&b| if b == 0 { 8.0 } else { -8.0 })
                    .collect();
                let decoded = dec.decode_soft_tail_biting(&llr);
                assert_eq!(
                    decoded, info,
                    "soft WAVA decode must exactly recover info bits for start state {state_val}"
                );
            }
        }
    }

    #[test]
    fn tail_biting_soft_wava_ber_trends_down_with_snr() {
        use crate::channel_sim::AwgnChannel;
        // BER at increasing Eb/N0 should trend downward (not required to
        // hit zero at every point -- that's not realistic on a noisy
        // channel -- just confirm sane, monotone-ish behaviour).
        let dec = ViterbiDecoder::new(7).unwrap();
        let ebno_points = [-1.0f32, 1.0, 3.0, 6.0];
        let trials_per_point = 20u64;
        let msg_len = 200;
        let mut avg_bers = Vec::new();
        let mut seed = 0x9E37_79B9_1234_5678u64;

        for &ebno in &ebno_points {
            let mut total_ber = 0.0f64;
            for trial in 0..trials_per_point {
                let info: Vec<u8> = (0..msg_len)
                    .map(|_| (splitmix64(&mut seed) & 1) as u8)
                    .collect();
                let coded = dec.encode_tail_biting(&info).unwrap();
                let mut ch = AwgnChannel::new(ebno, 0.5, seed ^ trial);
                let llr = ch.transmit(&coded);
                let decoded = dec.decode_soft_tail_biting(&llr);
                total_ber += AwgnChannel::bit_error_rate(&decoded, &info);
            }
            avg_bers.push(total_ber / trials_per_point as f64);
        }

        // Sanity: BER must be small at high Eb/N0 and clearly worse at the
        // lowest tested Eb/N0.
        let (lowest, highest) = (avg_bers[0], *avg_bers.last().unwrap());
        assert!(
            highest < lowest,
            "BER should trend down as Eb/N0 increases: {avg_bers:?}"
        );
        assert!(
            highest < 0.05,
            "BER at the highest tested Eb/N0 should be small: {avg_bers:?}"
        );
    }

    // -----------------------------------------------------------------------
    // AVX2/NEON vs. scalar equivalence for the tail-biting (WAVA) paths
    // -----------------------------------------------------------------------

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn decode_hard_tail_biting_avx2_matches_scalar() {
        if !crate::simd_avx2::avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x2222_AAAA_3333_BBBBu64;
        for trial in 0..30 {
            let len = 50 + (splitmix64(&mut seed) as usize % 200);
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let mut coded = dec.encode_tail_biting(&info).unwrap();
            for bit in coded.iter_mut() {
                if splitmix64(&mut seed).is_multiple_of(20) {
                    *bit ^= 1;
                }
            }
            let scalar = dec.decode_hard_tail_biting_scalar(&coded);
            let avx2 = dec.decode_hard_tail_biting_avx2(&coded);
            assert_eq!(
                scalar, avx2,
                "trial {trial} (len={len}) tail-biting hard decode mismatch between scalar and AVX2"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn decode_soft_tail_biting_avx2_matches_scalar() {
        if !crate::simd_avx2::avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x4444_CCCC_5555_DDDDu64;
        for trial in 0..30 {
            let len = 50 + (splitmix64(&mut seed) as usize % 200);
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let coded = dec.encode_tail_biting(&info).unwrap();
            let llr: Vec<f32> = coded
                .iter()
                .map(|&b| {
                    let base = if b == 0 { 3.0 } else { -3.0 };
                    let noise = (splitmix64(&mut seed) % 2401) as f32 / 1000.0 - 1.2;
                    base + noise
                })
                .collect();
            let scalar = dec.decode_soft_tail_biting_scalar(&llr);
            let avx2 = dec.decode_soft_tail_biting_avx2(&llr);
            assert_eq!(
                scalar, avx2,
                "trial {trial} (len={len}) tail-biting soft decode mismatch between scalar and AVX2"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn decode_hard_tail_biting_neon_matches_scalar() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x2222_AAAA_3333_BBBBu64;
        for trial in 0..30 {
            let len = 50 + (splitmix64(&mut seed) as usize % 200);
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let mut coded = dec.encode_tail_biting(&info).unwrap();
            for bit in coded.iter_mut() {
                if splitmix64(&mut seed).is_multiple_of(20) {
                    *bit ^= 1;
                }
            }
            let scalar = dec.decode_hard_tail_biting_scalar(&coded);
            let neon = dec.decode_hard_tail_biting_neon(&coded);
            assert_eq!(
                scalar, neon,
                "trial {trial} (len={len}) tail-biting hard decode mismatch between scalar and NEON"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn decode_soft_tail_biting_neon_matches_scalar() {
        let dec = ViterbiDecoder::new(7).unwrap();
        let mut seed = 0x4444_CCCC_5555_DDDDu64;
        for trial in 0..30 {
            let len = 50 + (splitmix64(&mut seed) as usize % 200);
            let info: Vec<u8> = (0..len)
                .map(|_| (splitmix64(&mut seed) & 1) as u8)
                .collect();
            let coded = dec.encode_tail_biting(&info).unwrap();
            let llr: Vec<f32> = coded
                .iter()
                .map(|&b| {
                    let base = if b == 0 { 3.0 } else { -3.0 };
                    let noise = (splitmix64(&mut seed) % 2401) as f32 / 1000.0 - 1.2;
                    base + noise
                })
                .collect();
            let scalar = dec.decode_soft_tail_biting_scalar(&llr);
            let neon = dec.decode_soft_tail_biting_neon(&llr);
            assert_eq!(
                scalar, neon,
                "trial {trial} (len={len}) tail-biting soft decode mismatch between scalar and NEON"
            );
        }
    }
}
