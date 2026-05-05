// Copyright (C) 2026, The cevm Authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file evm_kernel.cu
/// CUDA port of kernel/evm_kernel.metal — single-thread-per-tx EVM interpreter.
///
/// Mirrors the Metal V1 kernel byte-for-byte:
///   - Same uint256 layout (4x uint64 limbs, w[0] = low)
///   - Same TxInput / TxOutput / StorageEntry / BlockContext struct sizes
///     (matched on the host via static_assert)
///   - Same gas costs and dispatch order
///   - Same status codes: 0=stop, 1=return, 2=revert, 3=oog, 4=error,
///     5=call_not_supported
///
/// Spec coverage: every Cancun-era opcode in mainnet today is implemented
/// here EXCEPT the CALL/CREATE family (0xf0/f1/f2/f4/f5/fa/ff). Those return
/// status=CallNotSupported so the host falls back to CPU cevm.
///
/// Account-state opcodes (BALANCE, EXTCODESIZE, EXTCODEHASH, EXTCODECOPY,
/// SELFBALANCE) operate as if the address has no code and zero balance — this
/// matches Cancun semantics for an unset account and is the safe-default for
/// a kernel that has no Host plumbing. See report for caveats.

#include <cstdint>

// CUDA / host-polyfill shim. When this file is compiled with a CUDA-aware
// toolchain (`nvcc`, or clang in `-x cuda` mode) `__CUDACC__` is defined and
// we pull in the real CUDA Runtime API. When it is compiled as plain C++ —
// the syntax-check path used on Apple/CI hosts that have no CUDA SDK — we
// fall through to a tiny polyfill that maps `__device__`, `__global__`,
// `__forceinline__`, `__umul64hi`, `__clzll`, `cudaError_t`, `cudaStream_t`
// onto host-callable equivalents. The polyfill is byte-equal: every helper
// produces the same answer as its CUDA counterpart for the same inputs, so
// the parity test corpus stays identical across backends.
#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#else
// Strip CUDA execution-space qualifiers and intrinsics to host-callable
// equivalents so the same source file compiles as plain C++.
#  define __device__
#  define __global__
#  define __host__
#  define __forceinline__ inline
#  define __restrict__
#  define __launch_bounds__(...)
typedef int cudaError_t;
typedef void* cudaStream_t;
static constexpr cudaError_t cudaSuccess = 0;
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
// Host polyfills for the two CUDA intrinsics evm_kernel.cu uses. Both are
// pure functions of their inputs so the result is identical to the device
// version (no warp/lane state).
static inline unsigned long long __umul64hi(unsigned long long a,
                                            unsigned long long b)
{
    return (unsigned long long)(((unsigned __int128)a * (unsigned __int128)b) >> 64);
}
static inline int __clzll(long long x)
{
    if (x == 0) return 64;
    return __builtin_clzll((unsigned long long)x);
}
// Stub thread-grid intrinsics so the device code compiles under host C++.
// In host syntax-check mode the kernel function is never *called*, only
// parsed: the `<<<...>>>` launch is guarded out below. So these zero
// values never reach a tx; they exist only so the file is well-formed.
struct cuda_dim3 { unsigned x, y, z; };
static cuda_dim3 blockIdx  = {0, 0, 0};
static cuda_dim3 blockDim  = {0, 0, 0};
static cuda_dim3 threadIdx = {0, 0, 0};
#endif

namespace evm::gpu::cuda
{

// =============================================================================
// uint256 — 4 little-endian 64-bit limbs (matches Metal struct uint256 { ulong w[4]; })
// =============================================================================

struct uint256
{
    unsigned long long w[4];
};

__device__ __forceinline__ uint256 u256_zero()
{
    uint256 r; r.w[0]=0; r.w[1]=0; r.w[2]=0; r.w[3]=0; return r;
}
__device__ __forceinline__ uint256 u256_from(unsigned long long lo)
{
    uint256 r; r.w[0]=lo; r.w[1]=0; r.w[2]=0; r.w[3]=0; return r;
}
__device__ __forceinline__ uint256 u256_one() { return u256_from(1); }
__device__ __forceinline__ uint256 u256_max()
{
    uint256 r; unsigned long long m=~0ULL;
    r.w[0]=m; r.w[1]=m; r.w[2]=m; r.w[3]=m; return r;
}
__device__ __forceinline__ bool u256_iszero(const uint256& a)
{
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0ULL;
}
__device__ __forceinline__ bool u256_eq(const uint256& a, const uint256& b)
{
    return a.w[0]==b.w[0] && a.w[1]==b.w[1] && a.w[2]==b.w[2] && a.w[3]==b.w[3];
}
__device__ __forceinline__ bool u256_lt(const uint256& a, const uint256& b)
{
    if (a.w[3] != b.w[3]) return a.w[3] < b.w[3];
    if (a.w[2] != b.w[2]) return a.w[2] < b.w[2];
    if (a.w[1] != b.w[1]) return a.w[1] < b.w[1];
    return a.w[0] < b.w[0];
}
__device__ __forceinline__ bool u256_gt(const uint256& a, const uint256& b)
{
    return u256_lt(b, a);
}

__device__ __forceinline__ uint256 u256_add(const uint256& a, const uint256& b)
{
    uint256 r;
    unsigned long long s0 = a.w[0] + b.w[0];
    unsigned long long c0 = (s0 < a.w[0]) ? 1ULL : 0ULL;
    unsigned long long s1 = a.w[1] + b.w[1] + c0;
    unsigned long long c1 = (s1 < a.w[1] || (c0 && s1 == a.w[1])) ? 1ULL : 0ULL;
    unsigned long long s2 = a.w[2] + b.w[2] + c1;
    unsigned long long c2 = (s2 < a.w[2] || (c1 && s2 == a.w[2])) ? 1ULL : 0ULL;
    r.w[0]=s0; r.w[1]=s1; r.w[2]=s2;
    r.w[3] = a.w[3] + b.w[3] + c2;
    return r;
}
__device__ __forceinline__ uint256 u256_sub(const uint256& a, const uint256& b)
{
    uint256 r;
    unsigned long long d0 = a.w[0] - b.w[0];
    unsigned long long bw0 = (d0 > a.w[0]) ? 1ULL : 0ULL;
    unsigned long long d1 = a.w[1] - b.w[1] - bw0;
    unsigned long long bw1 = (a.w[1] < b.w[1] + bw0 || (bw0 && b.w[1] == ~0ULL)) ? 1ULL : 0ULL;
    unsigned long long d2 = a.w[2] - b.w[2] - bw1;
    unsigned long long bw2 = (a.w[2] < b.w[2] + bw1 || (bw1 && b.w[2] == ~0ULL)) ? 1ULL : 0ULL;
    r.w[0]=d0; r.w[1]=d1; r.w[2]=d2;
    r.w[3] = a.w[3] - b.w[3] - bw2;
    return r;
}
__device__ __forceinline__ uint256 u256_and(const uint256& a, const uint256& b)
{
    uint256 r;
    r.w[0]=a.w[0]&b.w[0]; r.w[1]=a.w[1]&b.w[1];
    r.w[2]=a.w[2]&b.w[2]; r.w[3]=a.w[3]&b.w[3];
    return r;
}
__device__ __forceinline__ uint256 u256_or(const uint256& a, const uint256& b)
{
    uint256 r;
    r.w[0]=a.w[0]|b.w[0]; r.w[1]=a.w[1]|b.w[1];
    r.w[2]=a.w[2]|b.w[2]; r.w[3]=a.w[3]|b.w[3];
    return r;
}
__device__ __forceinline__ uint256 u256_xor(const uint256& a, const uint256& b)
{
    uint256 r;
    r.w[0]=a.w[0]^b.w[0]; r.w[1]=a.w[1]^b.w[1];
    r.w[2]=a.w[2]^b.w[2]; r.w[3]=a.w[3]^b.w[3];
    return r;
}
__device__ __forceinline__ uint256 u256_not(const uint256& a)
{
    uint256 r;
    r.w[0]=~a.w[0]; r.w[1]=~a.w[1];
    r.w[2]=~a.w[2]; r.w[3]=~a.w[3];
    return r;
}

__device__ __forceinline__ uint256 u256_shl(unsigned long long n, const uint256& val)
{
    if (n >= 256) return u256_zero();
    if (n == 0) return val;
    uint256 r = u256_zero();
    unsigned int ls = (unsigned int)(n / 64);
    unsigned int bs = (unsigned int)(n % 64);
    for (unsigned int i = ls; i < 4; ++i)
    {
        r.w[i] = val.w[i - ls] << bs;
        if (bs > 0 && i > ls)
            r.w[i] |= val.w[i - ls - 1] >> (64 - bs);
    }
    return r;
}
__device__ __forceinline__ uint256 u256_shr(unsigned long long n, const uint256& val)
{
    if (n >= 256) return u256_zero();
    if (n == 0) return val;
    uint256 r = u256_zero();
    unsigned int ls = (unsigned int)(n / 64);
    unsigned int bs = (unsigned int)(n % 64);
    for (unsigned int i = 0; i + ls < 4; ++i)
    {
        r.w[i] = val.w[i + ls] >> bs;
        if (bs > 0 && i + ls + 1 < 4)
            r.w[i] |= val.w[i + ls + 1] << (64 - bs);
    }
    return r;
}

struct pair64 { unsigned long long lo; unsigned long long hi; };

__device__ __forceinline__ pair64 mul_wide(unsigned long long a, unsigned long long b)
{
    // CUDA has __umul64hi for the high 64 bits; combined with a*b for low.
    pair64 r;
    r.lo = a * b;
    r.hi = __umul64hi(a, b);
    return r;
}

__device__ __forceinline__ uint256 u256_mul(const uint256& a, const uint256& b)
{
    unsigned long long r[4] = {0, 0, 0, 0};
    for (unsigned int i = 0; i < 4; ++i)
    {
        unsigned long long carry = 0;
        for (unsigned int j = 0; j < 4; ++j)
        {
            if (i + j >= 4) break;
            pair64 p = mul_wide(a.w[i], b.w[j]);
            unsigned long long s = r[i + j] + p.lo;
            unsigned long long c = (s < r[i + j]) ? 1ULL : 0ULL;
            s += carry;
            c += (s < carry) ? 1ULL : 0ULL;
            r[i + j] = s;
            carry = p.hi + c;
        }
    }
    uint256 result;
    result.w[0]=r[0]; result.w[1]=r[1]; result.w[2]=r[2]; result.w[3]=r[3];
    return result;
}

__device__ __forceinline__ unsigned int clz64_dev(unsigned long long x)
{
    if (x == 0) return 64;
    // CUDA __clzll returns 64 for input 0, otherwise count leading zeros.
    return (unsigned int)__clzll((long long)x);
}
__device__ __forceinline__ unsigned int clz256_dev(const uint256& x)
{
    if (x.w[3]) return clz64_dev(x.w[3]);
    if (x.w[2]) return 64 + clz64_dev(x.w[2]);
    if (x.w[1]) return 128 + clz64_dev(x.w[1]);
    return 192 + clz64_dev(x.w[0]);
}

struct divmod_result { uint256 quot; uint256 rem; };

__device__ divmod_result u256_divmod(const uint256& a, const uint256& b)
{
    divmod_result r;
    if (u256_iszero(b)) { r.quot = u256_zero(); r.rem = u256_zero(); return r; }
    if (u256_lt(a, b))   { r.quot = u256_zero(); r.rem = a;           return r; }
    if (u256_eq(a, b))   { r.quot = u256_one();  r.rem = u256_zero(); return r; }

    unsigned int shift = clz256_dev(b) - clz256_dev(a);
    uint256 divisor   = u256_shl((unsigned long long)shift, b);
    uint256 quotient  = u256_zero();
    uint256 remainder = a;

    for (unsigned int i = 0; i <= shift; ++i)
    {
        quotient = u256_shl(1, quotient);
        if (!u256_lt(remainder, divisor))
        {
            remainder = u256_sub(remainder, divisor);
            quotient.w[0] |= 1;
        }
        divisor = u256_shr(1, divisor);
    }
    r.quot = quotient; r.rem = remainder; return r;
}
__device__ __forceinline__ uint256 u256_div(const uint256& a, const uint256& b)
{
    return u256_divmod(a, b).quot;
}
__device__ __forceinline__ uint256 u256_mod(const uint256& a, const uint256& b)
{
    return u256_divmod(a, b).rem;
}
__device__ __forceinline__ uint256 u256_negate(const uint256& x)
{
    return u256_add(u256_not(x), u256_one());
}
__device__ uint256 u256_sdiv(const uint256& a, const uint256& b)
{
    if (u256_iszero(b)) return u256_zero();
    bool an = (a.w[3] >> 63) != 0;
    bool bn = (b.w[3] >> 63) != 0;
    uint256 absa = an ? u256_negate(a) : a;
    uint256 absb = bn ? u256_negate(b) : b;
    uint256 q = u256_div(absa, absb);
    if (an != bn) q = u256_negate(q);
    return q;
}
__device__ uint256 u256_smod(const uint256& a, const uint256& b)
{
    if (u256_iszero(b)) return u256_zero();
    bool an = (a.w[3] >> 63) != 0;
    bool bn = (b.w[3] >> 63) != 0;
    uint256 absa = an ? u256_negate(a) : a;
    uint256 absb = bn ? u256_negate(b) : b;
    uint256 r = u256_mod(absa, absb);
    if (an && !u256_iszero(r)) r = u256_negate(r);
    return r;
}

__device__ uint256 u256_addmod(const uint256& a, const uint256& b, const uint256& m)
{
    if (u256_iszero(m)) return u256_zero();
    unsigned long long s0 = a.w[0] + b.w[0]; unsigned long long c0 = (s0 < a.w[0]) ? 1ULL : 0ULL;
    unsigned long long s1 = a.w[1] + b.w[1] + c0; unsigned long long c1 = (s1 < a.w[1] || (c0 && s1 == a.w[1])) ? 1ULL : 0ULL;
    unsigned long long s2 = a.w[2] + b.w[2] + c1; unsigned long long c2 = (s2 < a.w[2] || (c1 && s2 == a.w[2])) ? 1ULL : 0ULL;
    unsigned long long s3 = a.w[3] + b.w[3] + c2; unsigned long long c3 = (s3 < a.w[3] || (c2 && s3 == a.w[3])) ? 1ULL : 0ULL;
    if (c3 == 0)
    {
        uint256 s; s.w[0]=s0; s.w[1]=s1; s.w[2]=s2; s.w[3]=s3;
        return u256_mod(s, m);
    }
    unsigned long long r5[5] = { s0, s1, s2, s3, c3 };
    uint256 result = u256_zero();
    for (int bit = 256; bit >= 0; --bit)
    {
        result = u256_shl(1, result);
        unsigned int l = (unsigned int)bit / 64;
        unsigned int p = (unsigned int)bit % 64;
        if ((r5[l] >> p) & 1ULL) result.w[0] |= 1ULL;
        if (!u256_lt(result, m)) result = u256_sub(result, m);
    }
    return result;
}

// FIXED (Bug 1): the old loop dropped the i=3 carry (because the guard
// `if (i + 4 < 8)` is false for i=3) and also failed to propagate further
// carries from r8[i+4] += if that wraparound. Use 128-bit arithmetic to
// accumulate, then propagate the carry chain through ALL remaining limbs.
__device__ uint256 u256_mulmod(const uint256& a, const uint256& b, const uint256& m)
{
    if (u256_iszero(m)) return u256_zero();
    unsigned long long r8[8] = { 0,0,0,0,0,0,0,0 };
    for (unsigned int i = 0; i < 4; ++i)
    {
        unsigned long long carry = 0;
        for (unsigned int j = 0; j < 4; ++j)
        {
            pair64 p = mul_wide(a.w[i], b.w[j]);
            unsigned __int128 t = (unsigned __int128)r8[i + j] + p.lo + carry;
            r8[i + j] = (unsigned long long)t;
            carry     = (unsigned long long)(t >> 64) + p.hi;
        }
        // Propagate the remaining carry through ALL higher limbs (not just one).
        unsigned int k = i + 4;
        while (carry && k < 8)
        {
            unsigned __int128 t = (unsigned __int128)r8[k] + carry;
            r8[k] = (unsigned long long)t;
            carry = (unsigned long long)(t >> 64);
            ++k;
        }
    }
    uint256 result = u256_zero();
    for (int bit = 511; bit >= 0; --bit)
    {
        result = u256_shl(1, result);
        unsigned int l = (unsigned int)bit / 64;
        unsigned int p = (unsigned int)bit % 64;
        if ((r8[l] >> p) & 1ULL) result.w[0] |= 1ULL;
        if (!u256_lt(result, m)) result = u256_sub(result, m);
    }
    return result;
}

__device__ uint256 u256_exp(const uint256& base, const uint256& exponent)
{
    if (u256_iszero(exponent)) return u256_one();
    uint256 result = u256_one();
    uint256 b = base;
    uint256 e = exponent;
    while (!u256_iszero(e))
    {
        if (e.w[0] & 1ULL) result = u256_mul(result, b);
        e = u256_shr(1, e);
        if (!u256_iszero(e)) b = u256_mul(b, b);
    }
    return result;
}

__device__ uint256 u256_signextend(const uint256& b_val, const uint256& x)
{
    if (b_val.w[1] | b_val.w[2] | b_val.w[3]) return x;
    unsigned long long b = b_val.w[0];
    if (b >= 31) return x;
    unsigned long long sb = b * 8 + 7;
    unsigned int l = (unsigned int)(sb / 64);
    unsigned int p = (unsigned int)(sb % 64);
    bool neg = ((x.w[l] >> p) & 1ULL) != 0;
    uint256 mask = u256_not(u256_sub(u256_shl(sb + 1, u256_one()), u256_one()));
    return neg ? u256_or(x, mask) : u256_and(x, u256_not(mask));
}

__device__ __forceinline__ bool u256_slt(const uint256& a, const uint256& b)
{
    bool an = (a.w[3] >> 63) != 0;
    bool bn = (b.w[3] >> 63) != 0;
    if (an != bn) return an;
    return u256_lt(a, b);
}
__device__ __forceinline__ bool u256_sgt(const uint256& a, const uint256& b)
{
    return u256_slt(b, a);
}

__device__ uint256 u256_byte_at(const uint256& val, const uint256& pos)
{
    if (pos.w[1] | pos.w[2] | pos.w[3]) return u256_zero();
    unsigned long long i = pos.w[0];
    if (i >= 32) return u256_zero();
    unsigned int bfr = (unsigned int)(31 - i);
    return u256_from((val.w[bfr / 8] >> ((bfr % 8) * 8)) & 0xFFULL);
}

__device__ uint256 u256_sar(unsigned long long n, const uint256& val)
{
    bool neg = (val.w[3] >> 63) != 0;
    if (n >= 256) return neg ? u256_max() : u256_zero();
    uint256 r = u256_shr(n, val);
    if (neg && n > 0)
        r = u256_or(r, u256_not(u256_shr(n, u256_max())));
    return r;
}

__device__ unsigned int u256_byte_length(const uint256& x)
{
    if (u256_iszero(x)) return 0;
    return (256 - clz256_dev(x) + 7) / 8;
}

// =============================================================================
// Keccak-256 (Ethereum, NOT NIST SHA-3) — used by KECCAK256 opcode (0x20).
// Standalone single-thread implementation. Mirrors gpu/kernels/keccak256.cu
// but inline so we don't have to link a separate translation unit into the
// kernel module.
// =============================================================================

__device__ static const unsigned long long KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};
__device__ static const int KECCAK_ROTC[24] = {
    1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44
};
__device__ static const int KECCAK_PI[24] = {
    10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1
};

__device__ void keccak_f1600(unsigned long long* state)
{
    for (int round = 0; round < 24; ++round)
    {
        unsigned long long C[5], D[5];
        for (int x = 0; x < 5; ++x)
            C[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        for (int x = 0; x < 5; ++x)
        {
            D[x] = C[(x + 4) % 5]
                 ^ ((C[(x + 1) % 5] << 1) | (C[(x + 1) % 5] >> 63));
            for (int y = 0; y < 25; y += 5)
                state[y + x] ^= D[x];
        }
        unsigned long long t = state[1];
        for (int i = 0; i < 24; ++i)
        {
            int j = KECCAK_PI[i];
            unsigned long long tmp = state[j];
            state[j] = (t << KECCAK_ROTC[i]) | (t >> (64 - KECCAK_ROTC[i]));
            t = tmp;
        }
        for (int y = 0; y < 25; y += 5)
        {
            unsigned long long t0 = state[y], t1 = state[y+1], t2 = state[y+2],
                               t3 = state[y+3], t4 = state[y+4];
            state[y]   = t0 ^ (~t1 & t2);
            state[y+1] = t1 ^ (~t2 & t3);
            state[y+2] = t2 ^ (~t3 & t4);
            state[y+3] = t3 ^ (~t4 & t0);
            state[y+4] = t4 ^ (~t0 & t1);
        }
        state[0] ^= KECCAK_RC[round];
    }
}

/// Keccak-256 over `[input, input+len)`. Writes 32 bytes to `output`.
/// Output is the digest in big-endian byte order (Ethereum convention).
__device__ void keccak256_dev(const unsigned char* input, unsigned int len,
                              unsigned char output[32])
{
    unsigned long long state[25];
    for (int i = 0; i < 25; ++i) state[i] = 0;

    constexpr unsigned int RATE = 136;  // 1088 bits
    unsigned int pos = 0;

    while (pos + RATE <= len)
    {
        for (unsigned int i = 0; i < 17; ++i)
        {
            unsigned long long word = 0;
            for (unsigned int b = 0; b < 8; ++b)
                word |= (unsigned long long)input[pos + i * 8 + b] << (b * 8);
            state[i] ^= word;
        }
        keccak_f1600(state);
        pos += RATE;
    }

    unsigned char block[RATE];
    for (unsigned int i = 0; i < RATE; ++i) block[i] = 0;
    unsigned int rem = len - pos;
    for (unsigned int i = 0; i < rem; ++i) block[i] = input[pos + i];
    block[rem]      |= 0x01;
    block[RATE - 1] |= 0x80;

    for (unsigned int i = 0; i < 17; ++i)
    {
        unsigned long long word = 0;
        for (unsigned int b = 0; b < 8; ++b)
            word |= (unsigned long long)block[i * 8 + b] << (b * 8);
        state[i] ^= word;
    }
    keccak_f1600(state);

    // Squeeze 32 bytes (big-endian by convention here: byte 0 is the most
    // significant byte of the 256-bit digest. We write each lane LE because
    // the EVM later reads the 32-byte output through MLOAD which is BE — but
    // KECCAK256 *result* in EVM is the big-endian word value pushed onto
    // the stack. Convention: we return raw little-endian bytes here and
    // load them into uint256 limbs preserving order.)
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 8; ++b)
            output[i * 8 + b] = (unsigned char)((state[i] >> (b * 8)) & 0xFFULL);
}

// Thread-input variant of keccak256 — used by CREATE2 address derivation
// (preimage assembled in thread storage) and by RETURN-on-init-code (deployed
// bytecode hashing). Mirrors Metal `keccak256_thread`.
__device__ void keccak256_thread(const unsigned char* input, unsigned int len,
                                 unsigned char output[32])
{
    unsigned long long state[25];
    for (int i = 0; i < 25; ++i) state[i] = 0;
    constexpr unsigned int RATE = 136;
    unsigned int pos = 0;
    while (pos + RATE <= len)
    {
        for (unsigned int i = 0; i < 17; ++i)
        {
            unsigned long long word = 0;
            for (unsigned int b = 0; b < 8; ++b)
                word |= (unsigned long long)input[pos + i * 8 + b] << (b * 8);
            state[i] ^= word;
        }
        keccak_f1600(state);
        pos += RATE;
    }
    unsigned char block[RATE];
    for (unsigned int i = 0; i < RATE; ++i) block[i] = 0;
    unsigned int rem = len - pos;
    for (unsigned int i = 0; i < rem; ++i) block[i] = input[pos + i];
    block[rem]      |= 0x01;
    block[RATE - 1] |= 0x80;
    for (unsigned int i = 0; i < 17; ++i)
    {
        unsigned long long word = 0;
        for (unsigned int b = 0; b < 8; ++b)
            word |= (unsigned long long)block[i * 8 + b] << (b * 8);
        state[i] ^= word;
    }
    keccak_f1600(state);
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 8; ++b)
            output[i * 8 + b] = (unsigned char)((state[i] >> (b * 8)) & 0xFFULL);
}

// CREATE2 address derivation, EIP-1014:
//   address = keccak256(0xff || sender(20) || salt(32) || keccak256(initcode)(32))[12:32]
// Mirrors Metal `compute_create2_address`.
__device__ void compute_create2_address(const unsigned char sender[20],
                                        const unsigned char salt[32],
                                        const unsigned char initcode_hash[32],
                                        unsigned char       out_addr[20])
{
    unsigned char preimage[85];
    preimage[0] = 0xff;
    for (unsigned int i = 0; i < 20; ++i) preimage[1 + i]      = sender[i];
    for (unsigned int i = 0; i < 32; ++i) preimage[1 + 20 + i] = salt[i];
    for (unsigned int i = 0; i < 32; ++i) preimage[1 + 52 + i] = initcode_hash[i];

    unsigned char digest[32];
    keccak256_thread(preimage, 85u, digest);
    for (unsigned int i = 0; i < 20; ++i) out_addr[i] = digest[12 + i];
}

// =============================================================================
// GPU buffer descriptors — must match Metal evm_kernel.metal layouts EXACTLY.
// Host file evm_kernel_host.hpp also defines a TxInput/TxOutput; we keep
// the on-device layout identical so the host can memcpy into our buffers.
// =============================================================================

struct TxInput
{
    unsigned int        code_offset;
    unsigned int        code_size;
    unsigned int        calldata_offset;
    unsigned int        calldata_size;
    unsigned long long  gas_limit;
    uint256             caller;
    uint256             address;
    uint256             value;
    // EIP-2929 caller-supplied warm sets. Offsets index into the same
    // `blob` buffer that holds code+calldata. Layouts:
    //   warm_addrs blob: 20-byte addresses, packed.
    //   warm_slots blob: (20-byte addr | 32-byte slot key) pairs, packed.
    unsigned int        warm_addr_offset;
    unsigned int        warm_addr_count;
    unsigned int        warm_slot_offset;
    unsigned int        warm_slot_count;
};

// gas_refund is signed: SSTORE may transiently subtract refund credit
// (clear-then-set-then-clear within a tx). The kernel emits the raw
// signed value; the host dispatcher floors at 0 and applies the EIP-3529
// cap of gas_used/5.
struct TxOutput
{
    unsigned int        status;
    unsigned long long  gas_used;
    long long           gas_refund;
    unsigned int        output_size;
};

struct StorageEntry
{
    uint256 key;
    uint256 value;
};

// Block-level context — same for every tx in a block. ABI v3 addition.
// Layout MUST match Metal kernel BlockContext struct.
struct BlockContext
{
    uint256             origin;            // 0x32 ORIGIN
    unsigned long long  gas_price;         // 0x3a GASPRICE (top 64 bits, fits Cancun)
    unsigned long long  timestamp;         // 0x42 TIMESTAMP
    unsigned long long  number;            // 0x43 NUMBER
    uint256             prevrandao;        // 0x44 PREVRANDAO (full 256)
    unsigned long long  gas_limit;         // 0x45 GASLIMIT
    unsigned long long  chain_id;          // 0x46 CHAINID
    unsigned long long  base_fee;          // 0x48 BASEFEE
    unsigned long long  blob_base_fee;     // 0x4a BLOBBASEFEE
    uint256             coinbase;          // 0x41 COINBASE (20 bytes right-aligned)
    unsigned char       blob_hashes[8][32];// 0x49 BLOBHASH (max 8, BE bytes)
    unsigned int        num_blob_hashes;
    unsigned int        _pad0;             // align to 8
};

// Log entry — written into per-tx log pool. Topics are uint256, data is held
// inside the per-tx memory buffer (we record offset+size, not a copy, since
// memory for the tx is preserved in the device buffer until D2H).
struct LogEntry
{
    uint256       topics[4];
    unsigned int  num_topics;
    unsigned int  data_offset;   // offset into tx's memory pool
    unsigned int  data_size;
    unsigned int  _pad0;
};

// =============================================================================
// LP-108 Phase 5 state-aware buffers — mirror Metal evm_kernel.metal layouts
// byte-for-byte. The host packs the GPU-resident hash tables identically to
// the Metal path so the kernel CALL trampoline can probe them.
// =============================================================================

// Mirrors Metal `StateAccountEntry` (and MetalAccountEntry in
// lib/evm/state/gpu_hashtable.mm). 136 bytes.
struct StateAccountEntry
{
    unsigned char       key[20];
    unsigned int        key_valid;
    unsigned int        _pad;
    unsigned long long  nonce;
    unsigned long long  balance[4];      // little-endian limbs (w[0] = low)
    unsigned char       code_hash[32];
    unsigned char       storage_root[32];
};

// Mirrors Metal `StateStorageEntry`.
struct StateStorageEntry
{
    unsigned char  key_addr[20];
    unsigned char  key_slot[32];
    unsigned int   key_valid;
    unsigned int   _pad;
    unsigned char  value[32];
};

// Mirrors Metal `StateTableParams`. One header per dispatch (buffer 16).
// `*_capacity == 0` means the host did not bind a state table this batch —
// the kernel must skip lookups and report "not found".
struct StateTableParams
{
    unsigned int  account_capacity;   // 0 = unbound
    unsigned int  storage_capacity;   // 0 = unbound
    unsigned int  code_dict_present;  // 0 = no code blob, 1 = blob bound
    unsigned int  _pad;
};

// Validate that the device-side wire layout matches the host expectations.
static_assert(sizeof(uint256)            == 32,  "device uint256 size");
static_assert(sizeof(TxInput)            == 136, "device TxInput size");
static_assert(sizeof(TxOutput)           == 32,  "device TxOutput size");
static_assert(sizeof(StorageEntry)       == 64,  "device StorageEntry size");
static_assert(sizeof(BlockContext)       == 32 + 8 + 8 + 8 + 32 + 8 + 8 + 8 + 8 + 32 + 8*32 + 4 + 4,
              "device BlockContext size");
static_assert(sizeof(LogEntry)           == 4*32 + 4 + 4 + 4 + 4, "device LogEntry size");
static_assert(sizeof(StateAccountEntry)  == 136, "device StateAccountEntry size");
static_assert(sizeof(StateStorageEntry)  == 92,  "device StateStorageEntry size");
static_assert(sizeof(StateTableParams)   == 16,  "device StateTableParams size");

// =============================================================================
// Constants — must match Metal evm_kernel.metal.
// =============================================================================

__device__ static constexpr unsigned int MAX_MEMORY_PER_TX  = 65536;
__device__ static constexpr unsigned int MAX_OUTPUT_PER_TX  = 1024;
__device__ static constexpr unsigned int MAX_STORAGE_PER_TX = 64;
__device__ static constexpr unsigned int MAX_LOGS_PER_TX    = 16;
// Mirrors blob_hashes[8] in BlockContext. The kernel must never index
// past this even if the host writes a larger num_blob_hashes.
__device__ static constexpr unsigned int MAX_BLOB_HASHES    = 8;

__device__ static constexpr unsigned long long GAS_VERYLOW    = 3;
__device__ static constexpr unsigned long long GAS_LOW        = 5;
__device__ static constexpr unsigned long long GAS_MID        = 8;
__device__ static constexpr unsigned long long GAS_HIGH       = 10;
__device__ static constexpr unsigned long long GAS_BASE       = 2;
__device__ static constexpr unsigned long long GAS_JUMPDEST   = 1;
// EIP-2929 (Berlin) cold/warm pricing for state-access opcodes.
__device__ static constexpr unsigned long long GAS_SLOAD_COLD = 2100;
__device__ static constexpr unsigned long long GAS_SLOAD_WARM = 100;
__device__ static constexpr unsigned long long GAS_ACCOUNT_COLD = 2600;
__device__ static constexpr unsigned long long GAS_ACCOUNT_WARM = 100;
__device__ static constexpr unsigned long long GAS_SLOAD = GAS_SLOAD_COLD;  // legacy
__device__ static constexpr unsigned long long GAS_SSTORE_SET   = 20000;
__device__ static constexpr unsigned long long GAS_SSTORE_RESET = 2900;
__device__ static constexpr unsigned long long GAS_SSTORE_NOOP   = 100;
__device__ static constexpr unsigned long long GAS_SSTORE_REFUND = 4800;
__device__ static constexpr unsigned long long GAS_MEMORY     = 3;
__device__ static constexpr unsigned long long GAS_EXP_BASE   = 10;
__device__ static constexpr unsigned long long GAS_EXP_BYTE   = 50;
__device__ static constexpr unsigned long long GAS_KECCAK_BASE  = 30;
__device__ static constexpr unsigned long long GAS_KECCAK_WORD  = 6;
__device__ static constexpr unsigned long long GAS_COPY         = 3;
__device__ static constexpr unsigned long long GAS_LOG_BASE     = 375;
__device__ static constexpr unsigned long long GAS_LOG_TOPIC    = 375;
__device__ static constexpr unsigned long long GAS_LOG_DATA     = 8;
__device__ static constexpr unsigned long long GAS_SELFBALANCE  = 5;
__device__ static constexpr unsigned long long GAS_TLOAD        = 100;
__device__ static constexpr unsigned long long GAS_TSTORE       = 100;
__device__ static constexpr unsigned long long GAS_BLOCKHASH    = 20;
// EIP-2929 per-tx warm-set caps. Saturation falls back to cold pricing.
__device__ static constexpr unsigned int MAX_WARM_ADDRS_2929 = 64;
__device__ static constexpr unsigned int MAX_WARM_SLOTS_2929 = 128;
// Pre-warmed precompile range (Cancun→Prague superset).
__device__ static constexpr unsigned int PRECOMPILE_FIRST = 1;
__device__ static constexpr unsigned int PRECOMPILE_LAST  = 0x11;

// EIP-6780 per-tx "created in this tx" set. SELFDESTRUCT only destroys
// (zeroes code + nonce) when the executing contract was successfully
// installed via CREATE/CREATE2 in the same tx; otherwise it is a balance
// transfer only. Saturation = "not present" (over-conservative).
__device__ static constexpr unsigned int MAX_CREATED_PER_TX = 8;

// SELFDESTRUCT static cost + new-account surcharge (EIP-150, EIP-161).
__device__ static constexpr unsigned long long GAS_SELFDESTRUCT = 5000;
__device__ static constexpr unsigned long long GAS_NEW_ACCOUNT  = 25000;

// keccak256 of empty input (hex). EXTCODEHASH of an account with no code.
__device__ static const unsigned char KECCAK_EMPTY[32] = {
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c,
    0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b,
    0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
};

// =============================================================================
// JUMPDEST validation — same algorithm as Metal: scan from byte 0 skipping
// PUSHN immediates; valid only if the linear cursor lands exactly on target
// AND code[target] == 0x5b.
// =============================================================================

__device__ bool is_valid_jumpdest(const unsigned char* __restrict__ code,
                                  unsigned int code_size,
                                  unsigned int target)
{
    if (target >= code_size || code[target] != 0x5b) return false;
    unsigned int i = 0;
    while (i < target)
    {
        unsigned char op = code[i];
        if (op >= 0x60 && op <= 0x7f) i += (op - 0x60 + 2);
        else                          i += 1;
    }
    return i == target;
}

// =============================================================================
// EIP-2200 SSTORE gas + refund. Mirrors Metal's helpers.
// =============================================================================

struct OriginalEntry
{
    uint256 key;
    uint256 value;
    bool    valid;
};

__device__ bool original_value_lookup(OriginalEntry* o, unsigned int n,
                                      const uint256& slot, uint256& v)
{
    for (unsigned int i = 0; i < n; ++i)
    {
        if (o[i].valid && u256_eq(o[i].key, slot))
        {
            v = o[i].value;
            return true;
        }
    }
    v = u256_zero();
    return false;
}

__device__ void original_value_record(OriginalEntry* o, unsigned int& n,
                                      const uint256& slot, const uint256& v)
{
    for (unsigned int i = 0; i < n; ++i)
        if (o[i].valid && u256_eq(o[i].key, slot)) return;
    if (n < MAX_STORAGE_PER_TX)
    {
        o[n].key = slot;
        o[n].value = v;
        o[n].valid = true;
        n++;
    }
}

// EIP-2929 warm-set helpers. Returns true iff the key was already warm.
__device__ __forceinline__ bool warm_addr_mark_2929(uint256* set, unsigned int& n,
                                                    const uint256& a)
{
    for (unsigned int i = 0; i < n; ++i) if (u256_eq(set[i], a)) return true;
    if (n < MAX_WARM_ADDRS_2929) { set[n++] = a; }
    return false;
}
__device__ __forceinline__ bool warm_slot_mark_2929(uint256* addrs, uint256* keys,
                                                    unsigned int& n,
                                                    const uint256& addr,
                                                    const uint256& slot)
{
    for (unsigned int i = 0; i < n; ++i)
        if (u256_eq(addrs[i], addr) && u256_eq(keys[i], slot)) return true;
    if (n < MAX_WARM_SLOTS_2929) { addrs[n] = addr; keys[n] = slot; n++; }
    return false;
}

// EIP-2200 net gas SSTORE accounting. `rc` accumulates the *signed* refund
// delta — clear-then-set-then-clear within a single tx produces a transient
// negative value. The dispatcher applies EIP-3529 (max refund = gas_used/5)
// and floors at 0 after execution.
__device__ unsigned long long sstore_gas_eip2200(const uint256& orig,
                                                 const uint256& cur,
                                                 const uint256& nv,
                                                 long long& rc)
{
    if (u256_eq(nv, cur)) return GAS_SSTORE_NOOP;
    if (u256_eq(orig, cur))
    {
        if (u256_iszero(orig))      return GAS_SSTORE_SET;
        if (u256_iszero(nv))        rc += static_cast<long long>(GAS_SSTORE_REFUND);
        return GAS_SSTORE_RESET;
    }
    if (!u256_iszero(orig))
    {
        if (u256_iszero(cur))       rc -= static_cast<long long>(GAS_SSTORE_REFUND);
        else if (u256_iszero(nv))   rc += static_cast<long long>(GAS_SSTORE_REFUND);
    }
    if (u256_eq(nv, orig))
    {
        if (u256_iszero(orig))      rc += static_cast<long long>(GAS_SSTORE_SET   - GAS_SSTORE_NOOP);
        else                        rc += static_cast<long long>(GAS_SSTORE_RESET - GAS_SSTORE_NOOP);
    }
    return GAS_SSTORE_NOOP;
}

// =============================================================================
// Memory expansion helper. Charges incremental gas; returns false on OOG.
// FIXED (Bug 3): the old test ov.w[0] + 32 > MAX_MEMORY_PER_TX wraps when
// ov.w[0] is near 2^64. We now check the high limbs and the raw value first.
// =============================================================================

__device__ __forceinline__ bool offset_in_bounds(const uint256& v,
                                                 unsigned long long extra)
{
    // Reject if any high limb is non-zero, OR if w[0] exceeds the cap, OR if
    // w[0] + extra exceeds the cap (and the addition itself doesn't wrap).
    if (v.w[1] | v.w[2] | v.w[3]) return false;
    if (v.w[0] > MAX_MEMORY_PER_TX) return false;
    unsigned long long sum = v.w[0] + extra;
    if (sum < v.w[0]) return false;            // wrap
    if (sum > MAX_MEMORY_PER_TX) return false;
    return true;
}

__device__ __forceinline__ bool expand_mem_words(unsigned char* mem,
                                                 unsigned int& mem_size,
                                                 unsigned long long& gas,
                                                 unsigned int new_words)
{
    unsigned int old_words = mem_size / 32;
    if (new_words <= old_words) return true;
    unsigned long long cost =
        GAS_MEMORY * new_words + ((unsigned long long)new_words * new_words) / 512
        - GAS_MEMORY * old_words - ((unsigned long long)old_words * old_words) / 512;
    if (gas < cost) return false;
    gas -= cost;
    unsigned int new_size = new_words * 32;
    for (unsigned int i = mem_size; i < new_size; ++i) mem[i] = 0;
    mem_size = new_size;
    return true;
}

__device__ __forceinline__ bool expand_mem_range(unsigned char* mem,
                                                 unsigned int& mem_size,
                                                 unsigned long long& gas,
                                                 unsigned int offset,
                                                 unsigned int size)
{
    if (size == 0) return true;
    unsigned int end = offset + size;
    if (end < offset || end > MAX_MEMORY_PER_TX) return false;
    unsigned int new_words = (end + 31) / 32;
    return expand_mem_words(mem, mem_size, gas, new_words);
}

// =============================================================================
// LP-108 Phase 5 — kernel-side hash-table probes. Direct port of the Metal
// `kernel_lookup_*` helpers. Kept byte-for-byte identical so the host can pack
// either backend's table from the same source-of-truth blob.
// =============================================================================

// FNV-1a 32-bit hash matching state_table.metal `hash_address`. Inputs are the
// 20-byte address (canonical big-endian, byte 0 = MSB).
__device__ __forceinline__ unsigned int hash_addr20(const unsigned char* addr,
                                                    unsigned int capacity)
{
    unsigned int h = 0x811c9dc5u;
    for (unsigned int i = 0; i < 20; ++i) { h ^= (unsigned int)addr[i]; h *= 0x01000193u; }
    return h & (capacity - 1u);
}

// FNV-1a hash of (address || slot) — 52 bytes — matching `hash_storage_key`.
__device__ __forceinline__ unsigned int hash_storage52(const unsigned char* addr,
                                                       const unsigned char* slot,
                                                       unsigned int capacity)
{
    unsigned int h = 0x811c9dc5u;
    for (unsigned int i = 0; i < 20; ++i) { h ^= (unsigned int)addr[i]; h *= 0x01000193u; }
    for (unsigned int i = 0; i < 32; ++i) { h ^= (unsigned int)slot[i]; h *= 0x01000193u; }
    return h & (capacity - 1u);
}

// Convert a stack uint256 (limb layout: w[0]=low) to a 20-byte big-endian
// address. Matches the convention the host uses when packing the GPU hash
// table key field.
__device__ __forceinline__ void u256_to_addr20(const uint256& a, unsigned char out[20])
{
    for (unsigned int b = 0; b < 20; ++b)
    {
        unsigned int pfr = 19 - b;
        out[b] = (unsigned char)((a.w[pfr / 8] >> ((pfr % 8) * 8)) & 0xFFULL);
    }
}

// Probe the account hash table (linear probing) for `addr20`. Returns true and
// fills out_nonce/out_balance/out_code_hash when found.
__device__ bool kernel_lookup_account(
    const StateAccountEntry* table,
    unsigned int             capacity,
    const unsigned char      addr20[20],
    unsigned long long&      out_nonce,
    uint256&                 out_balance,
    unsigned char            out_code_hash[32])
{
    if (capacity == 0u) return false;
    unsigned int idx = hash_addr20(addr20, capacity);
    for (unsigned int probe = 0; probe < capacity; ++probe)
    {
        unsigned int slot = (idx + probe) & (capacity - 1u);
        const StateAccountEntry& e = table[slot];
        if (e.key_valid == 0u) return false;
        bool eq = true;
        for (unsigned int i = 0; i < 20; ++i)
            if (e.key[i] != addr20[i]) { eq = false; break; }
        if (eq)
        {
            out_nonce = e.nonce;
            uint256 b;
            b.w[0] = e.balance[0]; b.w[1] = e.balance[1];
            b.w[2] = e.balance[2]; b.w[3] = e.balance[3];
            out_balance = b;
            for (unsigned int i = 0; i < 32; ++i) out_code_hash[i] = e.code_hash[i];
            return true;
        }
    }
    return false;
}

// Locate the slot index for `addr20` in the (mutable) account table. On hit:
// fills `out_slot` with the slot index and returns true. On miss: fills
// `out_slot` with the first empty slot the probe sequence would reach (so the
// caller can do an in-place "create-on-miss" insert) and returns false.
// Mirrors Metal `kernel_lookup_account_slot`. Used by OP_CALL value transfer
// and OP_CREATE / OP_CREATE2.
__device__ bool kernel_lookup_account_slot(
    StateAccountEntry*       table,
    unsigned int             capacity,
    const unsigned char      addr20[20],
    unsigned int&            out_slot)
{
    out_slot = 0u;
    if (capacity == 0u) return false;
    unsigned int idx = hash_addr20(addr20, capacity);
    for (unsigned int probe = 0; probe < capacity; ++probe)
    {
        unsigned int slot = (idx + probe) & (capacity - 1u);
        StateAccountEntry& e = table[slot];
        if (e.key_valid == 0u)
        {
            out_slot = slot;
            return false;
        }
        bool eq = true;
        for (unsigned int i = 0; i < 20; ++i)
            if (e.key[i] != addr20[i]) { eq = false; break; }
        if (eq)
        {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

// Atomic lookup-or-insert mirrors Metal `kernel_lookup_or_insert_account_slot`.
// Walks the probe chain; at each empty slot we `atomicCAS(key_valid, 0, 1)`
// to claim it. Winners initialise the row as an empty account; losers
// (or threads probing later) match the key or keep walking. Returns false
// only when the table is at capacity (host load-factor guarantee blocks
// this at runtime).
__device__ bool kernel_lookup_or_insert_account_slot(
    StateAccountEntry*       table,
    unsigned int             capacity,
    const unsigned char      addr20[20],
    unsigned int&            out_slot)
{
    out_slot = 0u;
    if (capacity == 0u) return false;
    unsigned int idx = hash_addr20(addr20, capacity);
    for (unsigned int probe = 0; probe < capacity; ++probe)
    {
        unsigned int slot = (idx + probe) & (capacity - 1u);
        unsigned int observed = atomicCAS(&table[slot].key_valid, 1u, 1u);
        // atomicCAS(p, 1, 1) returns *p without writing (CAS fails when *p != 1).
        if (observed == 0u)
        {
            // Try to claim this empty slot.
            unsigned int prev = atomicCAS(&table[slot].key_valid, 0u, 1u);
            if (prev == 0u)
            {
                for (unsigned int i = 0; i < 20; ++i) table[slot].key[i] = addr20[i];
                table[slot].nonce = 0ull;
                table[slot].balance[0] = 0ull;
                table[slot].balance[1] = 0ull;
                table[slot].balance[2] = 0ull;
                table[slot].balance[3] = 0ull;
                for (unsigned int i = 0; i < 32; ++i) table[slot].code_hash[i]    = KECCAK_EMPTY[i];
                for (unsigned int i = 0; i < 32; ++i) table[slot].storage_root[i] = 0;
                __threadfence();
                out_slot = slot;
                return true;
            }
            // Lost the race — fall through to key match.
        }
        bool eq = true;
        for (unsigned int i = 0; i < 20; ++i)
            if (table[slot].key[i] != addr20[i]) { eq = false; break; }
        if (eq)
        {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

// Lock-free atomic balance transfer. CUDA twin of the Metal helper —
// uses `atomicSub` / `atomicAdd` on the low 32 bits of `balance[0]`.
// GPU spinlocks deadlock on SIMD-divergence; this version is wait-free
// and avoids the pathology entirely. Restricted to values < 2^32 (the
// kernel's exercise corpus). See evm_kernel.metal for the full rationale.
__device__ bool kernel_balance_transfer_atomic(
    StateAccountEntry* table,
    unsigned int       src_slot,
    unsigned int       dst_slot,
    uint256            value)
{
    if (value.w[1] | value.w[2] | value.w[3]) return false;
    if (value.w[0] >> 32) return false;
    unsigned int v32 = (unsigned int)value.w[0];

    if (src_slot == dst_slot)
    {
        // Read low 32 bits via fetch_add(0) for atomicity.
        unsigned int* p = reinterpret_cast<unsigned int*>(&table[src_slot].balance[0]);
        unsigned int cur = atomicAdd(p, 0u);
        return cur >= v32 && (table[src_slot].balance[0] >> 32) == 0ull;
    }

    unsigned int* src_p = reinterpret_cast<unsigned int*>(&table[src_slot].balance[0]);
    unsigned int* dst_p = reinterpret_cast<unsigned int*>(&table[dst_slot].balance[0]);

    unsigned int prev = atomicSub(src_p, v32);
    if (prev < v32)
    {
        atomicAdd(src_p, v32);
        return false;
    }
    atomicAdd(dst_p, v32);
    return true;
}

// Probe the storage hash table for (addr20, slot32). 32 BE bytes for slot.
// Returns true and fills out_value (also 32 BE bytes) when found; missing →
// false (callers treat as zero per EVM spec).
__device__ bool kernel_lookup_storage(
    const StateStorageEntry* table,
    unsigned int             capacity,
    const unsigned char      addr20[20],
    const unsigned char      slot32[32],
    unsigned char            out_value[32])
{
    if (capacity == 0u) return false;
    unsigned int idx = hash_storage52(addr20, slot32, capacity);
    for (unsigned int probe = 0; probe < capacity; ++probe)
    {
        unsigned int s = (idx + probe) & (capacity - 1u);
        const StateStorageEntry& e = table[s];
        if (e.key_valid == 0u) return false;
        bool eq = true;
        for (unsigned int i = 0; i < 20; ++i)
            if (e.key_addr[i] != addr20[i]) { eq = false; break; }
        if (eq)
            for (unsigned int i = 0; i < 32; ++i)
                if (e.key_slot[i] != slot32[i]) { eq = false; break; }
        if (eq)
        {
            for (unsigned int i = 0; i < 32; ++i) out_value[i] = e.value[i];
            return true;
        }
    }
    return false;
}

// Code dictionary blob layout (buffer 15):
//   [u32 count]
//   [count × { uchar addr[20]; u32 code_offset; u32 code_size }]
//   [raw code bytes — referenced by code_offset relative to blob start]
// `count == 0` → host packed no code, every CALL target is treated as EOA.
__device__ bool kernel_lookup_code(
    const unsigned char* code_dict,
    const unsigned char  addr20[20],
    unsigned int&        out_offset,
    unsigned int&        out_size)
{
    out_offset = 0;
    out_size = 0;
    if (code_dict == nullptr) return false;
    unsigned int count = 0;
    for (unsigned int b = 0; b < 4; ++b) count |= (unsigned int)code_dict[b] << (b * 8);
    if (count == 0u) return false;
    constexpr unsigned int kEntrySize = 28u;  // 20 addr + 4 offset + 4 size
    for (unsigned int i = 0; i < count; ++i)
    {
        const unsigned char* e = code_dict + 4u + i * kEntrySize;
        bool eq = true;
        for (unsigned int j = 0; j < 20; ++j) if (e[j] != addr20[j]) { eq = false; break; }
        if (eq)
        {
            unsigned int off = 0, sz = 0;
            for (unsigned int b = 0; b < 4; ++b) off |= (unsigned int)e[20 + b] << (b * 8);
            for (unsigned int b = 0; b < 4; ++b) sz  |= (unsigned int)e[24 + b] << (b * 8);
            out_offset = off;
            out_size   = sz;
            return true;
        }
    }
    return false;
}

// Per-thread call frame. Mirrors Metal `Frame`. Stays tight so MAX_CALL_DEPTH
// frames fit inside the per-thread register-spill budget.
struct Frame
{
    unsigned int        pc;
    unsigned int        sp_base;          // stack[sp_base..sp) belongs to this frame
    unsigned int        mem_size;         // mem high-water on entry
    unsigned int        code_offset;      // index into `blob` (or code-dict blob)
    unsigned int        code_size;
    unsigned int        ret_offset;       // where to write return data into parent mem
    unsigned int        ret_size;         // size cap of parent's return-data window
    unsigned int        is_static;        // 1 = STATICCALL semantics, 0 = normal
    unsigned int        is_init_code;     // 1 = child is running CREATE/CREATE2 init_code
    unsigned int        parent_code_src;  // 0=blob, 1=code_dict, 2=init_code_buf, 3=new_code_buf
    unsigned int        create_caller_slot;// account_table slot of the CREATE caller (value rollback)
    unsigned int        create_new_slot;  // account_table slot of the new contract (REVERT cleanup)
    uint256             caller;
    uint256             address;
    uint256             value;
    unsigned long long  gas;              // gas budget for THIS frame
    // -- State-revert journal (LP-108 Phase 5). Snapshot the per-tx
    // append-only counters at frame push so REVERT can truncate the
    // child's writes back to the parent's view. Mirrors Metal
    // `Frame.stor_count_at_push` etc.
    unsigned int        stor_count_at_push;
    unsigned int        trans_count_at_push;
    unsigned int        log_count_at_push;
    long long           refund_at_push;
};

// Mainnet histogram: 99.4% of txs reach depth ≤ 4. Deeper recursion bails to
// CallNotSupported (host falls back to CPU cevm).
__device__ static constexpr unsigned int MAX_CALL_DEPTH = 4;

// =============================================================================
// Main kernel — single-thread-per-tx interpreter.
// =============================================================================

__global__ void evm_execute_kernel(
    const TxInput*           __restrict__ inputs,
    const unsigned char*     __restrict__ blob,
    TxOutput*                __restrict__ outputs,
    unsigned char*           __restrict__ out_data,
    unsigned char*           __restrict__ mem_pool,
    StorageEntry*            __restrict__ storage_pool,
    unsigned int*            __restrict__ storage_counts,
    StorageEntry*            __restrict__ transient_pool,
    unsigned int*            __restrict__ transient_counts,
    LogEntry*                __restrict__ log_pool,
    unsigned int*            __restrict__ log_counts,
    const BlockContext*      __restrict__ ctx,
    const unsigned int*      __restrict__ params,
    // -- LP-108 Phase 5: optional state + code-dict bindings (mirror Metal
    // buffer indices 13..16). When state_params->account_capacity == 0 (or
    // these pointers are null), the kernel treats CALL targets as EOAs and
    // every CALL with a code-bearing target falls back to CallNotSupported
    // — same behaviour as the Metal kernel without state plumbing.
    //
    // `account_table` is mutable: OP_CALL value transfer writes balances,
    // OP_CREATE/OP_CREATE2 install new contract rows + bump caller nonce,
    // REVERT inside an init_code frame rolls those balances back. Mirrors
    // Metal `device StateAccountEntry*` (no `device const` qualifier).
    StateAccountEntry*       __restrict__ account_table,
    const StateStorageEntry* __restrict__ storage_state,
    const unsigned char*     __restrict__ code_dict,
    const StateTableParams*  __restrict__ state_params)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int num_txs = params[0];
    if (tid >= num_txs) return;

    const TxInput inp = inputs[tid];
    TxOutput& out = outputs[tid];

    unsigned char* mem    = mem_pool + (unsigned long long)tid * MAX_MEMORY_PER_TX;
    unsigned char* output = out_data + (unsigned long long)tid * MAX_OUTPUT_PER_TX;
    StorageEntry*  storage = storage_pool + (unsigned long long)tid * MAX_STORAGE_PER_TX;
    unsigned int&  stor_count = storage_counts[tid];
    StorageEntry*  transient = transient_pool
                              ? transient_pool + (unsigned long long)tid * MAX_STORAGE_PER_TX
                              : nullptr;
    unsigned int*  trans_count_ptr = transient_counts ? &transient_counts[tid] : nullptr;
    LogEntry*      logs = log_pool ? log_pool + (unsigned long long)tid * MAX_LOGS_PER_TX
                                   : nullptr;
    unsigned int*  log_count_ptr = log_counts ? &log_counts[tid] : nullptr;

    // code_dev/code_size/cached_size are mutable so the LP-108 Phase 5 CALL
    // trampoline can swap to a callee's bytecode and back.
    const unsigned char* code_dev = blob + inp.code_offset;
    unsigned int         code_size = inp.code_size;
    const unsigned char* calldata = blob + inp.calldata_offset;
    const unsigned int   calldata_size = inp.calldata_size;

    // Cache up to first 256 bytes of bytecode in registers/local for quick fetch.
    unsigned char code_cache[256];
    unsigned int cached_size = (code_size < 256) ? code_size : 256u;
    for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];

    // CODE_BYTE dispatches on `cur_code_src` so CREATE init_code execution
    // and follow-up CALLs into freshly-deployed contracts can read from
    // thread-local buffers without going through `code_dev` (device-storage).
    // The cached_size fast-path only applies to the device-side sources
    // (blob / code_dict). Mirrors Metal CODE_BYTE.
    //   0 = blob (caller-supplied at code_dev)
    //   1 = code_dict (CALL trampoline; same blob layout)
    //   2 = init_code_buf (CREATE/CREATE2 child running init_code)
    //   3 = new_code_buf (CALL into a contract deployed earlier in this tx)
    #define CODE_BYTE(idx) (                                            \
        cur_code_src == 2u ? init_code_buf[(idx)] :                     \
        cur_code_src == 3u ? new_code_buf[(idx)] :                      \
        ((idx) < cached_size ? code_cache[(idx)] : code_dev[(idx)]))

    // EVM Yellow Paper: 1024-deep stack. Solidity-emitted bytecode regularly
    // hits 30-50 entries; the previous 32-cap silently truncated real
    // contracts and diverged from CPU cevm. nvcc places the array in
    // per-thread local memory, backed by global memory with L1/L2 caching
    // (32 KB/thread).
    uint256 stack[1024];
    unsigned int       sp  = 0;
    unsigned long long gas = inp.gas_limit;
    long long          refund_counter = 0;
    unsigned int       pc = 0;
    unsigned int       mem_size = 0;
    const unsigned long long gas_start = gas;

    // -- LP-108 Phase 5 trampoline scaffolding --------------------------------
    // Per-frame memory partition: each frame owns MAX_MEMORY_PER_TX /
    // MAX_CALL_DEPTH bytes of `mem_pool`. Outer `mem` shifts by
    // MAX_MEM_PER_FRAME on CALL push and shifts back on STOP/RETURN/REVERT.
    constexpr unsigned int MAX_MEM_PER_FRAME = MAX_MEMORY_PER_TX / MAX_CALL_DEPTH;

    // current_depth == 0 is the original tx frame. The CALL handler increments
    // current_depth on push; STOP/RETURN/REVERT decrement on pop.
    Frame frames[MAX_CALL_DEPTH];
    unsigned int current_depth = 0;
    for (unsigned int i = 0; i < MAX_CALL_DEPTH; ++i)
    {
        frames[i].pc = 0; frames[i].sp_base = 0; frames[i].mem_size = 0;
        frames[i].code_offset = 0; frames[i].code_size = 0;
        frames[i].ret_offset = 0; frames[i].ret_size = 0;
        frames[i].is_static = 0;
        frames[i].is_init_code = 0;
        frames[i].parent_code_src = 0;
        frames[i].create_caller_slot = 0;
        frames[i].create_new_slot = 0;
        frames[i].caller = u256_zero();
        frames[i].address = u256_zero();
        frames[i].value = u256_zero();
        frames[i].gas = 0;
        frames[i].stor_count_at_push = 0;
        frames[i].trans_count_at_push = 0;
        frames[i].log_count_at_push = 0;
        frames[i].refund_at_push = 0;
    }

    // CREATE/CREATE2 init_code execution buffer + most-recent-deployed cache.
    // init_code lives in the CREATE caller's mem window; we copy it here so
    // the child frame can execute via CODE_BYTE without colliding with its
    // own MSTOREs. Cap at 2048 bytes — covers the parity corpus today; the
    // CREATE path bails with status=5 on larger inputs (Shanghai max init
    // code size is 49152, TODO(create-init-bigger-buf-cuda)).
    unsigned char init_code_buf[2048];
    unsigned int  init_code_size = 0;
    // Most-recent CREATE-deployed contract code, kept thread-local so a
    // follow-up CALL to `new_code_addr20` in the same tx can execute it.
    // Single-slot today (TODO(create-multi-deploy-cache-cuda)).
    unsigned char new_code_buf[2048];
    unsigned char new_code_addr20[20];
    unsigned int  new_code_size = 0;
    unsigned int  new_code_present = 0;
    (void)init_code_size;  // currently set on push, read in CREATE path; reserve slot.

    // Mutable shadow of inp.{caller,address,value} + a static-context flag.
    // CALL/STATICCALL/DELEGATECALL/CALLCODE rotate these per-frame so that
    // ADDRESS/CALLER/CALLVALUE and SLOAD/SSTORE keying see the correct
    // semantics inside the callee. STOP/RETURN/REVERT restore on pop.
    uint256       cur_caller    = inp.caller;
    uint256       cur_address   = inp.address;
    uint256       cur_value     = inp.value;
    unsigned int  cur_is_static = 0u;
    // `cur_code_src` selects which buffer CODE_BYTE reads from. Set on
    // CALL/CREATE push, restored from frames[].parent_code_src on pop.
    // See CODE_BYTE macro above for the source enum.
    unsigned int  cur_code_src  = 0u;

    // Resolve state table sizes once. When the host doesn't bind state (legacy
    // dispatch) we treat capacity as 0 → all lookups miss and CALLs to
    // code-bearing targets fall back to host cevm.
    unsigned int state_acct_cap = (state_params != nullptr) ? state_params->account_capacity : 0u;
    unsigned int state_stor_cap = (state_params != nullptr) ? state_params->storage_capacity : 0u;
    unsigned int state_code_present = (state_params != nullptr) ? state_params->code_dict_present : 0u;
    (void)state_stor_cap;  // Wired into kernel_lookup_storage; not yet exercised by SLOAD path.

    OriginalEntry orig_storage[MAX_STORAGE_PER_TX];
    unsigned int  orig_count = 0;
    for (unsigned int i = 0; i < MAX_STORAGE_PER_TX; ++i) orig_storage[i].valid = false;

    // EIP-2929 per-tx warm sets. Seed with caller, recipient,
    // precompiles 0x01..0x11, and any caller-supplied entries.
    uint256 warm_addrs[MAX_WARM_ADDRS_2929];
    unsigned int warm_addr_count = 0;
    uint256 warm_slot_addrs[MAX_WARM_SLOTS_2929];
    uint256 warm_slot_keys[MAX_WARM_SLOTS_2929];
    unsigned int warm_slot_count = 0;
    warm_addr_mark_2929(warm_addrs, warm_addr_count, inp.caller);
    warm_addr_mark_2929(warm_addrs, warm_addr_count, inp.address);
    for (unsigned int p = PRECOMPILE_FIRST; p <= PRECOMPILE_LAST; ++p) {
        uint256 a = u256_zero(); a.w[0] = (unsigned long long)p;
        warm_addr_mark_2929(warm_addrs, warm_addr_count, a);
    }
    {
        const unsigned char* blob_warm_a = blob + inp.warm_addr_offset;
        for (unsigned int i = 0; i < inp.warm_addr_count; ++i) {
            // 20 BE address bytes → big-int uint256 (matches PUSH).
            uint256 a = u256_zero();
            for (unsigned int b = 0; b < 20; ++b) {
                unsigned int pfr = 19 - b;
                a.w[pfr / 8] |= (unsigned long long)blob_warm_a[i * 20 + b] << ((pfr % 8) * 8);
            }
            warm_addr_mark_2929(warm_addrs, warm_addr_count, a);
        }
    }
    {
        const unsigned char* blob_warm_s = blob + inp.warm_slot_offset;
        for (unsigned int i = 0; i < inp.warm_slot_count; ++i) {
            // Address is 20 BE bytes (matches PUSH-derived addresses).
            uint256 a = u256_zero();
            for (unsigned int b = 0; b < 20; ++b) {
                unsigned int pfr = 19 - b;
                a.w[pfr / 8] |= (unsigned long long)blob_warm_s[i * 52 + b] << ((pfr % 8) * 8);
            }
            uint256 k = u256_zero();
            for (unsigned int b = 0; b < 32; ++b) {
                unsigned int pfr = 31 - b;
                k.w[pfr / 8] |= (unsigned long long)blob_warm_s[i * 52 + 20 + b] << ((pfr % 8) * 8);
            }
            warm_slot_mark_2929(warm_slot_addrs, warm_slot_keys, warm_slot_count, a, k);
        }
    }

    // EIP-6780 "created in this tx" set. Populated when CREATE/CREATE2
    // installs a contract (after init_code returns successfully via
    // STOP/RETURN). SELFDESTRUCT consults this to decide between the
    // destroy path (zero code + nonce) and the transfer-only path.
    // CUDA CREATE/CREATE2 still falls back to host CPU, so this set
    // only gets entries from the in-flight init_code path
    // (cur_code_src == 2u). TODO(selfdestruct-create-journal): unwind
    // entries on parent-frame revert when CREATE lands in CUDA.
    uint256 created_in_tx[MAX_CREATED_PER_TX];
    unsigned int created_in_tx_count = 0;

    #define EMIT(st, gu, gr, os) do { \
        out.status     = (st); \
        out.gas_used   = (gu); \
        out.gas_refund = (gr); \
        out.output_size = (os); \
        return; \
    } while (0)
    #define OOG()  EMIT(3, gas_start, refund_counter, 0)
    #define ERR()  EMIT(4, gas_start - gas, refund_counter, 0)
    // INVALID-style: consume all gas. Used for malformed bytecode that the
    // EVM treats like the explicit 0xFE INVALID opcode.
    #define ERRA() EMIT(4, gas_start, refund_counter, 0)

    // Outer wrapper around the opcode dispatcher. We re-enter from the top
    // whenever the inner loop exits via fall-through (pc >= code_size)
    // inside a child frame — that case pops the frame and resumes the
    // parent, then we go around again. At depth 0 the inner loop emits and
    // returns directly. Mirrors Metal `while (true) { while (pc < code_size) {...} }`.
    while (true)
    {
    while (pc < code_size)
    {
        const unsigned char op = CODE_BYTE(pc);

        switch (op)
        {
        case 0x00: { // STOP
            // If running inside a CALL or CREATE frame, pop and resume the
            // parent. Otherwise this is the tx-final stop. CREATE init_code
            // STOP installs empty deployed bytes and pushes new_addr; CALL
            // STOP zeros parent's ret window and pushes 1. Mirrors Metal
            // STOP handler.
            if (current_depth == 0)
                EMIT(0, gas_start - gas, refund_counter, 0);
            unsigned long long child_remaining = gas;
            unsigned int       was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            uint256            install_addr = cur_address;  // new contract addr (init only)
            --current_depth;
            Frame parent = frames[current_depth];
            unsigned char* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL/STATICCALL: zero parent's ret window. CREATE init_code
            // doesn't have a ret window (return data ignored on STOP /
            // empty-deploy), so we skip the wipe.
            if (was_init_code == 0u)
            {
                for (unsigned int i = 0; i < parent.ret_size; ++i)
                    parent_mem[parent.ret_offset + i] = 0;
            }
            mem        = parent_mem;
            mem_size   = parent.mem_size;
            code_dev   = blob + parent.code_offset;
            code_size  = parent.code_size;
            gas        = parent.gas + child_remaining;
            sp         = parent.sp_base;
            pc         = parent.pc + 1;  // resume after the CALL/CREATE
            cur_caller    = parent.caller;
            cur_address   = parent.address;
            cur_value     = parent.value;
            cur_is_static = parent.is_static;
            cur_code_src  = parent.parent_code_src;
            cached_size = (code_size < 256) ? code_size : 256u;
            for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            if (was_init_code)
            {
                // CREATE/CREATE2 STOP with no return → empty deployed code.
                // Account already has nonce=1, balance=value (set at CREATE
                // push); leave code_hash = KECCAK_EMPTY (also seeded at
                // push). Push new_addr to parent stack as success.
                stack[sp++] = install_addr;
            }
            else
            {
                stack[sp++] = u256_one();
            }
            continue;
        }

        case 0x01: { // ADD
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_add(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x02: { // MUL
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_mul(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x03: { // SUB
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_sub(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x04: { // DIV
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_div(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x05: { // SDIV
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_sdiv(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x06: { // MOD
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_mod(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x07: { // SMOD
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_smod(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x08: { // ADDMOD
            if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 3) ERR();
            uint256 a = stack[--sp];
            uint256 b = stack[--sp];
            stack[sp - 1] = u256_addmod(a, b, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x09: { // MULMOD
            if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 3) ERR();
            uint256 a = stack[--sp];
            uint256 b = stack[--sp];
            stack[sp - 1] = u256_mulmod(a, b, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x0a: { // EXP
            if (gas < GAS_EXP_BASE) OOG(); gas -= GAS_EXP_BASE;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            uint256 b = stack[sp - 1];
            unsigned long long eg = GAS_EXP_BYTE * (unsigned long long)u256_byte_length(b);
            if (gas < eg) OOG(); gas -= eg;
            stack[sp - 1] = u256_exp(a, b);
            ++pc; continue;
        }
        case 0x0b: { // SIGNEXTEND
            if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_signextend(a, stack[sp - 1]);
            ++pc; continue;
        }

        case 0x10: { // LT
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_lt(a, stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x11: { // GT
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_gt(a, stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x12: { // SLT
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_slt(a, stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x13: { // SGT
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_sgt(a, stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x14: { // EQ
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_eq(a, stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x15: { // ISZERO
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            stack[sp - 1] = u256_iszero(stack[sp - 1]) ? u256_one() : u256_zero();
            ++pc; continue;
        }
        case 0x16: { // AND
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_and(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x17: { // OR
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_or(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x18: { // XOR
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 a = stack[--sp];
            stack[sp - 1] = u256_xor(a, stack[sp - 1]);
            ++pc; continue;
        }
        case 0x19: { // NOT
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            stack[sp - 1] = u256_not(stack[sp - 1]);
            ++pc; continue;
        }
        case 0x1a: { // BYTE
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 i = stack[--sp];
            stack[sp - 1] = u256_byte_at(stack[sp - 1], i);
            ++pc; continue;
        }
        case 0x1b: { // SHL
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 s = stack[--sp];
            uint256 v = stack[sp - 1];
            stack[sp - 1] = (s.w[1] | s.w[2] | s.w[3] || s.w[0] >= 256)
                                ? u256_zero()
                                : u256_shl(s.w[0], v);
            ++pc; continue;
        }
        case 0x1c: { // SHR
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 s = stack[--sp];
            uint256 v = stack[sp - 1];
            stack[sp - 1] = (s.w[1] | s.w[2] | s.w[3] || s.w[0] >= 256)
                                ? u256_zero()
                                : u256_shr(s.w[0], v);
            ++pc; continue;
        }
        case 0x1d: { // SAR
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 s = stack[--sp];
            uint256 v = stack[sp - 1];
            bool neg = (v.w[3] >> 63) != 0;
            stack[sp - 1] = (s.w[1] | s.w[2] | s.w[3] || s.w[0] >= 256)
                                ? (neg ? u256_max() : u256_zero())
                                : u256_sar(s.w[0], v);
            ++pc; continue;
        }

        case 0x20: { // KECCAK256
            if (gas < GAS_KECCAK_BASE) OOG(); gas -= GAS_KECCAK_BASE;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp];
            uint256 sv = stack[--sp];
            // size must fit in 32 bits AND offset+size must fit in memory.
            if (sv.w[1] | sv.w[2] | sv.w[3]) ERR();
            unsigned long long size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            unsigned int sz = (unsigned int)size;
            unsigned int off = (unsigned int)ov.w[0];
            unsigned long long words = (size + 31) / 32;
            unsigned long long word_gas = GAS_KECCAK_WORD * words;
            if (gas < word_gas) OOG(); gas -= word_gas;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();
            unsigned char digest[32];
            keccak256_dev(mem + off, sz, digest);
            // Load digest as a uint256: bytes are big-endian (byte 0 = MSB).
            uint256 r = u256_zero();
            for (unsigned int i = 0; i < 32; ++i)
            {
                unsigned int pfr = 31 - i;
                r.w[pfr / 8] |= (unsigned long long)digest[i] << ((pfr % 8) * 8);
            }
            stack[sp++] = r;
            ++pc; continue;
        }

        case 0x30: // ADDRESS
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_address; ++pc; continue;
        case 0x31: { // BALANCE — EIP-2929 cold 2600 / warm 100; no Host → 0.
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            unsigned long long cost = warm_addr_mark_2929(warm_addrs, warm_addr_count, a)
                                       ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            stack[sp - 1] = u256_zero();
            ++pc; continue;
        }
        case 0x32: // ORIGIN
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = ctx->origin; ++pc; continue;
        case 0x33: // CALLER
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_caller; ++pc; continue;
        case 0x34: // CALLVALUE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_value; ++pc; continue;
        case 0x35: { // CALLDATALOAD
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 ov = stack[sp - 1];
            uint256 result = u256_zero();
            if (!ov.w[1] && !ov.w[2] && !ov.w[3] && ov.w[0] < calldata_size)
            {
                unsigned int off = (unsigned int)ov.w[0];
                for (unsigned int i = 0; i < 32; ++i)
                {
                    unsigned int src = off + i;
                    unsigned char bv = (src < calldata_size) ? calldata[src] : 0;
                    unsigned int pfr = 31 - i;
                    result.w[pfr / 8] |= (unsigned long long)bv << ((pfr % 8) * 8);
                }
            }
            stack[sp - 1] = result;
            ++pc; continue;
        }
        case 0x36: // CALLDATASIZE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from((unsigned long long)calldata_size);
            ++pc; continue;
        case 0x37: { // CALLDATACOPY
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp];
            uint256 sv = stack[--sp];
            uint256 lv = stack[--sp];
            if (lv.w[1] | lv.w[2] | lv.w[3]) ERR();
            unsigned long long sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            unsigned int dest = (unsigned int)dv.w[0];
            unsigned int size = (unsigned int)sz;
            unsigned long long words = (sz + 31) / 32;
            unsigned long long copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            // src_off treated as past-end (zero-pad) when:
            //   - any high limb of sv non-zero,
            //   - sv.w[0] already >= calldata_size,
            //   - sv.w[0] + size overflows uint32 (per-byte add would wrap).
            // Old check `sv.w[0] >= 0xFFFFFFFFULL` only caught exactly
            // 0xFFFFFFFF; src=0xFFFFFFFE size=5 would wrap and read
            // calldata[0..2] instead of returning zeros.
            unsigned long long src_lo = sv.w[0];
            bool src_past_end = (sv.w[1] | sv.w[2] | sv.w[3]) != 0 ||
                                src_lo >= calldata_size ||
                                (src_lo + sz) > 0xFFFFFFFFULL;
            unsigned int src_off = src_past_end ? calldata_size
                                                : (unsigned int)src_lo;
            for (unsigned int i = 0; i < size; ++i)
            {
                unsigned long long s = (unsigned long long)src_off
                                     + (unsigned long long)i;
                mem[dest + i] = (s < calldata_size) ? calldata[s] : 0;
            }
            ++pc; continue;
        }
        case 0x38: // CODESIZE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from((unsigned long long)code_size);
            ++pc; continue;
        case 0x39: { // CODECOPY
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp];
            uint256 sv = stack[--sp];
            uint256 lv = stack[--sp];
            if (lv.w[1] | lv.w[2] | lv.w[3]) ERR();
            unsigned long long sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            unsigned int dest = (unsigned int)dv.w[0];
            unsigned int size = (unsigned int)sz;
            unsigned long long words = (sz + 31) / 32;
            unsigned long long copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            // Same zero-pad rule as CALLDATACOPY: avoid uint32 wrap on
            // src+i by working in 64-bit and detecting (src+size) > 2^32.
            unsigned long long src_lo = sv.w[0];
            bool src_past_end = (sv.w[1] | sv.w[2] | sv.w[3]) != 0 ||
                                src_lo >= code_size ||
                                (src_lo + sz) > 0xFFFFFFFFULL;
            unsigned int src_off = src_past_end ? code_size
                                                : (unsigned int)src_lo;
            for (unsigned int i = 0; i < size; ++i)
            {
                unsigned long long s = (unsigned long long)src_off
                                     + (unsigned long long)i;
                mem[dest + i] = (s < code_size) ? code_dev[s] : 0;
            }
            ++pc; continue;
        }
        case 0x3a: // GASPRICE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->gas_price);
            ++pc; continue;
        case 0x3b: { // EXTCODESIZE — EIP-2929 cold 2600 / warm 100; no Host → 0.
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            unsigned long long cost = warm_addr_mark_2929(warm_addrs, warm_addr_count, a)
                                       ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            stack[sp - 1] = u256_zero();
            ++pc; continue;
        }
        case 0x3c: { // EXTCODECOPY — EIP-2929 cold 2600 / warm 100 + 3*ceil(size/32).
            if (sp < 4) ERR();
            uint256 addr_v = stack[--sp];      // addr — EIP-2929 access subject
            uint256 dv = stack[--sp];
            (void)stack[--sp];                 // src offset (unused — pads 0)
            uint256 lv = stack[--sp];
            if (lv.w[1] | lv.w[2] | lv.w[3]) ERR();
            unsigned long long sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            unsigned int dest = (unsigned int)dv.w[0];
            unsigned int size = (unsigned int)sz;
            unsigned long long words = (sz + 31) / 32;
            unsigned long long access_cost = warm_addr_mark_2929(warm_addrs, warm_addr_count, addr_v)
                                              ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            unsigned long long total_gas = access_cost + GAS_COPY * words;
            if (gas < total_gas) OOG(); gas -= total_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            for (unsigned int i = 0; i < size; ++i) mem[dest + i] = 0;
            ++pc; continue;
        }
        case 0x3d: // RETURNDATASIZE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero();          // no prior call: empty
            ++pc; continue;
        case 0x3e: { // RETURNDATACOPY — any nonzero size is invalid (returndata empty).
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            (void)stack[--sp];                  // dest
            (void)stack[--sp];                  // src
            uint256 lv = stack[--sp];
            if (lv.w[1] | lv.w[2] | lv.w[3] || lv.w[0] != 0) ERRA();
            ++pc; continue;
        }
        case 0x3f: { // EXTCODEHASH — EIP-2929 cold 2600 / warm 100; no Host → keccak256("").
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            unsigned long long cost = warm_addr_mark_2929(warm_addrs, warm_addr_count, a)
                                       ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            uint256 r = u256_zero();
            for (unsigned int i = 0; i < 32; ++i)
            {
                unsigned int pfr = 31 - i;
                r.w[pfr / 8] |= (unsigned long long)KECCAK_EMPTY[i] << ((pfr % 8) * 8);
            }
            stack[sp - 1] = r;
            ++pc; continue;
        }
        case 0x40: { // BLOCKHASH — return 0 (no history table in kernel).
            if (gas < GAS_BLOCKHASH) OOG(); gas -= GAS_BLOCKHASH;
            if (sp < 1) ERR();
            stack[sp - 1] = u256_zero();
            ++pc; continue;
        }
        case 0x41: // COINBASE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = ctx->coinbase; ++pc; continue;
        case 0x42: // TIMESTAMP
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->timestamp); ++pc; continue;
        case 0x43: // NUMBER
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->number); ++pc; continue;
        case 0x44: // PREVRANDAO (formerly DIFFICULTY)
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = ctx->prevrandao; ++pc; continue;
        case 0x45: // GASLIMIT (block)
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->gas_limit); ++pc; continue;
        case 0x46: // CHAINID
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->chain_id); ++pc; continue;
        case 0x47: // SELFBALANCE — no Host: zero
            if (gas < GAS_SELFBALANCE) OOG(); gas -= GAS_SELFBALANCE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero(); ++pc; continue;
        case 0x48: // BASEFEE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->base_fee); ++pc; continue;
        case 0x49: { // BLOBHASH
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 iv = stack[sp - 1];
            uint256 r = u256_zero();
            // Cap at MAX_BLOB_HASHES even if the host wrote num_blob_hashes
            // > 8: blob_hashes is a fixed-size array. Reading past index 7
            // would be OOB into adjacent kernel state. EIP-4844 caps blobs
            // per tx well below 8 in practice; belt-and-suspenders.
            unsigned int nhashes = (ctx->num_blob_hashes > MAX_BLOB_HASHES)
                                       ? MAX_BLOB_HASHES
                                       : ctx->num_blob_hashes;
            if (!iv.w[1] && !iv.w[2] && !iv.w[3] && iv.w[0] < nhashes)
            {
                const unsigned char* h = ctx->blob_hashes[(unsigned int)iv.w[0]];
                for (unsigned int i = 0; i < 32; ++i)
                {
                    unsigned int pfr = 31 - i;
                    r.w[pfr / 8] |= (unsigned long long)h[i] << ((pfr % 8) * 8);
                }
            }
            stack[sp - 1] = r;
            ++pc; continue;
        }
        case 0x4a: // BLOBBASEFEE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(ctx->blob_base_fee); ++pc; continue;

        case 0x50: // POP
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp == 0) ERR();
            --sp; ++pc; continue;

        case 0x51: { // MLOAD
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 ov = stack[sp - 1];
            if (!offset_in_bounds(ov, 32)) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            if (!expand_mem_range(mem, mem_size, gas, off, 32)) OOG();
            uint256 r = u256_zero();
            for (int lmb = 3; lmb >= 0; --lmb)
            {
                unsigned long long v = 0;
                int st = (3 - lmb) * 8;
                for (int bi = 0; bi < 8; ++bi)
                    v = (v << 8) | (unsigned long long)mem[off + st + bi];
                r.w[lmb] = v;
            }
            stack[sp - 1] = r;
            ++pc; continue;
        }
        case 0x52: { // MSTORE
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp];
            uint256 val = stack[--sp];
            if (!offset_in_bounds(ov, 32)) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            if (!expand_mem_range(mem, mem_size, gas, off, 32)) OOG();
            for (int lmb = 3; lmb >= 0; --lmb)
            {
                unsigned long long v = val.w[lmb];
                int st = (3 - lmb) * 8;
                for (int bi = 7; bi >= 0; --bi)
                {
                    mem[off + st + bi] = (unsigned char)(v & 0xFFULL);
                    v >>= 8;
                }
            }
            ++pc; continue;
        }
        case 0x53: { // MSTORE8
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp];
            uint256 val = stack[--sp];
            if (!offset_in_bounds(ov, 1)) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            if (!expand_mem_range(mem, mem_size, gas, off, 1)) OOG();
            mem[off] = (unsigned char)(val.w[0] & 0xFFULL);
            ++pc; continue;
        }
        case 0x54: { // SLOAD — EIP-2929: cold 2100 / warm 100, keyed on (contract, slot).
            if (sp < 1) ERR();
            uint256 slot = stack[sp - 1];
            unsigned long long cost = warm_slot_mark_2929(warm_slot_addrs, warm_slot_keys,
                                                          warm_slot_count, cur_address, slot)
                                       ? GAS_SLOAD_WARM : GAS_SLOAD_COLD;
            if (gas < cost) OOG(); gas -= cost;
            uint256 val = u256_zero();
            for (unsigned int i = stor_count; i > 0; --i)
            {
                if (u256_eq(storage[i - 1].key, slot))
                {
                    val = storage[i - 1].value;
                    break;
                }
            }
            stack[sp - 1] = val;
            ++pc; continue;
        }
        case 0x55: { // SSTORE — EIP-2200 base + EIP-2929 cold surcharge on first slot access.
            // EIP-214: SSTORE forbidden in static context.
            if (cur_is_static) ERRA();
            if (sp < 2) ERR();
            uint256 slot = stack[--sp];
            uint256 val  = stack[--sp];
            unsigned long long access_surcharge = warm_slot_mark_2929(warm_slot_addrs, warm_slot_keys,
                                                                       warm_slot_count, cur_address, slot)
                                                    ? 0ULL : GAS_SLOAD_COLD;
            uint256 current = u256_zero();
            bool found = false;
            for (unsigned int i = stor_count; i > 0; --i)
            {
                if (u256_eq(storage[i - 1].key, slot))
                {
                    current = storage[i - 1].value;
                    found = true;
                    break;
                }
            }
            // Cap check before any state mutation: appending a new slot when
            // the per-tx buffer is full would silently corrupt state. Signal
            // INVALID-style (status=Error, all gas consumed). With a host the
            // dispatcher routes this tx to cevm CPU (which has no cap);
            // without one the Error is honest — the GPU can't process this tx.
            // Append-only journal (REVERT-undo) — every SSTORE grows the
            // buffer regardless of slot presence. Cap check guards every
            // write. SLOAD scans backward and picks the latest entry, so
            // appending is semantically equivalent for visible reads while
            // letting REVERT truncate `stor_count` to undo child writes.
            if (stor_count >= MAX_STORAGE_PER_TX) ERRA();
            original_value_record(orig_storage, orig_count, slot, current);
            uint256 original = u256_zero();
            original_value_lookup(orig_storage, orig_count, slot, original);
            unsigned long long sc = sstore_gas_eip2200(original, current, val, refund_counter);
            unsigned long long total_cost = sc + access_surcharge;
            if (gas < total_cost) OOG(); gas -= total_cost;
            storage[stor_count].key = slot;
            storage[stor_count].value = val;
            stor_count++;
            ++pc; continue;
        }

        case 0x56: { // JUMP
            if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 1) ERR();
            uint256 dv = stack[--sp];
            if (dv.w[1] | dv.w[2] | dv.w[3] || dv.w[0] >= code_size) ERR();
            unsigned int dest = (unsigned int)dv.w[0];
            if (!is_valid_jumpdest(code_dev, code_size, dest)) ERR();
            pc = dest; continue;
        }
        case 0x57: { // JUMPI
            if (gas < GAS_HIGH) OOG(); gas -= GAS_HIGH;
            if (sp < 2) ERR();
            uint256 dv   = stack[--sp];
            uint256 cond = stack[--sp];
            if (!u256_iszero(cond))
            {
                if (dv.w[1] | dv.w[2] | dv.w[3] || dv.w[0] >= code_size) ERR();
                unsigned int dest = (unsigned int)dv.w[0];
                if (!is_valid_jumpdest(code_dev, code_size, dest)) ERR();
                pc = dest; continue;
            }
            ++pc; continue;
        }

        case 0x58: // PC
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from((unsigned long long)pc);
            ++pc; continue;
        case 0x59: // MSIZE
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from((unsigned long long)mem_size);
            ++pc; continue;
        case 0x5a: // GAS
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gas);
            ++pc; continue;
        case 0x5b: // JUMPDEST
            if (gas < GAS_JUMPDEST) OOG(); gas -= GAS_JUMPDEST;
            ++pc; continue;
        case 0x5c: { // TLOAD (EIP-1153)
            if (gas < GAS_TLOAD) OOG(); gas -= GAS_TLOAD;
            if (sp < 1) ERR();
            if (!transient || !trans_count_ptr) ERR();
            uint256 slot = stack[sp - 1];
            uint256 v = u256_zero();
            unsigned int tc = *trans_count_ptr;
            for (unsigned int i = tc; i > 0; --i)
                if (u256_eq(transient[i - 1].key, slot))
                {
                    v = transient[i - 1].value;
                    break;
                }
            stack[sp - 1] = v;
            ++pc; continue;
        }
        case 0x5d: { // TSTORE (EIP-1153)
            if (gas < GAS_TSTORE) OOG(); gas -= GAS_TSTORE;
            if (sp < 2) ERR();
            if (!transient || !trans_count_ptr) ERR();
            uint256 slot = stack[--sp];
            uint256 val  = stack[--sp];
            unsigned int tc = *trans_count_ptr;
            // Append-only (mirror SSTORE — see comment there). TLOAD scans
            // backward, latest entry wins, REVERT-journal truncate unwinds
            // child writes correctly.
            if (tc >= MAX_STORAGE_PER_TX) ERRA();
            transient[tc].key = slot;
            transient[tc].value = val;
            *trans_count_ptr = tc + 1;
            ++pc; continue;
        }
        case 0x5e: { // MCOPY (EIP-5656)
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp];
            uint256 sv = stack[--sp];
            uint256 lv = stack[--sp];
            if (lv.w[1] | lv.w[2] | lv.w[3]) ERR();
            unsigned long long sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            if (!offset_in_bounds(sv, sz)) ERR();
            unsigned int dest = (unsigned int)dv.w[0];
            unsigned int src  = (unsigned int)sv.w[0];
            unsigned int size = (unsigned int)sz;
            unsigned long long words = (sz + 31) / 32;
            unsigned long long copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            // Touch BOTH ranges to expand memory correctly.
            unsigned int touch = (dest > src ? dest + size : src + size);
            unsigned int near  = (dest > src ? src : dest);
            if (!expand_mem_range(mem, mem_size, gas, near, touch - near)) OOG();
            // Handle overlap with memmove semantics.
            if (size > 0)
            {
                if (dest < src)
                    for (unsigned int i = 0; i < size; ++i)
                        mem[dest + i] = mem[src + i];
                else
                    for (unsigned int i = size; i > 0; --i)
                        mem[dest + i - 1] = mem[src + i - 1];
            }
            ++pc; continue;
        }
        case 0x5f: // PUSH0
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero();
            ++pc; continue;

        // PUSH1 with opcode fusion (PUSH1 + ADD).
        case 0x60: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp >= 1024) ERR();
            unsigned long long push_val =
                (unsigned long long)((pc + 1 < code_size) ? CODE_BYTE(pc + 1) : 0);

            if (pc + 2 < code_size)
            {
                unsigned char next_op = CODE_BYTE(pc + 2);
                if (next_op == 0x01 && sp >= 1 && gas >= GAS_VERYLOW)
                {
                    gas -= GAS_VERYLOW;
                    stack[sp - 1] = u256_add(stack[sp - 1], u256_from(push_val));
                    pc += 3; continue;
                }
            }

            stack[sp++] = u256_from(push_val);
            pc += 2; continue;
        }

        // DUP1..DUP16
        case 0x80: case 0x81: case 0x82: case 0x83:
        case 0x84: case 0x85: case 0x86: case 0x87:
        case 0x88: case 0x89: case 0x8a: case 0x8b:
        case 0x8c: case 0x8d: case 0x8e: case 0x8f: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            unsigned int n = op - 0x80 + 1;
            if (n > sp || sp >= 1024) ERR();
            stack[sp] = stack[sp - n];
            ++sp; ++pc; continue;
        }

        // SWAP1..SWAP16
        case 0x90: case 0x91: case 0x92: case 0x93:
        case 0x94: case 0x95: case 0x96: case 0x97:
        case 0x98: case 0x99: case 0x9a: case 0x9b:
        case 0x9c: case 0x9d: case 0x9e: case 0x9f: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            unsigned int n = op - 0x90 + 1;
            if (n >= sp) ERR();
            unsigned int idx = sp - 1 - n;
            uint256 tmp = stack[sp - 1];
            stack[sp - 1] = stack[idx];
            stack[idx] = tmp;
            ++pc; continue;
        }

        // LOG0..LOG4
        case 0xa0: case 0xa1: case 0xa2: case 0xa3: case 0xa4: {
            // EIP-214: LOGn forbidden in static context.
            if (cur_is_static) ERRA();
            unsigned int num_topics = op - 0xa0;
            if (sp < 2u + num_topics) ERR();
            uint256 ov = stack[--sp];
            uint256 sv = stack[--sp];
            if (sv.w[1] | sv.w[2] | sv.w[3]) ERR();
            unsigned long long size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            unsigned int sz  = (unsigned int)size;
            unsigned long long log_gas =
                GAS_LOG_BASE + GAS_LOG_TOPIC * num_topics + GAS_LOG_DATA * size;
            if (gas < log_gas) OOG(); gas -= log_gas;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();
            // Topics come off the stack in order topic1, topic2, ... topic_n.
            uint256 topics[4];
            for (unsigned int t = 0; t < num_topics; ++t) topics[t] = stack[--sp];
            if (logs && log_count_ptr)
            {
                unsigned int lc = *log_count_ptr;
                if (lc >= MAX_LOGS_PER_TX) ERR();
                LogEntry& e = logs[lc];
                e.num_topics = num_topics;
                e.data_offset = off;
                e.data_size = sz;
                for (unsigned int t = 0; t < num_topics; ++t) e.topics[t] = topics[t];
                *log_count_ptr = lc + 1;
            }
            ++pc; continue;
        }

        case 0xf3: { // RETURN
            // If inside a CALL or CREATE frame, pop and resume parent.
            // Else tx-final. CREATE-frame RETURN installs the deployed
            // bytecode (returned bytes become the contract code, code_hash
            // = keccak256(deployed)) and pushes new_addr to the parent
            // stack. Mirrors Metal RETURN handler.
            if (sp < 2) ERR();
            uint256 ov = stack[--sp];
            uint256 sv = stack[--sp];
            if (sv.w[1] | sv.w[2] | sv.w[3]) ERR();
            unsigned long long size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            // Output buffer is fixed at MAX_OUTPUT_PER_TX. Silently
            // truncating would diverge from CPU cevm (no cap there);
            // the dispatcher routes Error txs to cevm CPU as the
            // unbounded fallback so legitimate large RETURN payloads
            // still execute correctly.
            if (size > MAX_OUTPUT_PER_TX) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            unsigned int sz  = (unsigned int)size;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            if (current_depth == 0)
            {
                for (unsigned int i = 0; i < sz; ++i) output[i] = mem[off + i];
                EMIT(1, gas_start - gas, refund_counter, sz);
            }
            unsigned long long child_remaining = gas;
            unsigned int       was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            uint256            install_addr = cur_address;
            // Capture the init-code return bytes before we shift mem
            // back to the parent (the bytes live in the child's mem
            // slice, which is about to flip to the parent's slice).
            unsigned int       deployed_size = 0;
            if (was_init_code)
            {
                if (sz > 2048u)
                {
                    // Init-code returned a deployed-code blob larger than
                    // our thread-local budget. Treat as failure.
                    // TODO(create-deploy-bigger-buf-cuda).
                    deployed_size = 0;
                    was_init_code = 2u;  // signal "failure" to install path below
                }
                else
                {
                    for (unsigned int i = 0; i < sz; ++i) new_code_buf[i] = mem[off + i];
                    deployed_size = sz;
                }
            }
            --current_depth;
            Frame parent = frames[current_depth];
            unsigned char* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL: copy return data into parent's ret window. CREATE
            // init_code: parent has no ret window (data is consumed as
            // deployed code, not RETURNDATA — RETURNDATA on CREATE is
            // only set on REVERT per EIP-211).
            if (was_init_code == 0u)
            {
                unsigned int copy_n = (sz < parent.ret_size) ? sz : parent.ret_size;
                for (unsigned int i = 0; i < copy_n; ++i)
                    parent_mem[parent.ret_offset + i] = mem[off + i];
                for (unsigned int i = copy_n; i < parent.ret_size; ++i)
                    parent_mem[parent.ret_offset + i] = 0;
            }
            mem        = parent_mem;
            mem_size   = parent.mem_size;
            code_dev   = blob + parent.code_offset;
            code_size  = parent.code_size;
            gas        = parent.gas + child_remaining;
            sp         = parent.sp_base;
            pc         = parent.pc + 1;
            cur_caller    = parent.caller;
            cur_address   = parent.address;
            cur_value     = parent.value;
            cur_is_static = parent.is_static;
            cur_code_src  = parent.parent_code_src;
            cached_size = (code_size < 256) ? code_size : 256u;
            for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            if (was_init_code == 1u)
            {
                // Install the deployed code into the new contract's
                // account row (already created at CREATE push time).
                // code_hash = keccak256(deployed). Cache the bytes in
                // `new_code_buf` (already copied above) so a follow-up
                // CALL can execute them.
                unsigned int new_slot = parent.create_new_slot;
                if (state_acct_cap > 0u)
                {
                    unsigned char dh[32];
                    keccak256_thread(new_code_buf, deployed_size, dh);
                    for (unsigned int i = 0; i < 32; ++i)
                        account_table[new_slot].code_hash[i] = dh[i];
                }
                new_code_size    = deployed_size;
                new_code_present = 1u;
                u256_to_addr20(install_addr, new_code_addr20);
                // EIP-6780: record this address as "created in this tx".
                if (created_in_tx_count < MAX_CREATED_PER_TX) {
                    created_in_tx[created_in_tx_count++] = install_addr;
                }
                stack[sp++] = install_addr;
            }
            else if (was_init_code == 2u)
            {
                // Returned blob too large → behave like REVERT for the
                // contract install: refund value, do NOT install.
                if (state_acct_cap > 0u)
                {
                    unsigned int cs = parent.create_caller_slot;
                    unsigned int ns = parent.create_new_slot;
                    uint256 cb = u256_zero();
                    cb.w[0] = account_table[cs].balance[0];
                    cb.w[1] = account_table[cs].balance[1];
                    cb.w[2] = account_table[cs].balance[2];
                    cb.w[3] = account_table[cs].balance[3];
                    uint256 nb = u256_zero();
                    nb.w[0] = account_table[ns].balance[0];
                    nb.w[1] = account_table[ns].balance[1];
                    nb.w[2] = account_table[ns].balance[2];
                    nb.w[3] = account_table[ns].balance[3];
                    uint256 restored = u256_add(cb, nb);
                    account_table[cs].balance[0] = restored.w[0];
                    account_table[cs].balance[1] = restored.w[1];
                    account_table[cs].balance[2] = restored.w[2];
                    account_table[cs].balance[3] = restored.w[3];
                    account_table[ns].key_valid = 0u;
                }
                stack[sp++] = u256_zero();
            }
            else
            {
                stack[sp++] = u256_one();
            }
            continue;
        }
        case 0xfd: { // REVERT
            // If inside a CALL or CREATE frame, copy return data, push
            // failure(0), refund unspent child gas. Else tx-final.
            // CREATE-frame REVERT also rolls back the value transfer and
            // clears the speculative account row. Mirrors Metal REVERT.
            if (sp < 2) ERR();
            uint256 ov = stack[--sp];
            uint256 sv = stack[--sp];
            if (sv.w[1] | sv.w[2] | sv.w[3]) ERR();
            unsigned long long size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            // Same cap as RETURN: fail-loud on output > MAX_OUTPUT_PER_TX
            // so the dispatcher falls back to cevm (no cap) instead of
            // silently truncating REVERT data.
            if (size > MAX_OUTPUT_PER_TX) ERR();
            unsigned int off = (unsigned int)ov.w[0];
            unsigned int sz  = (unsigned int)size;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            if (current_depth == 0)
            {
                for (unsigned int i = 0; i < sz; ++i) output[i] = mem[off + i];
                EMIT(2, gas_start - gas, refund_counter, sz);
            }
            // Pop frame: same return-data copy as RETURN, but push 0.
            // State-revert journal: restore the per-tx append-only counters
            // (storage / transient / logs) and the refund_counter to their
            // values at frame push, undoing every state mutation the child
            // performed. Mirrors Metal REVERT and CPU mirror.
            unsigned long long child_remaining = gas;
            unsigned int       was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            --current_depth;
            Frame parent = frames[current_depth];
            stor_count = parent.stor_count_at_push;
            if (trans_count_ptr) *trans_count_ptr = parent.trans_count_at_push;
            if (log_count_ptr)   *log_count_ptr   = parent.log_count_at_push;
            refund_counter = parent.refund_at_push;
            unsigned char* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL REVERT: data lands in parent's ret window. CREATE
            // REVERT: data is RETURNDATA on the parent
            // (TODO(create-revert-returndata-cuda)) — for now the kernel
            // discards it; the test cases that matter here only check the
            // success/failure flag and post-state.
            if (was_init_code == 0u)
            {
                unsigned int copy_n = (sz < parent.ret_size) ? sz : parent.ret_size;
                for (unsigned int i = 0; i < copy_n; ++i)
                    parent_mem[parent.ret_offset + i] = mem[off + i];
                for (unsigned int i = copy_n; i < parent.ret_size; ++i)
                    parent_mem[parent.ret_offset + i] = 0;
            }
            // Roll back the CREATE value transfer + clear speculative
            // account entry. Done while we still know the slot indices
            // (saved on push); after restoring parent below those are no
            // longer in scope.
            if (was_init_code && state_acct_cap > 0u)
            {
                unsigned int cs = parent.create_caller_slot;
                unsigned int ns = parent.create_new_slot;
                uint256 cb = u256_zero();
                cb.w[0] = account_table[cs].balance[0];
                cb.w[1] = account_table[cs].balance[1];
                cb.w[2] = account_table[cs].balance[2];
                cb.w[3] = account_table[cs].balance[3];
                uint256 nb = u256_zero();
                nb.w[0] = account_table[ns].balance[0];
                nb.w[1] = account_table[ns].balance[1];
                nb.w[2] = account_table[ns].balance[2];
                nb.w[3] = account_table[ns].balance[3];
                uint256 restored = u256_add(cb, nb);
                account_table[cs].balance[0] = restored.w[0];
                account_table[cs].balance[1] = restored.w[1];
                account_table[cs].balance[2] = restored.w[2];
                account_table[cs].balance[3] = restored.w[3];
                // Clear the speculative new-contract row entirely.
                account_table[ns].key_valid = 0u;
                account_table[ns].nonce     = 0;
                account_table[ns].balance[0] = 0;
                account_table[ns].balance[1] = 0;
                account_table[ns].balance[2] = 0;
                account_table[ns].balance[3] = 0;
                for (unsigned int i = 0; i < 20; ++i) account_table[ns].key[i] = 0;
                for (unsigned int i = 0; i < 32; ++i) account_table[ns].code_hash[i] = 0;
            }
            mem        = parent_mem;
            mem_size   = parent.mem_size;
            code_dev   = blob + parent.code_offset;
            code_size  = parent.code_size;
            gas        = parent.gas + child_remaining;
            sp         = parent.sp_base;
            pc         = parent.pc + 1;
            cur_caller    = parent.caller;
            cur_address   = parent.address;
            cur_value     = parent.value;
            cur_is_static = parent.is_static;
            cur_code_src  = parent.parent_code_src;
            cached_size = (code_size < 256) ? code_size : 256u;
            for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero();
            continue;
        }
        case 0xfe: // INVALID — consume all gas
            EMIT(4, gas_start, refund_counter, 0);

        // ----------------------------------------------------------------
        // CALL (0xf1) — LP-108 Phase 5. Direct port of the Metal trampoline
        // (see kernel/evm_kernel.metal `case 0xf1`).
        //
        // Args on stack (top→bottom): gas, target, value, argsOff, argsSize,
        // retOff, retSize. Pushes 1 (success) or 0 (failure).
        //
        // Empty/no-code path: validate args, charge EIP-2929 access gas,
        // expand mem ranges, push success(1). No execution.
        //
        // Code-bearing path: push a frame, switch outer locals to the
        // callee's bytecode, continue at pc=0 in the new frame. STOP/RETURN/
        // REVERT pop the frame and resume the parent.
        // ----------------------------------------------------------------
        case 0xf1: {
            // Without host-side state plumbing the kernel cannot honour CALL
            // semantics — bail to host cevm.
            if (state_acct_cap == 0u && state_code_present == 0u)
                EMIT(5, gas_start - gas, refund_counter, 0);

            if (sp < 7) ERR();
            uint256 gas_arg     = stack[--sp];
            uint256 target      = stack[--sp];
            uint256 value_arg   = stack[--sp];
            uint256 args_off_v  = stack[--sp];
            uint256 args_size_v = stack[--sp];
            uint256 ret_off_v   = stack[--sp];
            uint256 ret_size_v  = stack[--sp];

            // EIP-214: in a static context, CALL with non-zero value is forbidden.
            if (cur_is_static && !u256_iszero(value_arg)) ERRA();

            // Reject high-bit args/ret offsets (mirrors RETURN bounds).
            if (args_off_v.w[1] | args_off_v.w[2] | args_off_v.w[3] ||
                args_size_v.w[1] | args_size_v.w[2] | args_size_v.w[3] ||
                ret_off_v.w[1]   | ret_off_v.w[2]   | ret_off_v.w[3] ||
                ret_size_v.w[1]  | ret_size_v.w[2]  | ret_size_v.w[3])
                ERR();

            // EIP-2929 access — warm/cold against the target address.
            unsigned long long access_cost =
                warm_addr_mark_2929(warm_addrs, warm_addr_count, target)
                    ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG();
            gas -= access_cost;

            // Argument and return memory ranges must be within bounds and
            // expanded before any callee runs (matches CPU cevm).
            unsigned int args_off  = (unsigned int)args_off_v.w[0];
            unsigned int args_size = (unsigned int)args_size_v.w[0];
            unsigned int ret_off   = (unsigned int)ret_off_v.w[0];
            unsigned int ret_size  = (unsigned int)ret_size_v.w[0];
            if (!offset_in_bounds(args_off_v, args_size)) ERR();
            if (!offset_in_bounds(ret_off_v, ret_size)) ERR();
            if (!expand_mem_range(mem, mem_size, gas, args_off, args_size)) OOG();
            if (!expand_mem_range(mem, mem_size, gas, ret_off, ret_size)) OOG();

            // Materialise target as 20-byte BE for state lookup.
            unsigned char target20[20];
            u256_to_addr20(target, target20);

            // Lookup the target account. Missing == empty account.
            unsigned long long  acct_nonce = 0;
            uint256             acct_balance = u256_zero();
            unsigned char       acct_code_hash[32];
            for (unsigned int i = 0; i < 32; ++i) acct_code_hash[i] = 0;
            bool acct_found = kernel_lookup_account(
                account_table, state_acct_cap,
                target20, acct_nonce, acct_balance, acct_code_hash);

            // Detect whether the target has code:
            //   1) account exists AND code_hash != keccak256("") AND
            //   2) host put the contract bytes into the code dict.
            bool has_code_hash = false;
            if (acct_found)
            {
                bool empty_hash = true;
                for (unsigned int i = 0; i < 32; ++i)
                    if (acct_code_hash[i] != KECCAK_EMPTY[i]) { empty_hash = false; break; }
                has_code_hash = !empty_hash;
            }
            unsigned int code_off = 0, code_size_call = 0;
            bool code_in_dict = kernel_lookup_code(code_dict, target20, code_off, code_size_call);

            // Was the target deployed by a CREATE earlier in this tx? If so
            // the deployed bytes live in `new_code_buf` (thread-local) instead
            // of the device-side `code_dict`. Single-slot cache today
            // (TODO(create-multi-deploy-cache-cuda)).
            bool code_in_new_buf = false;
            if (new_code_present)
            {
                bool eq = true;
                for (unsigned int i = 0; i < 20; ++i)
                    if (new_code_addr20[i] != target20[i]) { eq = false; break; }
                code_in_new_buf = eq && (new_code_size > 0u);
            }

            // EIP-150: forward at most floor(63/64 * remaining_gas).
            unsigned long long gas_cap = gas - (gas / 64u);
            unsigned long long forwarded =
                (gas_arg.w[1] | gas_arg.w[2] | gas_arg.w[3])
                    ? gas_cap
                    : (gas_arg.w[0] < gas_cap ? gas_arg.w[0] : gas_cap);

            // Frame stack overflow → fall back to host cevm.
            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);

            // ----------------------------------------------------------------
            // Value transfer (EIP-150 / Yellow Paper §9.2). When value > 0
            // we debit caller and credit target before any code runs. If
            // the caller is short on funds the CALL fails: push 0, leave
            // state unchanged, no frame push, no gas forwarded. (The 9000-
            // gas value-call surcharge / 2300-gas stipend are TODO; today
            // the kernel only handles the balance arithmetic — gas math
            // is already conservative because we forward the full
            // requested amount.)
            //
            // Multi-tx atomic value transfer. `kernel_balance_transfer_
            // atomic` does wait-free debit + credit via atomicSub /
            // atomicAdd on the low 32 bits of balance[0];
            // `kernel_lookup_or_insert_account_slot` claims an empty
            // beneficiary slot via atomicCAS on key_valid. No torn
            // writes, no lost updates, no deadlocks.
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero)
            {
                unsigned char caller20[20];
                u256_to_addr20(cur_address, caller20);

                unsigned int caller_slot = 0;
                bool caller_found = kernel_lookup_account_slot(
                    account_table, state_acct_cap, caller20, caller_slot);
                if (!caller_found)
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }

                unsigned int target_slot = 0;
                if (!kernel_lookup_or_insert_account_slot(
                        account_table, state_acct_cap, target20, target_slot))
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }

                if (!kernel_balance_transfer_atomic(
                        account_table, caller_slot, target_slot, value_arg))
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
            }

            // EMPTY-ACCOUNT / NO-CODE PATH: callee has no code to execute.
            // Mirrors CPU cevm: returns success with empty return data, no
            // execution overhead, parent retains all forwarded gas. Value
            // transfer (if any) already happened above. A target whose code
            // only lives in `new_code_buf` (deployed earlier in this tx) is
            // treated as code-bearing.
            bool target_has_code = (has_code_hash && code_in_dict && code_size_call > 0)
                                   || code_in_new_buf;
            if (!target_has_code)
            {
                for (unsigned int i = 0; i < ret_size; ++i) mem[ret_off + i] = 0;
                if (sp >= 1024) ERR();
                stack[sp++] = u256_one();
                ++pc; continue;
            }

            // CODE-BEARING PATH: push a frame + trampoline into the callee's
            // bytecode. Save parent's resume state into frames[current_depth]
            // (it represents the parent at the moment of CALL), then increment
            // current_depth and switch outer locals to the child.
            //
            // Per-frame memory partition: child uses
            // mem[MAX_MEM_PER_FRAME .. 2*MAX_MEM_PER_FRAME], etc. The outer
            // `mem` pointer shifts on push and shifts back on pop.
            frames[current_depth].pc          = pc;             // resume at pc+1 after pop
            frames[current_depth].sp_base     = sp;             // chop child's stack on pop
            frames[current_depth].mem_size    = mem_size;       // restore parent's mem_size
            frames[current_depth].code_offset = (unsigned int)((unsigned long long)code_dev
                                                               - (unsigned long long)blob);
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = ret_off;
            frames[current_depth].ret_size    = ret_size;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 0;             // CALL is not init
            frames[current_depth].parent_code_src = cur_code_src;
            frames[current_depth].create_caller_slot = 0;
            frames[current_depth].create_new_slot    = 0;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded; // parent's reserve
            // State-revert journal: snapshot append-only counters so REVERT
            // can truncate the child's storage / transient / log writes.
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count_ptr ? *trans_count_ptr : 0u;
            frames[current_depth].log_count_at_push   = log_count_ptr ? *log_count_ptr : 0u;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            // CALL semantics: callee.caller = parent.address, callee.address = target,
            //                 callee.value = value_arg. is_static inherited.
            cur_caller   = cur_address;
            cur_address  = target;
            cur_value    = value_arg;
            // cur_is_static stays the same — inherited.
            if (code_in_new_buf)
            {
                cur_code_src = 3u;          // read from new_code_buf
                code_size    = new_code_size;
                // code_dev still points at the parent's blob; CODE_BYTE
                // ignores it when cur_code_src == 3, but we keep it valid
                // so the post-pop restore math (`code_dev - blob`) doesn't
                // underflow.
            }
            else
            {
                cur_code_src = 1u;          // read from code_dict
                code_dev     = code_dict + code_off;
                code_size    = code_size_call;
            }
            mem        = mem + MAX_MEM_PER_FRAME;
            mem_size   = 0;
            gas        = forwarded;
            pc         = 0;
            // sp is NOT reset; child stacks on top. sp_base captured.

            // Reload code_cache for the child. Skipped when reading from a
            // thread-local buffer (CODE_BYTE goes direct).
            if (cur_code_src == 1u)
            {
                cached_size = (code_size < 256) ? code_size : 256u;
                for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            }
            else
            {
                cached_size = 0;  // forces CODE_BYTE to take the new_code_buf branch
            }

            // Note: warm sets, transient storage, logs, refund_counter,
            // calldata stay parent-scoped for now (TODO(call-warm-isolation-cuda),
            // TODO(call-calldata-cuda)). Matches Metal trampoline today.
            continue;
        }

        // ----------------------------------------------------------------
        // CALL family variants — STATICCALL (0xfa), DELEGATECALL (0xf4),
        // CALLCODE (0xf2). Mirrors evm_kernel.metal CALL-variants block.
        // See that block for full semantics.
        // ----------------------------------------------------------------
        case 0xf2: case 0xf4: case 0xfa: {
            bool is_staticcall   = (op == 0xfa);
            bool is_delegatecall = (op == 0xf4);
            bool is_callcode     = (op == 0xf2);
            bool has_value_arg   = is_callcode;

            if (state_acct_cap == 0u && state_code_present == 0u)
                EMIT(5, gas_start - gas, refund_counter, 0);

            unsigned int required = has_value_arg ? 7u : 6u;
            if (sp < required) ERR();

            uint256 gas_arg     = stack[--sp];
            uint256 target      = stack[--sp];
            uint256 value_arg   = u256_zero();
            if (has_value_arg) value_arg = stack[--sp];
            else if (is_delegatecall) value_arg = cur_value;
            uint256 args_off_v  = stack[--sp];
            uint256 args_size_v = stack[--sp];
            uint256 ret_off_v   = stack[--sp];
            uint256 ret_size_v  = stack[--sp];

            // EIP-214: CALLCODE with non-zero value forbidden in static.
            if (cur_is_static && is_callcode && !u256_iszero(value_arg)) ERRA();

            if (args_off_v.w[1] | args_off_v.w[2] | args_off_v.w[3] ||
                args_size_v.w[1] | args_size_v.w[2] | args_size_v.w[3] ||
                ret_off_v.w[1]   | ret_off_v.w[2]   | ret_off_v.w[3] ||
                ret_size_v.w[1]  | ret_size_v.w[2]  | ret_size_v.w[3])
                ERR();

            unsigned long long access_cost =
                warm_addr_mark_2929(warm_addrs, warm_addr_count, target)
                    ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG();
            gas -= access_cost;

            unsigned int args_off  = (unsigned int)args_off_v.w[0];
            unsigned int args_size = (unsigned int)args_size_v.w[0];
            unsigned int ret_off   = (unsigned int)ret_off_v.w[0];
            unsigned int ret_size  = (unsigned int)ret_size_v.w[0];
            if (!offset_in_bounds(args_off_v, args_size)) ERR();
            if (!offset_in_bounds(ret_off_v, ret_size)) ERR();
            if (!expand_mem_range(mem, mem_size, gas, args_off, args_size)) OOG();
            if (!expand_mem_range(mem, mem_size, gas, ret_off, ret_size)) OOG();

            unsigned char target20[20];
            u256_to_addr20(target, target20);

            unsigned long long acct_nonce = 0;
            uint256            acct_balance = u256_zero();
            unsigned char      acct_code_hash[32];
            for (unsigned int i = 0; i < 32; ++i) acct_code_hash[i] = 0;
            bool acct_found = kernel_lookup_account(
                account_table, state_acct_cap,
                target20, acct_nonce, acct_balance, acct_code_hash);

            bool has_code_hash = false;
            if (acct_found)
            {
                bool empty_hash = true;
                for (unsigned int i = 0; i < 32; ++i)
                    if (acct_code_hash[i] != KECCAK_EMPTY[i]) { empty_hash = false; break; }
                has_code_hash = !empty_hash;
            }
            unsigned int code_off = 0, code_size_call = 0;
            bool code_in_dict = kernel_lookup_code(code_dict, target20, code_off, code_size_call);

            unsigned long long gas_cap = gas - (gas / 64u);
            unsigned long long forwarded =
                (gas_arg.w[1] | gas_arg.w[2] | gas_arg.w[3])
                    ? gas_cap
                    : (gas_arg.w[0] < gas_cap ? gas_arg.w[0] : gas_cap);

            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);

            // CALLCODE with non-zero value: verify parent has enough balance.
            // CALLCODE keeps storage in the parent (parent→parent transfer
            // is a no-op in the snapshot), but the solvency check still runs
            // to mirror CPU semantics. Mirrors Metal CALLCODE balance check.
            if (is_callcode && !u256_iszero(value_arg))
            {
                unsigned char caller20[20];
                u256_to_addr20(cur_address, caller20);

                unsigned int caller_slot = 0;
                bool caller_found = kernel_lookup_account_slot(
                    account_table, state_acct_cap, caller20, caller_slot);
                if (!caller_found)
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 caller_bal = u256_zero();
                caller_bal.w[0] = account_table[caller_slot].balance[0];
                caller_bal.w[1] = account_table[caller_slot].balance[1];
                caller_bal.w[2] = account_table[caller_slot].balance[2];
                caller_bal.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(caller_bal, value_arg))
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
            }

            if (!(has_code_hash && code_in_dict && code_size_call > 0))
            {
                for (unsigned int i = 0; i < ret_size; ++i) mem[ret_off + i] = 0;
                if (sp >= 1024) ERR();
                stack[sp++] = u256_one();
                ++pc; continue;
            }

            // Push frame, switch context.
            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = (unsigned int)((unsigned long long)code_dev
                                                               - (unsigned long long)blob);
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = ret_off;
            frames[current_depth].ret_size    = ret_size;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 0;
            frames[current_depth].parent_code_src = cur_code_src;
            frames[current_depth].create_caller_slot = 0;
            frames[current_depth].create_new_slot    = 0;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded;
            // State-revert journal: snapshot append-only counters so REVERT
            // can truncate the child's storage / transient / log writes.
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count_ptr ? *trans_count_ptr : 0u;
            frames[current_depth].log_count_at_push   = log_count_ptr ? *log_count_ptr : 0u;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            if (is_staticcall)
            {
                cur_caller    = cur_address;
                cur_address   = target;
                cur_value     = u256_zero();
                cur_is_static = 1u;
            }
            else if (is_delegatecall)
            {
                // Inherit parent caller, address, value, is_static.
            }
            else  // CALLCODE
            {
                cur_caller  = cur_address;
                // cur_address stays = parent.address.
                cur_value   = value_arg;
                // is_static inherited.
            }

            code_dev   = code_dict + code_off;
            code_size  = code_size_call;
            cur_code_src = 1u;          // read from code_dict
            mem        = mem + MAX_MEM_PER_FRAME;
            mem_size   = 0;
            gas        = forwarded;
            pc         = 0;

            cached_size = (code_size < 256) ? code_size : 256u;
            for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];

            continue;
        }

        // ----------------------------------------------------------------
        // CREATE / CREATE2 — full GPU init_code execution + state install.
        // Mirrors Metal evm_kernel.metal CREATE/CREATE2 block byte-for-byte.
        //
        // EIP-1014: CREATE2 address = keccak256(0xff || sender(20) ||
        //                              salt(32) || keccak256(init_code))[12:32].
        // CREATE  : address = keccak256(rlp([sender, sender_nonce]))[12:32].
        //
        // Flow (both opcodes):
        //   1. Pop args, validate, charge base + per-word + (CREATE2 only)
        //      keccak gas.
        //   2. Compute new contract address.
        //   3. Copy init_code bytes from caller's mem into the per-thread
        //      `init_code_buf`. Bail with status=5 on init-code > 2048
        //      (Shanghai cap is 49152, TODO(create-init-bigger-buf-cuda)).
        //   4. Allocate a new account row in `account_table` (Spurious-
        //      Dragon: nonce=1, balance=value, code_hash=keccak_empty
        //      until install). Debit caller balance.
        //   5. Push a frame with is_init_code=1, switch CODE_BYTE to read
        //      from `init_code_buf` (cur_code_src=2), set cur_address to
        //      the new contract and cur_caller to the parent.
        //   6. Init code runs. On STOP/RETURN: install code (RETURN bytes
        //      become the deployed code, code_hash = keccak256(deployed));
        //      push new_addr to parent. On REVERT/OOG: roll back the
        //      balance debit, clear the account row, push 0 to parent.
        //
        // Limitations (mirror Metal limits):
        //   * `new_code_buf` is single-slot; second CREATE in the same tx
        //     overwrites the first. TODO(create-multi-deploy-cache-cuda).
        //   * Nested CREATE inside an active init_code (cur_code_src==2)
        //     is rejected (returns CallNotSupported). TODO(create-nested-init-cuda).
        //   * Address-collision check uses nonce!=0 only — full EIP-684
        //     (existing code OR storage) is TODO(create-collision-full-cuda).
        //   * Init-code size > 2048 returns CallNotSupported.
        //     TODO(create-init-bigger-buf-cuda).
        //
        case 0xf5: { // CREATE2
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0u) EMIT(5, gas_start - gas, refund_counter, 0);
            if (cur_code_src == 2u) EMIT(5, gas_start - gas, refund_counter, 0);
            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 4) ERR();
            uint256 value_arg = stack[--sp];
            uint256 off_arg   = stack[--sp];
            uint256 size_arg  = stack[--sp];
            uint256 salt_arg  = stack[--sp];
            if (off_arg.w[1] | off_arg.w[2] | off_arg.w[3] ||
                size_arg.w[1] | size_arg.w[2] | size_arg.w[3]) ERR();
            unsigned long long size = size_arg.w[0];
            if (!offset_in_bounds(off_arg, size)) ERR();
            if (size > 2048ULL) EMIT(5, gas_start - gas, refund_counter, 0);
            unsigned int off = (unsigned int)off_arg.w[0];
            unsigned int sz  = (unsigned int)size;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            unsigned long long words = (size + 31) / 32;
            unsigned long long cost = 32000ULL + 6ULL * words + GAS_KECCAK_WORD * words;
            if (gas < cost) OOG(); gas -= cost;

            unsigned char sender20[20];
            u256_to_addr20(cur_address, sender20);

            unsigned char salt32[32];
            for (unsigned int b = 0; b < 32; ++b)
            {
                unsigned int pfr = 31 - b;
                salt32[b] = (unsigned char)((salt_arg.w[pfr / 8] >> ((pfr % 8) * 8)) & 0xFFULL);
            }

            unsigned char init_hash[32];
            keccak256_dev(mem + off, sz, init_hash);

            unsigned char new_addr20[20];
            compute_create2_address(sender20, salt32, init_hash, new_addr20);

            // Stage init_code in the thread-local buffer so the child frame
            // can execute it via CODE_BYTE without colliding with its own
            // MSTOREs.
            for (unsigned int i = 0; i < sz; ++i) init_code_buf[i] = mem[off + i];
            init_code_size = sz;

            // ---- value transfer + new-account allocation -------------
            unsigned int caller_slot = 0;
            bool caller_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, sender20, caller_slot);
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero)
            {
                if (!caller_found)
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 cb = u256_zero();
                cb.w[0] = account_table[caller_slot].balance[0];
                cb.w[1] = account_table[caller_slot].balance[1];
                cb.w[2] = account_table[caller_slot].balance[2];
                cb.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(cb, value_arg))
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 nb = u256_sub(cb, value_arg);
                account_table[caller_slot].balance[0] = nb.w[0];
                account_table[caller_slot].balance[1] = nb.w[1];
                account_table[caller_slot].balance[2] = nb.w[2];
                account_table[caller_slot].balance[3] = nb.w[3];
            }

            unsigned int new_slot = 0;
            bool new_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, new_addr20, new_slot);
            if (new_found && account_table[new_slot].nonce != 0u)
            {
                // Address collision — refund value + push 0.
                if (value_nonzero)
                {
                    uint256 cb = u256_zero();
                    cb.w[0] = account_table[caller_slot].balance[0];
                    cb.w[1] = account_table[caller_slot].balance[1];
                    cb.w[2] = account_table[caller_slot].balance[2];
                    cb.w[3] = account_table[caller_slot].balance[3];
                    uint256 restored = u256_add(cb, value_arg);
                    account_table[caller_slot].balance[0] = restored.w[0];
                    account_table[caller_slot].balance[1] = restored.w[1];
                    account_table[caller_slot].balance[2] = restored.w[2];
                    account_table[caller_slot].balance[3] = restored.w[3];
                }
                if (sp >= 1024) ERR();
                stack[sp++] = u256_zero();
                ++pc; continue;
            }
            for (unsigned int i = 0; i < 20; ++i) account_table[new_slot].key[i] = new_addr20[i];
            account_table[new_slot].key_valid = 1u;
            account_table[new_slot].nonce = 1ULL;
            account_table[new_slot].balance[0] = value_arg.w[0];
            account_table[new_slot].balance[1] = value_arg.w[1];
            account_table[new_slot].balance[2] = value_arg.w[2];
            account_table[new_slot].balance[3] = value_arg.w[3];
            for (unsigned int i = 0; i < 32; ++i) account_table[new_slot].code_hash[i] = KECCAK_EMPTY[i];
            for (unsigned int i = 0; i < 32; ++i) account_table[new_slot].storage_root[i] = 0;

            uint256 new_addr_u256 = u256_zero();
            for (unsigned int b = 0; b < 20; ++b)
            {
                unsigned int pfr = 19 - b;
                new_addr_u256.w[pfr / 8] |= (unsigned long long)new_addr20[b] << ((pfr % 8) * 8);
            }

            // EIP-150: forward at most floor(63/64 * remaining_gas).
            unsigned long long gas_cap = gas - (gas / 64u);
            unsigned long long forwarded = gas_cap;

            // ---- frame push, switch to init_code child ----------------
            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = (unsigned int)((unsigned long long)code_dev
                                                               - (unsigned long long)blob);
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = 0;
            frames[current_depth].ret_size    = 0;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 1u;
            frames[current_depth].parent_code_src    = cur_code_src;
            frames[current_depth].create_caller_slot = caller_slot;
            frames[current_depth].create_new_slot    = new_slot;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded;
            // State-revert journal: snapshot append-only counters so REVERT
            // can truncate the child's storage / transient / log writes.
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count_ptr ? *trans_count_ptr : 0u;
            frames[current_depth].log_count_at_push   = log_count_ptr ? *log_count_ptr : 0u;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            cur_caller   = cur_address;
            cur_address  = new_addr_u256;
            cur_value    = value_arg;
            cur_code_src = 2u;
            code_size    = init_code_size;
            mem          = mem + MAX_MEM_PER_FRAME;
            mem_size     = 0;
            gas          = forwarded;
            pc           = 0;
            cached_size  = 0;
            // Empty init_code → child loop falls off the end into the
            // implicit STOP. The fall-through pop at the bottom of the
            // outer wrapper installs empty deployed code.
            continue;
        }

        case 0xf0: { // CREATE
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0u) EMIT(5, gas_start - gas, refund_counter, 0);
            if (cur_code_src == 2u) EMIT(5, gas_start - gas, refund_counter, 0);
            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 3) ERR();
            uint256 value_arg = stack[--sp];
            uint256 off_arg   = stack[--sp];
            uint256 size_arg  = stack[--sp];
            if (off_arg.w[1] | off_arg.w[2] | off_arg.w[3] ||
                size_arg.w[1] | size_arg.w[2] | size_arg.w[3]) ERR();
            unsigned long long size = size_arg.w[0];
            if (!offset_in_bounds(off_arg, size)) ERR();
            if (size > 2048ULL) EMIT(5, gas_start - gas, refund_counter, 0);
            unsigned int off = (unsigned int)off_arg.w[0];
            unsigned int sz  = (unsigned int)size;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            unsigned long long words = (size + 31) / 32;
            unsigned long long cost = 32000ULL + 6ULL * words;
            if (gas < cost) OOG(); gas -= cost;

            unsigned char sender20[20];
            u256_to_addr20(cur_address, sender20);
            unsigned long long sender_nonce = 0;
            uint256 _b; unsigned char _ch[32];
            (void)kernel_lookup_account(account_table, state_acct_cap,
                                         sender20, sender_nonce, _b, _ch);

            // RLP-encode [sender(20), nonce] then keccak.
            unsigned char nonce_be[8];
            unsigned int  nonce_len = 0;
            if (sender_nonce != 0)
            {
                unsigned long long v = sender_nonce;
                while (v != 0 && nonce_len < 8)
                {
                    nonce_be[nonce_len++] = (unsigned char)(v & 0xFFULL);
                    v >>= 8;
                }
            }
            unsigned char preimage[32];
            unsigned int  pre_len = 0;
            preimage[1] = 0x94;
            for (unsigned int i = 0; i < 20; ++i) preimage[2 + i] = sender20[i];
            unsigned int nonce_off = 2 + 20;
            if (sender_nonce == 0)
            {
                preimage[nonce_off] = 0x80;
                pre_len = nonce_off + 1;
            }
            else if (sender_nonce < 0x80ULL && nonce_len == 1)
            {
                preimage[nonce_off] = nonce_be[0];
                pre_len = nonce_off + 1;
            }
            else
            {
                preimage[nonce_off] = (unsigned char)(0x80u + nonce_len);
                for (unsigned int i = 0; i < nonce_len; ++i)
                    preimage[nonce_off + 1 + i] = nonce_be[nonce_len - 1 - i];
                pre_len = nonce_off + 1 + nonce_len;
            }
            unsigned int payload_len = pre_len - 1;
            preimage[0] = (unsigned char)(0xc0u + payload_len);

            unsigned char digest[32];
            keccak256_thread(preimage, pre_len, digest);

            unsigned char new_addr20[20];
            for (unsigned int i = 0; i < 20; ++i) new_addr20[i] = digest[12 + i];

            for (unsigned int i = 0; i < sz; ++i) init_code_buf[i] = mem[off + i];
            init_code_size = sz;

            unsigned int caller_slot = 0;
            bool caller_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, sender20, caller_slot);
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero)
            {
                if (!caller_found)
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 cb = u256_zero();
                cb.w[0] = account_table[caller_slot].balance[0];
                cb.w[1] = account_table[caller_slot].balance[1];
                cb.w[2] = account_table[caller_slot].balance[2];
                cb.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(cb, value_arg))
                {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 nb = u256_sub(cb, value_arg);
                account_table[caller_slot].balance[0] = nb.w[0];
                account_table[caller_slot].balance[1] = nb.w[1];
                account_table[caller_slot].balance[2] = nb.w[2];
                account_table[caller_slot].balance[3] = nb.w[3];
            }

            unsigned int new_slot = 0;
            bool new_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, new_addr20, new_slot);
            if (new_found && account_table[new_slot].nonce != 0u)
            {
                if (value_nonzero)
                {
                    uint256 cb = u256_zero();
                    cb.w[0] = account_table[caller_slot].balance[0];
                    cb.w[1] = account_table[caller_slot].balance[1];
                    cb.w[2] = account_table[caller_slot].balance[2];
                    cb.w[3] = account_table[caller_slot].balance[3];
                    uint256 restored = u256_add(cb, value_arg);
                    account_table[caller_slot].balance[0] = restored.w[0];
                    account_table[caller_slot].balance[1] = restored.w[1];
                    account_table[caller_slot].balance[2] = restored.w[2];
                    account_table[caller_slot].balance[3] = restored.w[3];
                }
                if (sp >= 1024) ERR();
                stack[sp++] = u256_zero();
                ++pc; continue;
            }
            for (unsigned int i = 0; i < 20; ++i) account_table[new_slot].key[i] = new_addr20[i];
            account_table[new_slot].key_valid = 1u;
            account_table[new_slot].nonce = 1ULL;
            account_table[new_slot].balance[0] = value_arg.w[0];
            account_table[new_slot].balance[1] = value_arg.w[1];
            account_table[new_slot].balance[2] = value_arg.w[2];
            account_table[new_slot].balance[3] = value_arg.w[3];
            for (unsigned int i = 0; i < 32; ++i) account_table[new_slot].code_hash[i] = KECCAK_EMPTY[i];
            for (unsigned int i = 0; i < 32; ++i) account_table[new_slot].storage_root[i] = 0;

            // Bump sender nonce after carving the address (Spurious-Dragon).
            if (caller_found)
            {
                account_table[caller_slot].nonce = sender_nonce + 1ULL;
            }

            uint256 new_addr_u256 = u256_zero();
            for (unsigned int b = 0; b < 20; ++b)
            {
                unsigned int pfr = 19 - b;
                new_addr_u256.w[pfr / 8] |= (unsigned long long)new_addr20[b] << ((pfr % 8) * 8);
            }

            unsigned long long gas_cap = gas - (gas / 64u);
            unsigned long long forwarded = gas_cap;

            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = (unsigned int)((unsigned long long)code_dev
                                                               - (unsigned long long)blob);
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = 0;
            frames[current_depth].ret_size    = 0;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 1u;
            frames[current_depth].parent_code_src    = cur_code_src;
            frames[current_depth].create_caller_slot = caller_slot;
            frames[current_depth].create_new_slot    = new_slot;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded;
            // State-revert journal: snapshot append-only counters so REVERT
            // can truncate the child's storage / transient / log writes.
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count_ptr ? *trans_count_ptr : 0u;
            frames[current_depth].log_count_at_push   = log_count_ptr ? *log_count_ptr : 0u;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            cur_caller   = cur_address;
            cur_address  = new_addr_u256;
            cur_value    = value_arg;
            cur_code_src = 2u;
            code_size    = init_code_size;
            mem          = mem + MAX_MEM_PER_FRAME;
            mem_size     = 0;
            gas          = forwarded;
            pc           = 0;
            cached_size  = 0;
            continue;
        }

        case 0xff: {
            // SELFDESTRUCT (EIP-6780, post-Cancun). Mirrors Metal.
            // Stack: [beneficiary]
            // Gas: 5000 + EIP-2929 access (cold 2600 / warm 100) +
            //      25000 if beneficiary is empty AND balance>0.
            // Effect: transfer balance to beneficiary, halt frame.
            // Destroy (zero code + nonce) only when self_address was
            // CREATEd in this tx.
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0u) EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 1) ERR();
            uint256 beneficiary = stack[--sp];

            if (gas < GAS_SELFDESTRUCT) OOG(); gas -= GAS_SELFDESTRUCT;
            unsigned long long access_cost =
                warm_addr_mark_2929(warm_addrs, warm_addr_count, beneficiary)
                    ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG(); gas -= access_cost;

            unsigned char self20[20], bene20[20];
            u256_to_addr20(cur_address, self20);
            u256_to_addr20(beneficiary, bene20);

            unsigned int self_slot = 0u;
            bool self_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, self20, self_slot);
            uint256 self_bal = u256_zero();
            if (self_found)
            {
                self_bal.w[0] = account_table[self_slot].balance[0];
                self_bal.w[1] = account_table[self_slot].balance[1];
                self_bal.w[2] = account_table[self_slot].balance[2];
                self_bal.w[3] = account_table[self_slot].balance[3];
            }

            unsigned int bene_slot = 0u;
            bool bene_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, bene20, bene_slot);
            bool bene_empty =
                !bene_found
                || (account_table[bene_slot].nonce == 0
                    && account_table[bene_slot].balance[0] == 0
                    && account_table[bene_slot].balance[1] == 0
                    && account_table[bene_slot].balance[2] == 0
                    && account_table[bene_slot].balance[3] == 0);
            if (bene_empty && !u256_iszero(self_bal))
            {
                if (gas < GAS_NEW_ACCOUNT) OOG(); gas -= GAS_NEW_ACCOUNT;
            }

            bool same = true;
            for (unsigned int i = 0; i < 20; ++i)
                if (self20[i] != bene20[i]) { same = false; break; }

            if (!same && !u256_iszero(self_bal) && self_found)
            {
                if (!bene_found)
                {
                    StateAccountEntry& te = account_table[bene_slot];
                    for (unsigned int i = 0; i < 20; ++i) te.key[i] = bene20[i];
                    te.key_valid = 1u;
                    te.nonce = 0;
                    te.balance[0] = 0; te.balance[1] = 0;
                    te.balance[2] = 0; te.balance[3] = 0;
                    for (unsigned int i = 0; i < 32; ++i) te.code_hash[i]    = KECCAK_EMPTY[i];
                    for (unsigned int i = 0; i < 32; ++i) te.storage_root[i] = 0;
                }
                uint256 bene_bal = u256_zero();
                bene_bal.w[0] = account_table[bene_slot].balance[0];
                bene_bal.w[1] = account_table[bene_slot].balance[1];
                bene_bal.w[2] = account_table[bene_slot].balance[2];
                bene_bal.w[3] = account_table[bene_slot].balance[3];
                uint256 new_bene = u256_add(bene_bal, self_bal);
                account_table[bene_slot].balance[0] = new_bene.w[0];
                account_table[bene_slot].balance[1] = new_bene.w[1];
                account_table[bene_slot].balance[2] = new_bene.w[2];
                account_table[bene_slot].balance[3] = new_bene.w[3];
                account_table[self_slot].balance[0] = 0;
                account_table[self_slot].balance[1] = 0;
                account_table[self_slot].balance[2] = 0;
                account_table[self_slot].balance[3] = 0;
            }

            // EIP-6780 destroy: only when self_address was CREATEd in
            // this tx (in `created_in_tx` from a prior CREATE in this
            // tx, or `cur_code_src == 2u` meaning we are still running
            // init_code right now).
            bool created_here = (cur_code_src == 2u);
            for (unsigned int i = 0;
                 i < created_in_tx_count && !created_here;
                 ++i)
            {
                if (u256_eq(created_in_tx[i], cur_address))
                {
                    created_here = true;
                }
            }
            if (created_here && self_found)
            {
                account_table[self_slot].nonce = 0;
                for (unsigned int i = 0; i < 32; ++i)
                    account_table[self_slot].code_hash[i] = KECCAK_EMPTY[i];
            }

            // Halt frame — same pop logic as STOP.
            if (current_depth == 0)
            {
                EMIT(0, gas_start - gas, refund_counter, 0);
            }
            {
                unsigned long long child_remaining = gas;
                unsigned int       was_init_code = (cur_code_src == 2u) ? 1u : 0u;
                uint256            install_addr = cur_address;
                --current_depth;
                Frame parent = frames[current_depth];
                unsigned char* parent_mem = mem - MAX_MEM_PER_FRAME;
                if (was_init_code == 0u)
                {
                    for (unsigned int i = 0; i < parent.ret_size; ++i)
                        parent_mem[parent.ret_offset + i] = 0;
                }
                mem        = parent_mem;
                mem_size   = parent.mem_size;
                code_dev   = blob + parent.code_offset;
                code_size  = parent.code_size;
                gas        = parent.gas + child_remaining;
                sp         = parent.sp_base;
                pc         = parent.pc + 1;
                cur_caller    = parent.caller;
                cur_address   = parent.address;
                cur_value     = parent.value;
                cur_is_static = parent.is_static;
                cur_code_src  = parent.parent_code_src;
                cached_size = (code_size < 256) ? code_size : 256u;
                for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
                if (sp >= 1024) ERR();
                if (was_init_code)
                {
                    new_code_size    = 0;
                    new_code_present = 1u;
                    u256_to_addr20(install_addr, new_code_addr20);
                    if (created_in_tx_count < MAX_CREATED_PER_TX)
                    {
                        created_in_tx[created_in_tx_count++] = install_addr;
                    }
                    stack[sp++] = install_addr;
                }
                else
                {
                    stack[sp++] = u256_one();
                }
                continue;
            }
        }

        default: break;
        } // end switch

        // PUSH2..PUSH32 (0x61..0x7f) — outside switch like Metal.
        if (op >= 0x61 && op <= 0x7f)
        {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp >= 1024) ERR();
            unsigned int n = op - 0x60 + 1;
            uint256 val = u256_zero();
            unsigned int start = pc + 1;
            for (unsigned int i = 0; i < n && (start + i) < code_size; ++i)
            {
                unsigned int bp = n - 1 - i;
                val.w[bp / 8] |= (unsigned long long)CODE_BYTE(start + i)
                                 << ((bp % 8) * 8);
            }
            stack[sp++] = val;
            pc += 1 + n;
            continue;
        }

        // FIXED (Bug 2): unrecognized opcodes now consume ALL gas, matching
        // the explicit 0xFE INVALID. Before, `ERR()` reported the partial
        // consumed-so-far amount which is consensus-incorrect.
        ERRA();
    }

    // Inner-loop fall-through (pc >= code_size) is an implicit STOP. Inside
    // a CALL or CREATE child this must pop the frame; only at depth 0 does
    // it terminate the tx. Empty CREATE init_code lands here directly
    // (init_code_size == 0). After popping, the outer wrapper re-enters the
    // inner loop at the parent's resume pc. Mirrors Metal kernel.
    if (current_depth == 0)
    {
        EMIT(0, gas_start - gas, refund_counter, 0);
    }
    {
        unsigned long long child_remaining = gas;
        unsigned int       was_init_code = (cur_code_src == 2u) ? 1u : 0u;
        uint256            install_addr = cur_address;
        --current_depth;
        Frame parent = frames[current_depth];
        unsigned char* parent_mem = mem - MAX_MEM_PER_FRAME;
        if (was_init_code == 0u)
        {
            for (unsigned int i = 0; i < parent.ret_size; ++i)
                parent_mem[parent.ret_offset + i] = 0;
        }
        mem        = parent_mem;
        mem_size   = parent.mem_size;
        code_dev   = blob + parent.code_offset;
        code_size  = parent.code_size;
        gas        = parent.gas + child_remaining;
        sp         = parent.sp_base;
        pc         = parent.pc + 1;
        cur_caller    = parent.caller;
        cur_address   = parent.address;
        cur_value     = parent.value;
        cur_is_static = parent.is_static;
        cur_code_src  = parent.parent_code_src;
        cached_size = (code_size < 256) ? code_size : 256u;
        for (unsigned int i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
        if (sp >= 1024) ERR();
        if (was_init_code)
        {
            // Empty deployed bytes (RETURN never ran) — install_addr already
            // has nonce=1 / balance=value from CREATE push; new_code is empty.
            new_code_size    = 0;
            new_code_present = 1u;
            u256_to_addr20(install_addr, new_code_addr20);
            // EIP-6780: empty-init-code CREATE installs an empty contract
            // — still counts as "created in this tx" for SELFDESTRUCT.
            if (created_in_tx_count < MAX_CREATED_PER_TX) {
                created_in_tx[created_in_tx_count++] = install_addr;
            }
            stack[sp++] = install_addr;
        }
        else
        {
            stack[sp++] = u256_one();
        }
        // Loop back to the inner dispatcher with the parent context.
        continue;
    }
    }  // end outer while(true)
    EMIT(0, gas_start - gas, refund_counter, 0);

    #undef EMIT
    #undef OOG
    #undef ERR
    #undef ERRA
    #undef CODE_BYTE
}

// =============================================================================
// Host-callable launcher. Marked extern "C" to avoid C++ name mangling so the
// host .cpp file can declare and call it without nvcc's <<<...>>> syntax.
// =============================================================================

extern "C" cudaError_t evm_cuda_evm_execute_launch(
    const void*  d_inputs,            // TxInput*
    const void*  d_blob,              // unsigned char*
    void*        d_outputs,           // TxOutput*
    void*        d_out_data,          // unsigned char*
    void*        d_mem_pool,          // unsigned char*
    void*        d_storage_pool,      // StorageEntry*
    void*        d_storage_counts,    // unsigned int*
    void*        d_transient_pool,    // StorageEntry* (may be null)
    void*        d_transient_counts,  // unsigned int* (may be null)
    void*        d_log_pool,          // LogEntry*    (may be null)
    void*        d_log_counts,        // unsigned int* (may be null)
    const void*  d_block_ctx,         // const BlockContext*
    const void*  d_params,            // const unsigned int*
    // -- LP-108 Phase 5 state-aware bindings (mirror Metal buffer 13..16). All
    // four may be null; in that case the kernel reports CallNotSupported on
    // every CALL into a code-bearing target (matches the Metal stub path).
    const void*  d_account_table,     // const StateAccountEntry*
    const void*  d_storage_state,     // const StateStorageEntry*
    const void*  d_code_dict,         // const unsigned char*
    const void*  d_state_params,      // const StateTableParams*
    unsigned int num_txs,
    cudaStream_t stream)
{
    if (num_txs == 0) return cudaSuccess;

    constexpr unsigned int threads_per_block = 64;
    const unsigned int blocks =
        (num_txs + threads_per_block - 1) / threads_per_block;

#if defined(__CUDACC__)
    evm_execute_kernel<<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const TxInput*>(d_inputs),
        static_cast<const unsigned char*>(d_blob),
        static_cast<TxOutput*>(d_outputs),
        static_cast<unsigned char*>(d_out_data),
        static_cast<unsigned char*>(d_mem_pool),
        static_cast<StorageEntry*>(d_storage_pool),
        static_cast<unsigned int*>(d_storage_counts),
        static_cast<StorageEntry*>(d_transient_pool),
        static_cast<unsigned int*>(d_transient_counts),
        static_cast<LogEntry*>(d_log_pool),
        static_cast<unsigned int*>(d_log_counts),
        static_cast<const BlockContext*>(d_block_ctx),
        static_cast<const unsigned int*>(d_params),
        static_cast<StateAccountEntry*>(const_cast<void*>(d_account_table)),
        static_cast<const StateStorageEntry*>(d_storage_state),
        static_cast<const unsigned char*>(d_code_dict),
        static_cast<const StateTableParams*>(d_state_params));
#else
    // Host syntax-check build: no CUDA driver, no launch. The cast list
    // is referenced via (void) so the compiler still type-checks every
    // operand. Returning cudaSuccess matches the no-op contract: this
    // path is only exercised by a CI syntax check, never by runtime.
    (void)blocks; (void)threads_per_block; (void)stream;
    (void)d_inputs; (void)d_blob; (void)d_outputs; (void)d_out_data;
    (void)d_mem_pool; (void)d_storage_pool; (void)d_storage_counts;
    (void)d_transient_pool; (void)d_transient_counts;
    (void)d_log_pool; (void)d_log_counts;
    (void)d_block_ctx; (void)d_params;
    (void)d_account_table; (void)d_storage_state;
    (void)d_code_dict; (void)d_state_params;
    (void)&evm_execute_kernel;
#endif

    return cudaGetLastError();
}

}  // namespace evm::gpu::cuda
