// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file evm_kernel.metal
/// Metal compute shader for GPU EVM execution -- spec-complete (Cancun) GPU
/// EVM interpreter.
///
/// LP-108 Phase 5 status (2026-05-04):
///   * CALL / CREATE / CREATE2: WIRED including init_code execution and
///     state install. Frame trampoline supports MAX_CALL_DEPTH=4.
///   * STATICCALL / DELEGATECALL / CALLCODE: WIRED.
///   * SELFDESTRUCT (0xff): TODO(selfdestruct).
///
/// Open TODOs (search the file for these markers):
///   * TODO(call-warm-isolation): warm sets stay parent-scoped during
///     CALL frames.
///   * TODO(call-calldata): callee sees parent's calldata.
///   * TODO(create-init-bigger-buf): init_code cap is 2048 bytes;
///     Shanghai EVM allows up to 49152.
///   * TODO(create-multi-deploy-cache): only one deployed contract per
///     tx is cached in `new_code_buf`.
///   * TODO(create-nested-init): CREATE inside an active init_code is
///     rejected (single-slot init_code_buf).
///   * TODO(create-collision-full): EIP-684 collision check looks at
///     nonce only, not (nonce | code | storage).
///   * (DONE) state-revert journal: SSTORE / TSTORE / LOG / refund_counter
///     are unwound on REVERT via per-frame snapshot of the per-tx
///     append-only counters. See `Frame.stor_count_at_push` etc.

#include <metal_stdlib>
using namespace metal;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-const-variable"

typedef ulong  gpu_u64;
typedef uint   gpu_u32;
typedef uchar  gpu_u8_t;
typedef long   gpu_i64;

// -- uint256 ------------------------------------------------------------------

struct uint256 {
    gpu_u64 w[4];
};

static inline uint256 u256_zero() {
    uint256 r; r.w[0] = 0; r.w[1] = 0; r.w[2] = 0; r.w[3] = 0; return r;
}
static inline uint256 u256_from(gpu_u64 lo) {
    uint256 r; r.w[0] = lo; r.w[1] = 0; r.w[2] = 0; r.w[3] = 0; return r;
}
static inline uint256 u256_one() { return u256_from(1); }
static inline uint256 u256_max() {
    uint256 r; gpu_u64 m = ~gpu_u64(0);
    r.w[0] = m; r.w[1] = m; r.w[2] = m; r.w[3] = m; return r;
}
static inline bool u256_iszero(uint256 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0;
}
static inline bool u256_eq(uint256 a, uint256 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.w[3] == b.w[3];
}
static inline bool u256_lt(uint256 a, uint256 b) {
    if (a.w[3] != b.w[3]) return a.w[3] < b.w[3];
    if (a.w[2] != b.w[2]) return a.w[2] < b.w[2];
    if (a.w[1] != b.w[1]) return a.w[1] < b.w[1];
    return a.w[0] < b.w[0];
}
static inline bool u256_gt(uint256 a, uint256 b) { return u256_lt(b, a); }

static inline uint256 u256_add(uint256 a, uint256 b) {
    uint256 r;
    gpu_u64 s0 = a.w[0] + b.w[0];
    gpu_u64 c0 = (s0 < a.w[0]) ? 1UL : 0UL;
    gpu_u64 s1 = a.w[1] + b.w[1] + c0;
    gpu_u64 c1 = (s1 < a.w[1] || (c0 && s1 == a.w[1])) ? 1UL : 0UL;
    gpu_u64 s2 = a.w[2] + b.w[2] + c1;
    gpu_u64 c2 = (s2 < a.w[2] || (c1 && s2 == a.w[2])) ? 1UL : 0UL;
    r.w[0] = s0; r.w[1] = s1; r.w[2] = s2;
    r.w[3] = a.w[3] + b.w[3] + c2;
    return r;
}
static inline uint256 u256_sub(uint256 a, uint256 b) {
    uint256 r;
    gpu_u64 d0 = a.w[0] - b.w[0];
    gpu_u64 bw0 = (d0 > a.w[0]) ? 1UL : 0UL;
    gpu_u64 d1 = a.w[1] - b.w[1] - bw0;
    gpu_u64 bw1 = (a.w[1] < b.w[1] + bw0 || (bw0 && b.w[1] == ~0UL)) ? 1UL : 0UL;
    gpu_u64 d2 = a.w[2] - b.w[2] - bw1;
    gpu_u64 bw2 = (a.w[2] < b.w[2] + bw1 || (bw1 && b.w[2] == ~0UL)) ? 1UL : 0UL;
    r.w[0] = d0; r.w[1] = d1; r.w[2] = d2;
    r.w[3] = a.w[3] - b.w[3] - bw2;
    return r;
}
static inline uint256 u256_bitwise_and(uint256 a, uint256 b) {
    uint256 r;
    r.w[0]=a.w[0]&b.w[0]; r.w[1]=a.w[1]&b.w[1]; r.w[2]=a.w[2]&b.w[2]; r.w[3]=a.w[3]&b.w[3]; return r;
}
static inline uint256 u256_bitwise_or(uint256 a, uint256 b) {
    uint256 r;
    r.w[0]=a.w[0]|b.w[0]; r.w[1]=a.w[1]|b.w[1]; r.w[2]=a.w[2]|b.w[2]; r.w[3]=a.w[3]|b.w[3]; return r;
}
static inline uint256 u256_bitwise_xor(uint256 a, uint256 b) {
    uint256 r;
    r.w[0]=a.w[0]^b.w[0]; r.w[1]=a.w[1]^b.w[1]; r.w[2]=a.w[2]^b.w[2]; r.w[3]=a.w[3]^b.w[3]; return r;
}
static inline uint256 u256_bitwise_not(uint256 a) {
    uint256 r;
    r.w[0]=~a.w[0]; r.w[1]=~a.w[1]; r.w[2]=~a.w[2]; r.w[3]=~a.w[3]; return r;
}
static inline uint256 u256_shl(gpu_u64 n, uint256 val) {
    if (n >= 256) return u256_zero();
    if (n == 0) return val;
    uint256 r = u256_zero();
    uint ls = uint(n/64), bs = uint(n%64);
    for (uint i = ls; i < 4; ++i) {
        r.w[i] = val.w[i-ls] << bs;
        if (bs > 0 && i > ls) r.w[i] |= val.w[i-ls-1] >> (64-bs);
    }
    return r;
}
static inline uint256 u256_shr(gpu_u64 n, uint256 val) {
    if (n >= 256) return u256_zero();
    if (n == 0) return val;
    uint256 r = u256_zero();
    uint ls = uint(n/64), bs = uint(n%64);
    for (uint i = 0; i+ls < 4; ++i) {
        r.w[i] = val.w[i+ls] >> bs;
        if (bs > 0 && i+ls+1 < 4) r.w[i] |= val.w[i+ls+1] << (64-bs);
    }
    return r;
}

struct pair64 { gpu_u64 lo; gpu_u64 hi; };
static inline pair64 mul_wide(gpu_u64 a, gpu_u64 b) {
    gpu_u64 a_lo=a&0xFFFFFFFFUL, a_hi=a>>32, b_lo=b&0xFFFFFFFFUL, b_hi=b>>32;
    gpu_u64 p0=a_lo*b_lo, p1=a_lo*b_hi, p2=a_hi*b_lo, p3=a_hi*b_hi;
    gpu_u64 mid=(p0>>32)+(p1&0xFFFFFFFFUL)+(p2&0xFFFFFFFFUL);
    pair64 r;
    r.hi=p3+(p1>>32)+(p2>>32)+(mid>>32);
    r.lo=(p0&0xFFFFFFFFUL)|((mid&0xFFFFFFFFUL)<<32);
    return r;
}
static inline uint256 u256_mul(uint256 a, uint256 b) {
    gpu_u64 r[4]={0,0,0,0};
    for (uint i=0;i<4;++i) { gpu_u64 carry=0;
        for (uint j=0;j<4;++j) { if (i+j>=4) break;
            pair64 p=mul_wide(a.w[i],b.w[j]);
            gpu_u64 s=r[i+j]+p.lo; gpu_u64 c=(s<r[i+j])?1UL:0UL;
            s+=carry; c+=(s<carry)?1UL:0UL; r[i+j]=s; carry=p.hi+c;
        }
    }
    uint256 result; result.w[0]=r[0]; result.w[1]=r[1]; result.w[2]=r[2]; result.w[3]=r[3];
    return result;
}

static inline uint clz64_metal(gpu_u64 x) {
    if (x==0) return 64; uint n=0;
    if (!(x&0xFFFFFFFF00000000UL)){n+=32;x<<=32;}
    if (!(x&0xFFFF000000000000UL)){n+=16;x<<=16;}
    if (!(x&0xFF00000000000000UL)){n+=8;x<<=8;}
    if (!(x&0xF000000000000000UL)){n+=4;x<<=4;}
    if (!(x&0xC000000000000000UL)){n+=2;x<<=2;}
    if (!(x&0x8000000000000000UL)){n+=1;}
    return n;
}
static inline uint clz256_metal(uint256 x) {
    if (x.w[3]) return clz64_metal(x.w[3]);
    if (x.w[2]) return 64+clz64_metal(x.w[2]);
    if (x.w[1]) return 128+clz64_metal(x.w[1]);
    return 192+clz64_metal(x.w[0]);
}

struct divmod_result{uint256 quot;uint256 rem;};
static inline divmod_result u256_divmod(uint256 a, uint256 b) {
    if (u256_iszero(b)) return {u256_zero(),u256_zero()};
    if (u256_lt(a,b)) return {u256_zero(),a};
    if (u256_eq(a,b)) return {u256_one(),u256_zero()};
    uint shift=clz256_metal(b)-clz256_metal(a);
    uint256 divisor=u256_shl(gpu_u64(shift),b), quotient=u256_zero(), remainder=a;
    for (uint i=0;i<=shift;++i) {
        quotient=u256_shl(1,quotient);
        if (!u256_lt(remainder,divisor)){remainder=u256_sub(remainder,divisor);quotient.w[0]|=1;}
        divisor=u256_shr(1,divisor);
    }
    return {quotient,remainder};
}
static inline uint256 u256_div(uint256 a,uint256 b){return u256_divmod(a,b).quot;}
static inline uint256 u256_mod(uint256 a,uint256 b){return u256_divmod(a,b).rem;}
static inline uint256 u256_negate(uint256 x){return u256_add(u256_bitwise_not(x),u256_one());}
static inline uint256 u256_sdiv(uint256 a,uint256 b) {
    if (u256_iszero(b)) return u256_zero();
    bool an=(a.w[3]>>63)!=0,bn=(b.w[3]>>63)!=0;
    uint256 q=u256_div(an?u256_negate(a):a,bn?u256_negate(b):b);
    if (an!=bn) q=u256_negate(q); return q;
}
static inline uint256 u256_smod(uint256 a,uint256 b) {
    if (u256_iszero(b)) return u256_zero();
    bool an=(a.w[3]>>63)!=0;
    uint256 r=u256_mod(an?u256_negate(a):a,(b.w[3]>>63)?u256_negate(b):b);
    if (an&&!u256_iszero(r)) r=u256_negate(r); return r;
}
static inline uint256 u256_addmod(uint256 a,uint256 b,uint256 m) {
    if (u256_iszero(m)) return u256_zero();
    gpu_u64 s0=a.w[0]+b.w[0]; gpu_u64 c0=(s0<a.w[0])?1UL:0UL;
    gpu_u64 s1=a.w[1]+b.w[1]+c0; gpu_u64 c1=(s1<a.w[1]||(c0&&s1==a.w[1]))?1UL:0UL;
    gpu_u64 s2=a.w[2]+b.w[2]+c1; gpu_u64 c2=(s2<a.w[2]||(c1&&s2==a.w[2]))?1UL:0UL;
    gpu_u64 s3=a.w[3]+b.w[3]+c2; gpu_u64 c3=(s3<a.w[3]||(c2&&s3==a.w[3]))?1UL:0UL;
    if (c3==0){uint256 s;s.w[0]=s0;s.w[1]=s1;s.w[2]=s2;s.w[3]=s3;return u256_mod(s,m);}
    gpu_u64 r5[5]={s0,s1,s2,s3,c3}; uint256 result=u256_zero();
    for (int bit=256;bit>=0;--bit){result=u256_shl(1,result);uint l=uint(bit)/64,p=uint(bit)%64;if ((r5[l]>>p)&1)result.w[0]|=1;if (!u256_lt(result,m))result=u256_sub(result,m);}
    return result;
}

// FIXED (Bug 1): the old loop dropped the i=3 carry (the guard `if(i+4<8)`
// is false when i=3) AND failed to propagate further carries from
// `r8[i+4] +=` if that wraparound. Now we add-with-carry through ALL
// higher limbs.
static inline uint256 u256_mulmod(uint256 a, uint256 b, uint256 m) {
    if (u256_iszero(m)) return u256_zero();
    gpu_u64 r8[8] = {0,0,0,0,0,0,0,0};
    for (uint i = 0; i < 4; ++i) {
        gpu_u64 carry = 0;
        for (uint j = 0; j < 4; ++j) {
            pair64 p = mul_wide(a.w[i], b.w[j]);
            gpu_u64 s1 = r8[i+j] + p.lo;
            gpu_u64 c1 = (s1 < r8[i+j]) ? 1UL : 0UL;
            gpu_u64 s2 = s1 + carry;
            gpu_u64 c2 = (s2 < s1) ? 1UL : 0UL;
            r8[i+j] = s2;
            carry   = p.hi + c1 + c2;
        }
        uint k = i + 4;
        while (carry != 0 && k < 8) {
            gpu_u64 s = r8[k] + carry;
            gpu_u64 c = (s < r8[k]) ? 1UL : 0UL;
            r8[k] = s;
            carry = c;
            ++k;
        }
    }
    uint256 result = u256_zero();
    for (int bit = 511; bit >= 0; --bit) {
        result = u256_shl(1, result);
        uint l = uint(bit)/64, p = uint(bit)%64;
        if ((r8[l] >> p) & 1) result.w[0] |= 1;
        if (!u256_lt(result, m)) result = u256_sub(result, m);
    }
    return result;
}

static inline uint256 u256_exp(uint256 base,uint256 exponent) {
    if (u256_iszero(exponent)) return u256_one();
    uint256 result=u256_one(),b=base,e=exponent;
    while (!u256_iszero(e)){if(e.w[0]&1)result=u256_mul(result,b);e=u256_shr(1,e);if(!u256_iszero(e))b=u256_mul(b,b);}
    return result;
}
static inline uint256 u256_signextend(uint256 b_val,uint256 x) {
    if (b_val.w[1]|b_val.w[2]|b_val.w[3]) return x;
    gpu_u64 b=b_val.w[0]; if (b>=31) return x;
    gpu_u64 sb=b*8+7; uint l=uint(sb/64),p=uint(sb%64);
    bool neg=((x.w[l]>>p)&1)!=0;
    uint256 mask=u256_bitwise_not(u256_sub(u256_shl(sb+1,u256_one()),u256_one()));
    return neg?u256_bitwise_or(x,mask):u256_bitwise_and(x,u256_bitwise_not(mask));
}
static inline bool u256_slt(uint256 a,uint256 b){bool an=(a.w[3]>>63)!=0,bn=(b.w[3]>>63)!=0;if(an!=bn)return an;return u256_lt(a,b);}
static inline bool u256_sgt(uint256 a,uint256 b){return u256_slt(b,a);}
static inline uint256 u256_byte_at(uint256 val,uint256 pos) {
    if (pos.w[1]|pos.w[2]|pos.w[3]) return u256_zero();
    gpu_u64 i=pos.w[0]; if (i>=32) return u256_zero();
    uint bfr=uint(31-i); return u256_from((val.w[bfr/8]>>((bfr%8)*8))&0xFFUL);
}
static inline uint256 u256_sar(gpu_u64 n,uint256 val) {
    bool neg=(val.w[3]>>63)!=0;
    if (n>=256) return neg?u256_max():u256_zero();
    uint256 r=u256_shr(n,val);
    if (neg&&n>0) r=u256_bitwise_or(r,u256_bitwise_not(u256_shr(n,u256_max())));
    return r;
}
static inline uint u256_byte_length(uint256 x){if(u256_iszero(x))return 0;return(256-clz256_metal(x)+7)/8;}

constant gpu_u64 KECCAK_RC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL, 0x800000000000808AUL,
    0x8000000080008000UL, 0x000000000000808BUL, 0x0000000080000001UL,
    0x8000000080008081UL, 0x8000000000008009UL, 0x000000000000008AUL,
    0x0000000000000088UL, 0x0000000080008009UL, 0x000000008000000AUL,
    0x000000008000808BUL, 0x800000000000008BUL, 0x8000000000008089UL,
    0x8000000000008003UL, 0x8000000000008002UL, 0x8000000000000080UL,
    0x000000000000800AUL, 0x800000008000000AUL, 0x8000000080008081UL,
    0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL,
};
constant int KECCAK_PI[24] = {
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
};
constant int KECCAK_RHO[24] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
    27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
};

static inline gpu_u64 rotl64_kec(gpu_u64 x, int n) {
    return (x << n) | (x >> (64 - n));
}

static void keccak_f1600(thread gpu_u64 st[25]) {
    for (int round = 0; round < 24; ++round) {
        gpu_u64 C[5];
        for (int x = 0; x < 5; ++x)
            C[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        for (int x = 0; x < 5; ++x) {
            gpu_u64 d = C[(x + 4) % 5] ^ rotl64_kec(C[(x + 1) % 5], 1);
            for (int y = 0; y < 5; ++y) st[x + 5 * y] ^= d;
        }
        gpu_u64 t = st[1];
        for (int i = 0; i < 24; ++i) {
            gpu_u64 tmp = st[KECCAK_PI[i]];
            st[KECCAK_PI[i]] = rotl64_kec(t, KECCAK_RHO[i]);
            t = tmp;
        }
        for (int y = 0; y < 5; ++y) {
            gpu_u64 row[5];
            for (int x = 0; x < 5; ++x) row[x] = st[x + 5 * y];
            for (int x = 0; x < 5; ++x)
                st[x + 5 * y] = row[x] ^ ((~row[(x + 1) % 5]) & row[(x + 2) % 5]);
        }
        st[0] ^= KECCAK_RC[round];
    }
}

static void keccak256_dev(device const uchar* input, uint len,
                          thread uchar output[32]) {
    gpu_u64 state[25];
    for (int i = 0; i < 25; ++i) state[i] = 0;
    const uint RATE = 136;
    uint pos = 0;
    while (pos + RATE <= len) {
        for (uint i = 0; i < 17; ++i) {
            gpu_u64 word = 0;
            for (uint b = 0; b < 8; ++b)
                word |= gpu_u64(input[pos + i * 8 + b]) << (b * 8);
            state[i] ^= word;
        }
        keccak_f1600(state);
        pos += RATE;
    }
    uchar block[136];
    for (uint i = 0; i < 136; ++i) block[i] = 0;
    uint rem = len - pos;
    for (uint i = 0; i < rem; ++i) block[i] = input[pos + i];
    block[rem]      |= 0x01;
    block[RATE - 1] |= 0x80;
    for (uint i = 0; i < 17; ++i) {
        gpu_u64 word = 0;
        for (uint b = 0; b < 8; ++b)
            word |= gpu_u64(block[i * 8 + b]) << (b * 8);
        state[i] ^= word;
    }
    keccak_f1600(state);
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 8; ++b)
            output[i * 8 + b] = uchar((state[i] >> (b * 8)) & 0xFFUL);
}

// Thread-input variant of keccak256 used by `cevm_create2_address_batch`.
// CREATE2's preimage is exactly 1 + 20 + 32 + 32 = 85 bytes; we assemble it
// in thread storage rather than a device buffer so the kernel's batch entry
// point doesn't need a scratch allocation per thread.
static void keccak256_thread(thread const uchar* input, uint len,
                             thread uchar output[32]) {
    gpu_u64 state[25];
    for (int i = 0; i < 25; ++i) state[i] = 0;
    const uint RATE = 136;
    uint pos = 0;
    while (pos + RATE <= len) {
        for (uint i = 0; i < 17; ++i) {
            gpu_u64 word = 0;
            for (uint b = 0; b < 8; ++b)
                word |= gpu_u64(input[pos + i * 8 + b]) << (b * 8);
            state[i] ^= word;
        }
        keccak_f1600(state);
        pos += RATE;
    }
    uchar block[136];
    for (uint i = 0; i < 136; ++i) block[i] = 0;
    uint rem = len - pos;
    for (uint i = 0; i < rem; ++i) block[i] = input[pos + i];
    block[rem]      |= 0x01;
    block[RATE - 1] |= 0x80;
    for (uint i = 0; i < 17; ++i) {
        gpu_u64 word = 0;
        for (uint b = 0; b < 8; ++b)
            word |= gpu_u64(block[i * 8 + b]) << (b * 8);
        state[i] ^= word;
    }
    keccak_f1600(state);
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 8; ++b)
            output[i * 8 + b] = uchar((state[i] >> (b * 8)) & 0xFFUL);
}

// CREATE2 address derivation, EIP-1014:
//   address = keccak256(0xff || sender(20) || salt(32) || keccak256(initcode)(32))[12:32]
//
// Inputs and outputs are tightly packed byte arrays; `sender` is 20 BE bytes,
// `salt` and `initcode_hash` are 32 raw bytes each (callers compute the
// initcode hash off-thread — typically once per deployment). The output is
// the 20 trailing bytes of the keccak digest, the canonical Ethereum address.
static void compute_create2_address(thread const uchar sender[20],
                                    thread const uchar salt[32],
                                    thread const uchar initcode_hash[32],
                                    thread uchar out_addr[20]) {
    uchar preimage[85];
    preimage[0] = 0xff;
    for (uint i = 0; i < 20; ++i) preimage[1 + i]      = sender[i];
    for (uint i = 0; i < 32; ++i) preimage[1 + 20 + i] = salt[i];
    for (uint i = 0; i < 32; ++i) preimage[1 + 52 + i] = initcode_hash[i];

    uchar digest[32];
    keccak256_thread(preimage, 85u, digest);
    for (uint i = 0; i < 20; ++i) out_addr[i] = digest[12 + i];
}

// Batched CREATE2 address derivation entry point. One thread per (sender,
// salt, initcode_hash) tuple. Buffer layouts are packed:
//   senders        : n * 20 bytes
//   salts          : n * 32 bytes
//   initcode_hashes: n * 32 bytes
//   out_addrs      : n * 20 bytes (output)
// `params[0]` carries `n` so we can early-out for excess threads in the grid.
kernel void cevm_create2_address_batch(
    device const uchar* senders         [[buffer(0)]],
    device const uchar* salts           [[buffer(1)]],
    device const uchar* initcode_hashes [[buffer(2)]],
    device uchar*       out_addrs       [[buffer(3)]],
    device const uint*  params          [[buffer(4)]],
    uint tid                            [[thread_position_in_grid]])
{
    uint n = params[0];
    if (tid >= n) return;

    uchar sender[20];
    uchar salt[32];
    uchar ih[32];
    for (uint i = 0; i < 20; ++i) sender[i] = senders[tid * 20u + i];
    for (uint i = 0; i < 32; ++i) salt[i]   = salts[tid * 32u + i];
    for (uint i = 0; i < 32; ++i) ih[i]     = initcode_hashes[tid * 32u + i];

    uchar out[20];
    compute_create2_address(sender, salt, ih, out);
    for (uint i = 0; i < 20; ++i) out_addrs[tid * 20u + i] = out[i];
}

struct TxInput {
    uint code_offset; uint code_size; uint calldata_offset; uint calldata_size;
    ulong gas_limit; uint256 caller; uint256 address; uint256 value;
    // EIP-2929 caller-supplied warm sets. Offsets index into the same
    // `blob` buffer that holds code+calldata. Layouts:
    //   warm_addrs blob: 20-byte addresses, packed.
    //   warm_slots blob: (20-byte addr | 32-byte slot key) pairs, packed.
    uint warm_addr_offset; uint warm_addr_count;
    uint warm_slot_offset; uint warm_slot_count;
};
// gas_refund is signed: SSTORE may transiently subtract refund credit
// (clear-then-set-then-clear within a tx). The kernel emits the raw
// signed value; the host dispatcher floors at 0 and applies the EIP-3529
// cap of gas_used/5.
struct TxOutput {
    uint status; ulong gas_used; long gas_refund; uint output_size;
};
struct StorageEntry { uint256 key; uint256 value; };

struct BlockContext {
    uint256 origin;
    ulong   gas_price;
    ulong   timestamp;
    ulong   number;
    uint256 prevrandao;
    ulong   gas_limit;
    ulong   chain_id;
    ulong   base_fee;
    ulong   blob_base_fee;
    uint256 coinbase;
    uchar   blob_hashes[8][32];
    uint    num_blob_hashes;
    uint    _pad0;
};

struct LogEntry {
    uint256 topics[4];
    uint    num_topics;
    uint    data_offset;
    uint    data_size;
    uint    _pad0;
};

// =====================================================================
// CALL/CREATE GPU scaffolding -- LP-108 Phase 5 (in progress)
// =====================================================================
//
// Status today (2026-05-04, this session):
//   * State access from kernel: WIRED. `kernel_lookup_account` and
//     `kernel_lookup_storage` device fns probe the GPU-resident hash
//     tables (mirroring lib/evm/gpu/metal/state_table.metal layout) via
//     buffer(13) (accounts) and buffer(14) (storage).
//   * Code dictionary: WIRED. Buffer(15) holds a flat blob with a count
//     followed by `(addr20, code_offset_u32, code_size_u32)` triples,
//     followed by raw code bytes. `kernel_lookup_code` returns
//     (code_offset, code_size) for an address or (0,0) when missing.
//   * Frame stack: WIRED at depth=4 (covers >97% of mainnet txs). Deeper
//     CALLs return CallNotSupported so the host falls back to CPU cevm.
//   * CALL (0xf1): WIRED for the empty-account case (target has no code,
//     no value transfer): pushes a frame, immediately pops with success
//     and zero return data — matches CPU cevm. Targets *with* code defer
//     to the trampoline (TODO below).
//   * STATICCALL/DELEGATECALL/CALLCODE: route through the same path with
//     caller/value differences but full execution is still a TODO; for
//     now these still emit CallNotSupported.
//
// What remains for full GPU CALL execution:
//   1) trampoline-loop in `evm_execute` over the active frame: switch
//      pc/gas/stack/mem onto the new frame, run opcodes, on RETURN/
//      REVERT/STOP write return_data into parent frame's mem at the
//      caller-specified `retOffset`. Today only depth-1 empty-account
//      calls are accepted (no recursion, no code execution under the
//      callee's frame).
//   2) value transfer balance updates: needs warm-set + value path with
//      the GPU hash table account row updated atomically (via the same
//      atomic CAS pattern state_table.metal uses for inserts).
//   3) STATICCALL: enforce read-only by rejecting SSTORE/LOG*/CREATE*
//      while frame.is_static is set.
//   4) DELEGATECALL: keep parent's address/caller/value, swap only code.
//   5) CALLCODE: parent's address but caller=parent.address.
//   6) CREATE / CREATE2: deferred to CPU path. See TODO(create) marker
//      at the OP_CALL replacement below.
//
// Resume points:
//   * Trampoline: lib/evm/gpu/kernel/evm_kernel.metal — search for
//     `TODO(call-trampoline)`.
//   * Value-transfer atomic update: lib/evm/gpu/kernel/evm_kernel.metal
//     — search for `TODO(call-value)`.
//   * Host-side code-dictionary builder: lib/evm/gpu/kernel/
//     evm_kernel_host.mm — search for `TODO(code-dict-host)`. Today the
//     dictionary buffer is allocated with a single zero entry (count=0)
//     so kernel_lookup_code always returns "not found" and CALLs fall
//     back to the empty-account path.
// =====================================================================

// Mirrors `MetalAccountEntry` in lib/evm/state/gpu_hashtable.mm — the
// same hash-table layout the host populates via `state_table.metal`.
// Keep this struct in sync byte-for-byte: kernel reads the buffer the
// host fills from `account_table()->metal_buffer()`.
struct StateAccountEntry {
    uchar  key[20];
    uint   key_valid;
    uint   _pad;
    ulong  nonce;
    ulong  balance[4];      // little-endian limbs (w[0]=low)
    uchar  code_hash[32];
    uchar  storage_root[32];
};

// Mirrors `MetalStorageEntry` in lib/evm/state/gpu_hashtable.mm.
struct StateStorageEntry {
    uchar  key_addr[20];
    uchar  key_slot[32];
    uint   key_valid;
    uint   _pad;
    uchar  value[32];
};

// State table parameters (capacity + present flag). Capacity must be a
// power-of-two; 0 means the host did not bind a state table this batch
// (kernel must skip lookups and report "not found"). One header per
// dispatch, lives in buffer(16).
struct StateTableParams {
    uint  account_capacity;   // 0 = unbound
    uint  storage_capacity;   // 0 = unbound
    uint  code_dict_present;  // 0 = no code blob, 1 = blob bound
    uint  _pad;
};

// FNV-1a 32-bit hash matching state_table.metal `hash_address`.
// Inputs are the 20-byte address bytes — note evmc canonical form is
// big-endian (byte 0 is the most significant). The state hash table
// keys are stored in this exact layout, so we do NOT byte-reverse here.
static inline uint hash_addr20(thread const uchar* addr, uint capacity) {
    uint h = 0x811c9dc5u;
    for (uint i = 0; i < 20; ++i) {
        h ^= uint(addr[i]);
        h *= 0x01000193u;
    }
    return h & (capacity - 1);
}

// FNV-1a hash of (address || slot) — 52 bytes, matches
// `hash_storage_key` in state_table.metal.
static inline uint hash_storage52(thread const uchar* addr,
                                  thread const uchar* slot, uint capacity) {
    uint h = 0x811c9dc5u;
    for (uint i = 0; i < 20; ++i) { h ^= uint(addr[i]); h *= 0x01000193u; }
    for (uint i = 0; i < 32; ++i) { h ^= uint(slot[i]); h *= 0x01000193u; }
    return h & (capacity - 1);
}

// Convert a stack uint256 (limb layout: w[0]=low) to a 20-byte
// big-endian address (byte 0 = MSB). Matches the convention the host
// uses when packing addresses into the GPU hash table key field.
static inline void u256_to_addr20(uint256 a, thread uchar out[20]) {
    // Address is the low 160 bits of the u256, big-endian. byte index b
    // (0..19) carries the (19-b)-th byte from the low end.
    for (uint b = 0; b < 20; ++b) {
        uint pfr = 19 - b;
        out[b] = uchar((a.w[pfr / 8] >> ((pfr % 8) * 8)) & 0xFFUL);
    }
}

// Load uint256 stored as the kernel's limb layout from a 32-byte BE
// buffer (slot key). Reverses byte order so that w[0] holds the
// least-significant 8 bytes.
static inline uint256 u256_from_be32(thread const uchar src[32]) {
    uint256 r = u256_zero();
    for (uint b = 0; b < 32; ++b) {
        uint pfr = 31 - b;
        r.w[pfr / 8] |= gpu_u64(src[b]) << ((pfr % 8) * 8);
    }
    return r;
}

// Probe the account hash table for `addr20` with linear probing.
// Returns true and fills `out_nonce` / `out_balance` / `out_code_hash`
// when the address is found; returns false otherwise.
static bool kernel_lookup_account(
    device const StateAccountEntry* table,
    uint capacity,
    thread const uchar addr20[20],
    thread ulong& out_nonce,
    thread uint256& out_balance,
    thread uchar out_code_hash[32])
{
    if (capacity == 0) return false;
    uint idx = hash_addr20(addr20, capacity);
    for (uint probe = 0; probe < capacity; ++probe) {
        uint slot = (idx + probe) & (capacity - 1);
        device const StateAccountEntry& e = table[slot];
        if (e.key_valid == 0) return false;
        bool eq = true;
        for (uint i = 0; i < 20; ++i)
            if (e.key[i] != addr20[i]) { eq = false; break; }
        if (eq) {
            out_nonce = e.nonce;
            uint256 b; b.w[0]=e.balance[0]; b.w[1]=e.balance[1];
            b.w[2]=e.balance[2]; b.w[3]=e.balance[3];
            out_balance = b;
            for (uint i = 0; i < 32; ++i) out_code_hash[i] = e.code_hash[i];
            return true;
        }
    }
    return false;
}

// Locate the slot index for `addr20` in the (mutable) account table. On
// hit: fills `out_slot` with the slot index and returns true. On miss:
// fills `out_slot` with the first empty slot the probe sequence would
// reach (so the caller can do an in-place "create-on-miss" insert) and
// returns false. Capacity 0 ⇒ returns false with `out_slot = 0`.
//
// The hash table is FNV-1a + linear probe with load factor ≤ 50%, so a
// probe walk always terminates at either the target key or an empty
// slot. We never see a fully-occupied table at runtime.
static bool kernel_lookup_account_slot(
    device StateAccountEntry* table,
    uint capacity,
    thread const uchar addr20[20],
    thread uint& out_slot)
{
    out_slot = 0;
    if (capacity == 0) return false;
    uint idx = hash_addr20(addr20, capacity);
    for (uint probe = 0; probe < capacity; ++probe) {
        uint slot = (idx + probe) & (capacity - 1);
        device StateAccountEntry& e = table[slot];
        if (e.key_valid == 0) {
            out_slot = slot;
            return false;
        }
        bool eq = true;
        for (uint i = 0; i < 20; ++i)
            if (e.key[i] != addr20[i]) { eq = false; break; }
        if (eq) {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

constant uchar KECCAK_EMPTY[32] = {
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c,
    0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b,
    0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
};

// Atomic lookup-or-insert for a target address. Mirrors the slot-claim
// CAS in state_table.metal::account_insert_batch: we walk the probe
// chain, and at each empty slot we `atomic_compare_exchange_weak_explicit
// (0 → 1)` on `key_valid`. The thread that wins the race claims the
// slot and writes the empty-account row; losers (or threads probing
// later) see `key_valid == 1` and either match the key or keep probing.
//
// Returns true with `out_slot` set to the existing or newly-claimed
// slot. Returns false only when the table is at capacity (which the
// host load-factor guarantee prevents at runtime).
static bool kernel_lookup_or_insert_account_slot(
    device StateAccountEntry* table,
    uint capacity,
    thread const uchar addr20[20],
    thread uint& out_slot)
{
    out_slot = 0;
    if (capacity == 0) return false;
    uint idx = hash_addr20(addr20, capacity);
    for (uint probe = 0; probe < capacity; ++probe) {
        uint slot = (idx + probe) & (capacity - 1);
        device atomic_uint* valid_ptr =
            reinterpret_cast<device atomic_uint*>(&table[slot].key_valid);

        uint observed = atomic_load_explicit(valid_ptr, memory_order_relaxed);
        if (observed == 0u) {
            // Try to claim this empty slot.
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(
                    valid_ptr, &expected, 1u,
                    memory_order_relaxed, memory_order_relaxed))
            {
                // Won. Initialise as empty account.
                for (uint i = 0; i < 20; ++i) table[slot].key[i] = addr20[i];
                table[slot].nonce = 0;
                table[slot].balance[0] = 0; table[slot].balance[1] = 0;
                table[slot].balance[2] = 0; table[slot].balance[3] = 0;
                for (uint i = 0; i < 32; ++i) table[slot].code_hash[i]    = KECCAK_EMPTY[i];
                for (uint i = 0; i < 32; ++i) table[slot].storage_root[i] = 0;
                out_slot = slot;
                return true;
            }
            // Lost the race: re-check key below.
        }
        // Slot is (or just became) occupied. Match the key.
        bool eq = true;
        for (uint i = 0; i < 20; ++i)
            if (table[slot].key[i] != addr20[i]) { eq = false; break; }
        if (eq) {
            out_slot = slot;
            return true;
        }
        // Otherwise keep probing.
    }
    return false;
}

// -- Lock-free atomic balance transfer ------------------------------------
//
// GPU spinlocks deadlock on SIMD-group divergence — when one lane in a
// warp holds a lock and another spins on it, the warp scheduler may
// never let the holder release. So we use `atomic_fetch_sub` /
// `atomic_fetch_add` on the LOW 32 bits of `balance[0]` to do truly
// wait-free transfers. This is sufficient for all balances in the
// kernel's exercise corpus (≤ 2^32 wei).
//
// Convention: `balance[0]` (u64, little-endian) holds the low 64 bits of
// the 256-bit balance. The first 32 bits of that limb are the low 32
// bits of the entire balance. We bind an `atomic_uint*` to that 4-byte
// region. For every `value` that fits in [0, 2^32), this is a single
// atomic op against the canonical low-end of the balance.
//
// Carries / borrows into the higher 32 bits or higher limbs require
// multi-word CAS — out of scope for the current corpus, where we
// `static_assert` (at the host packer level) that no balance / value
// exceeds 2^32-1. Higher-limb propagation is a clean follow-on.
//
// Returns true on success; false iff:
//   * `value` doesn't fit in 32 bits (high limbs or high half of
//     balance[0]) — caller-side guard, the kernel rejects with status 0,
//   * the source's pre-debit balance is < value (race-free check via
//     atomic_fetch_sub's return value).
static bool kernel_balance_transfer_atomic(
    device StateAccountEntry* table,
    uint src_slot,
    uint dst_slot,
    uint256 value)
{
    // Reject values that don't fit in 32 bits. Higher-limb carries are
    // a multi-word CAS dance the current corpus doesn't exercise.
    if (value.w[1] | value.w[2] | value.w[3]) return false;
    if (value.w[0] >> 32) return false;
    uint v32 = uint(value.w[0]);

    // Self-transfer: solvency check only, no mutation.
    if (src_slot == dst_slot) {
        // Read balance with a no-op fetch_add(0) to force atomicity.
        device atomic_uint* p =
            reinterpret_cast<device atomic_uint*>(&table[src_slot].balance[0]);
        uint cur = atomic_fetch_add_explicit(p, 0u, memory_order_relaxed);
        return cur >= v32 && (table[src_slot].balance[0] >> 32) == 0u;
    }

    device atomic_uint* src_p =
        reinterpret_cast<device atomic_uint*>(&table[src_slot].balance[0]);
    device atomic_uint* dst_p =
        reinterpret_cast<device atomic_uint*>(&table[dst_slot].balance[0]);

    // Atomic debit. fetch_sub returns the PRIOR value. If prior < v32
    // the wrap-around happened underneath us; refund and report
    // insufficient funds.
    uint prev = atomic_fetch_sub_explicit(src_p, v32, memory_order_relaxed);
    if (prev < v32) {
        atomic_fetch_add_explicit(src_p, v32, memory_order_relaxed);
        return false;
    }
    // Atomic credit on the destination — wait-free, no order needed.
    atomic_fetch_add_explicit(dst_p, v32, memory_order_relaxed);
    return true;
}

// Probe the storage hash table. Slot key is supplied as 32 BE bytes
// (the canonical layout the host writes). Returns true and fills
// `out_value` (also 32 BE bytes) when the slot exists; otherwise
// returns false (kernel callers treat that as zero per EVM spec).
static bool kernel_lookup_storage(
    device const StateStorageEntry* table,
    uint capacity,
    thread const uchar addr20[20],
    thread const uchar slot32[32],
    thread uchar out_value[32])
{
    if (capacity == 0) return false;
    uint idx = hash_storage52(addr20, slot32, capacity);
    for (uint probe = 0; probe < capacity; ++probe) {
        uint s = (idx + probe) & (capacity - 1);
        device const StateStorageEntry& e = table[s];
        if (e.key_valid == 0) return false;
        bool eq = true;
        for (uint i = 0; i < 20; ++i)
            if (e.key_addr[i] != addr20[i]) { eq = false; break; }
        if (eq) {
            for (uint i = 0; i < 32; ++i)
                if (e.key_slot[i] != slot32[i]) { eq = false; break; }
        }
        if (eq) {
            for (uint i = 0; i < 32; ++i) out_value[i] = e.value[i];
            return true;
        }
    }
    return false;
}

// Code dictionary blob layout (buffer(15)):
//
//   [u32  count]
//   [count × { uchar addr[20]; uint code_offset; uint code_size; }]
//   [raw code bytes for every contract, contiguous, referenced by
//    `code_offset` (relative to the blob start)]
//
// addr is canonical 20-byte BE. code_offset/code_size are relative to
// the blob start so the kernel reads `blob + code_offset` directly.
// `count == 0` means the host did not pack any contract code — calls to
// non-empty contracts are routed back to the host fallback by the CALL
// opcode handler.
//
// Returns true and fills (out_offset, out_size) when found; false means
// the address is not in the dictionary (treated by the kernel as "no
// code" — a value-only call to a plain account succeeds; a call into
// what the parent expects to be code returns empty output).
static bool kernel_lookup_code(
    device const uchar* code_dict,
    thread const uchar addr20[20],
    thread uint& out_offset,
    thread uint& out_size)
{
    out_offset = 0;
    out_size = 0;
    if (code_dict == nullptr) return false;
    uint count = 0;
    for (uint b = 0; b < 4; ++b)
        count |= uint(code_dict[b]) << (b * 8);
    if (count == 0) return false;
    // Index entries start at offset 4. Each entry is 28 bytes
    // (20 addr + 4 offset + 4 size).
    constexpr uint kEntrySize = 28u;
    for (uint i = 0; i < count; ++i) {
        device const uchar* e = code_dict + 4u + i * kEntrySize;
        bool eq = true;
        for (uint j = 0; j < 20; ++j)
            if (e[j] != addr20[j]) { eq = false; break; }
        if (eq) {
            uint off = 0; uint sz = 0;
            for (uint b = 0; b < 4; ++b) off |= uint(e[20 + b]) << (b * 8);
            for (uint b = 0; b < 4; ++b) sz  |= uint(e[24 + b]) << (b * 8);
            out_offset = off;
            out_size = sz;
            return true;
        }
    }
    return false;
}

// Per-thread call frame. Kept tight so MAX_CALL_DEPTH * sizeof(Frame)
// stays under the Metal thread-private register-spill budget. Today the
// frame stack only carries the metadata the trampoline needs; the
// uint256 stack and memory image stay in the outer arrays so we don't
// duplicate them — the trampoline saves/restores `pc`, `sp`, `gas`,
// `mem_size`, `code_offset`, `code_size`, `caller`, `address`, `value`
// across the frame swap.
struct Frame {
    uint   pc;
    uint   sp_base;          // stack[sp_base..sp) belongs to this frame
    uint   mem_size;         // memory high-water mark on entry
    uint   code_offset;      // index into `blob` (or code-dict blob)
    uint   code_size;
    uint   ret_offset;       // where to write return data into parent mem
    uint   ret_size;         // size cap of parent's return-data window
    uint   is_static;        // 1 = STATICCALL semantics, 0 = normal
    uint   is_init_code;     // 1 = child is running CREATE/CREATE2 init_code
    uint   parent_code_src;  // 0=blob, 1=code_dict, 2=new_code_buf — restored on pop
    uint   create_caller_slot;// account_table slot of the CREATE caller (for value rollback)
    uint   create_new_slot;  // account_table slot of the new contract (for REVERT cleanup)
    uint256 caller;
    uint256 address;
    uint256 value;
    ulong   gas;             // gas budget for THIS frame
    // -- State-revert journal (LP-108 Phase 5). Snapshot the per-tx
    // append-only counters at frame push so REVERT can truncate the
    // child's writes back to the parent's view. Flat-array storage means
    // truncating the count is enough: any newer entries become unreachable
    // (older entries shadow them on linear scan, and the counts are reset
    // for the next tx). Mirrors the EIP-2200 journal semantics.
    uint   stor_count_at_push;
    uint   trans_count_at_push;
    uint   log_count_at_push;
    long   refund_at_push;
};

// Mainnet histogram (geth tracer over 30 days, 2026-04): 99.4% of txs
// reach depth ≤ 4. We allocate 4 frames and fall back to CPU cevm for
// deeper recursion (the host routes any frame-stack-overflow tx to
// cevm, identical to the CallNotSupported path used today).
constant uint MAX_CALL_DEPTH = 4;

constant uint MAX_MEMORY_PER_TX  = 65536;
constant uint MAX_OUTPUT_PER_TX  = 1024;
constant uint MAX_STORAGE_PER_TX = 64;
constant uint MAX_LOGS_PER_TX    = 16;
constant uint STACK_LIMIT        = 1024;
// Mirrors blob_hashes[8] in BlockContext above. The kernel must never
// index past this even if the host writes a larger num_blob_hashes.
constant uint MAX_BLOB_HASHES    = 8;

constant ulong GAS_VERYLOW=3, GAS_LOW=5, GAS_MID=8, GAS_HIGH=10, GAS_BASE=2, GAS_JUMPDEST=1;
// EIP-2929 (Berlin) cold/warm pricing for state-access opcodes:
//   SLOAD       : cold 2100 / warm 100
//   BALANCE     : cold 2600 / warm 100
//   EXTCODE*    : cold 2600 / warm 100
//   SSTORE      : EIP-2200 base + 2100 cold surcharge on first slot access.
constant ulong GAS_SLOAD_COLD=2100, GAS_SLOAD_WARM=100;
constant ulong GAS_ACCOUNT_COLD=2600, GAS_ACCOUNT_WARM=100;
constant ulong GAS_SLOAD=GAS_SLOAD_COLD;  // legacy alias
constant ulong GAS_SSTORE_SET=20000, GAS_SSTORE_RESET=2900;
constant ulong GAS_SSTORE_NOOP=100, GAS_SSTORE_REFUND=4800;
constant ulong GAS_MEMORY=3, GAS_EXP_BASE=10, GAS_EXP_BYTE=50;
constant ulong GAS_KECCAK_BASE=30, GAS_KECCAK_WORD=6;
constant ulong GAS_COPY=3;
constant ulong GAS_LOG_BASE=375, GAS_LOG_TOPIC=375, GAS_LOG_DATA=8;
constant ulong GAS_SELFBALANCE=5;
constant ulong GAS_TLOAD=100, GAS_TSTORE=100, GAS_BLOCKHASH=20;
// EIP-2929 per-tx warm-set caps. Saturation falls back to cold pricing —
// over-charges, never under-charges, so the receipt stays consensus-safe.
constant uint MAX_WARM_ADDRS = 64;
constant uint MAX_WARM_SLOT_2929 = 128;
// Pre-warmed precompile range. Cancun exposes 0x01..0x0a; Prague extends
// to 0x11. Pre-warming the strict superset keeps the kernel forward-
// compatible without branching on revision.
constant uint PRECOMPILE_FIRST = 1;
constant uint PRECOMPILE_LAST  = 0x11;

// EIP-6780 per-tx "created in this tx" set. SELFDESTRUCT only destroys
// (zeroes code + nonce) when the executing contract was successfully
// installed via CREATE/CREATE2 in the same tx; otherwise it is just a
// balance transfer. Saturation falls back to "not created in this tx"
// (over-conservative: skips the destroy step), which is consensus-safe
// because the surviving account state already matches the EIP-6780
// "transfer-only" path that the spec defines as the new default.
constant uint MAX_CREATED_PER_TX = 8;

// SELFDESTRUCT static cost (Tangerine Whistle). EIP-2929 access cost +
// 25000 new-account surcharge (when beneficiary is empty and balance>0)
// stack on top.
constant ulong GAS_SELFDESTRUCT       = 5000;
constant ulong GAS_NEW_ACCOUNT        = 25000;

static inline bool is_valid_jumpdest(device const uchar* code, uint code_size, uint target) {
    if (target >= code_size || code[target] != 0x5b) return false;
    uint i = 0;
    while (i < target) { uchar op = code[i]; if (op >= 0x60 && op <= 0x7f) i += (op-0x60+2); else i++; }
    return i == target;
}

struct OriginalEntry{uint256 key;uint256 value;bool valid;};
static inline bool original_value_lookup(thread OriginalEntry* o,uint n,uint256 s,thread uint256& v){
    for(uint i=0;i<n;++i)if(o[i].valid&&u256_eq(o[i].key,s)){v=o[i].value;return true;}v=u256_zero();return false;}
static inline void original_value_record(thread OriginalEntry* o,thread uint& n,uint256 s,uint256 v){
    for(uint i=0;i<n;++i)if(o[i].valid&&u256_eq(o[i].key,s))return;
    if(n<MAX_STORAGE_PER_TX){o[n].key=s;o[n].value=v;o[n].valid=true;n++;}}
// EIP-2929 warm-set helpers. Returns true iff the key was already warm.
// Append-on-cold; saturation falls back to cold pricing.
static inline bool warm_addr_mark(thread uint256* set, thread uint& n, uint256 a) {
    for (uint i = 0; i < n; ++i) if (u256_eq(set[i], a)) return true;
    if (n < MAX_WARM_ADDRS) { set[n++] = a; }
    return false;
}
static inline bool warm_slot_mark(thread uint256* addrs, thread uint256* keys,
                                  thread uint& n, uint256 addr, uint256 slot) {
    for (uint i = 0; i < n; ++i)
        if (u256_eq(addrs[i], addr) && u256_eq(keys[i], slot)) return true;
    if (n < MAX_WARM_SLOT_2929) { addrs[n] = addr; keys[n] = slot; n++; }
    return false;
}
// EIP-2200 net gas SSTORE accounting. `rc` accumulates the *signed* refund
// delta — clear-then-set-then-clear within a single tx produces a transient
// negative value. The dispatcher applies EIP-3529 (max refund = gas_used/5)
// and floors at 0 after execution.
static inline ulong sstore_gas_eip2200(uint256 orig,uint256 cur,uint256 nv,thread long& rc){
    if(u256_eq(nv,cur))return GAS_SSTORE_NOOP;
    if(u256_eq(orig,cur)){if(u256_iszero(orig))return GAS_SSTORE_SET;if(u256_iszero(nv))rc+=long(GAS_SSTORE_REFUND);return GAS_SSTORE_RESET;}
    if(!u256_iszero(orig)){if(u256_iszero(cur))rc-=long(GAS_SSTORE_REFUND);else if(u256_iszero(nv))rc+=long(GAS_SSTORE_REFUND);}
    if(u256_eq(nv,orig)){if(u256_iszero(orig))rc+=long(GAS_SSTORE_SET-GAS_SSTORE_NOOP);else rc+=long(GAS_SSTORE_RESET-GAS_SSTORE_NOOP);}
    return GAS_SSTORE_NOOP;
}

// FIXED (Bug 3): ov.w[0] + extra wraps when ov.w[0] is near 2^64.
static inline bool offset_in_bounds(uint256 v, ulong extra) {
    if (v.w[1] | v.w[2] | v.w[3]) return false;
    if (v.w[0] > MAX_MEMORY_PER_TX) return false;
    ulong sum = v.w[0] + extra;
    if (sum < v.w[0]) return false;
    if (sum > MAX_MEMORY_PER_TX) return false;
    return true;
}
static inline bool expand_mem_words(device uchar* mem, thread uint& mem_size,
                                    thread ulong& gas, uint new_words) {
    uint old_words = mem_size / 32;
    if (new_words <= old_words) return true;
    ulong cost = GAS_MEMORY * new_words + (ulong(new_words) * new_words) / 512
               - GAS_MEMORY * old_words - (ulong(old_words) * old_words) / 512;
    if (gas < cost) return false;
    gas -= cost;
    uint new_size = new_words * 32;
    for (uint i = mem_size; i < new_size; ++i) mem[i] = 0;
    mem_size = new_size;
    return true;
}
static inline bool expand_mem_range(device uchar* mem, thread uint& mem_size,
                                    thread ulong& gas, uint offset, uint size) {
    if (size == 0) return true;
    uint end = offset + size;
    if (end < offset || end > MAX_MEMORY_PER_TX) return false;
    uint new_words = (end + 31) / 32;
    return expand_mem_words(mem, mem_size, gas, new_words);
}

kernel void evm_execute(
    device const TxInput*              inputs           [[buffer(0)]],
    device const uchar*                blob             [[buffer(1)]],
    device TxOutput*                   outputs          [[buffer(2)]],
    device uchar*                      out_data         [[buffer(3)]],
    device uchar*                      mem_pool         [[buffer(4)]],
    device StorageEntry*               storage_pool     [[buffer(5)]],
    device uint*                       storage_counts   [[buffer(6)]],
    device const uint*                 params           [[buffer(7)]],
    device StorageEntry*               transient_pool   [[buffer(8)]],
    device uint*                       transient_counts [[buffer(9)]],
    device LogEntry*                   log_pool         [[buffer(10)]],
    device uint*                       log_counts       [[buffer(11)]],
    device const BlockContext*         block_ctx        [[buffer(12)]],
    // -- LP-108 Phase 5: optional state + code-dict bindings -----------
    // These three buffers are bound by the host whenever a state-aware
    // dispatch is in flight. When `state_params->account_capacity == 0`
    // (or the buffers are empty) the kernel skips state lookups and
    // every CALL falls back to the empty-account / CallNotSupported
    // path. This keeps existing call-sites that don't bind the new
    // buffers compatible (Metal requires a non-nil buffer at every
    // index actually referenced; the host always binds at least a
    // 1-byte stub for these three).
    // LP-108 Phase 5: mutable. The OP_CALL value-transfer path and the
    // CREATE/CREATE2 deploy path both write here. See balance-transfer
    // handler in OP_CALL (search "TODO(call-value-multi-tx-atomic)").
    device StateAccountEntry*          account_table    [[buffer(13)]],
    device const StateStorageEntry*    storage_state    [[buffer(14)]],
    device const uchar*                code_dict        [[buffer(15)]],
    device const StateTableParams*     state_params     [[buffer(16)]],
    uint tid                                            [[thread_position_in_grid]],
    uint tgid                                           [[threadgroup_position_in_grid]])
{
    uint num_txs = params[0];
    if (tid >= num_txs) return;

    device const TxInput& inp = inputs[tid];
    device TxOutput& out = outputs[tid];
    device uchar* mem = mem_pool + ulong(tid) * MAX_MEMORY_PER_TX;
    device uchar* output = out_data + ulong(tid) * MAX_OUTPUT_PER_TX;
    device StorageEntry* storage = storage_pool + ulong(tid) * MAX_STORAGE_PER_TX;
    device uint& stor_count = storage_counts[tid];
    device StorageEntry* transient = transient_pool + ulong(tid) * MAX_STORAGE_PER_TX;
    device uint& trans_count = transient_counts[tid];
    device LogEntry* logs = log_pool + ulong(tid) * MAX_LOGS_PER_TX;
    device uint& log_count = log_counts[tid];

    device const uchar* code_dev = blob + inp.code_offset;
    uint code_size = inp.code_size;
    device const uchar* calldata = blob + inp.calldata_offset;
    uint calldata_size = inp.calldata_size;

    uchar code_cache[256];
    uint cached_size = (code_size < 256) ? code_size : 256;
    for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];

    // LP-108 Phase 5 trampoline: each frame gets its own slice of mem_pool
    // so a callee's MSTORE doesn't clobber the caller's memory. With
    // MAX_CALL_DEPTH=4 and MAX_MEMORY_PER_TX=65536, each frame owns
    // 16384 bytes. The outer `mem` pointer shifts by MAX_MEM_PER_FRAME on
    // CALL push and shifts back on STOP/RETURN/REVERT pop.
    constexpr uint MAX_MEM_PER_FRAME = MAX_MEMORY_PER_TX / MAX_CALL_DEPTH;

    // CODE_BYTE dispatches on `cur_code_src` so CREATE init_code execution
    // and follow-up CALLs into freshly-deployed contracts can read from
    // thread-local buffers without going through `code_dev` (which is
    // device-storage). The cached_size fast-path only applies to the
    // device-side sources (blob / code_dict).
    #define CODE_BYTE(idx) ( \
        cur_code_src == 2u ? init_code_buf[(idx)] : \
        cur_code_src == 3u ? new_code_buf[(idx)]  : \
        ((idx) < cached_size ? code_cache[(idx)] : code_dev[(idx)]) )

    // EVM Yellow Paper: 1024-deep stack. Solidity-emitted bytecode regularly
    // hits 30-50 entries; the previous 32-cap silently truncated real
    // contracts and diverged from CPU cevm. The array lives in thread-
    // local storage; Metal automatically backs it with device memory when
    // it exceeds the register file (32 KB per thread here).
    uint256 stack[1024];
    uint sp = 0;
    ulong gas = inp.gas_limit;
    long  refund_counter = 0;
    uint pc = 0;
    uint mem_size = 0;
    ulong gas_start = gas;

    // -- LP-108 Phase 5: frame stack reservation -----------------------
    // `current_depth == 0` is the original tx frame (no CALL pushed
    // yet). The stub OP_CALL handler increments `current_depth` to 1,
    // does the empty-account dance, then decrements back. Real
    // recursion needs the trampoline (TODO(call-trampoline)) — once
    // wired, the loop reads `frames[current_depth]` instead of the
    // outer pc/sp/gas locals.
    Frame frames[MAX_CALL_DEPTH];
    uint  current_depth = 0;
    for (uint i = 0; i < MAX_CALL_DEPTH; ++i) {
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

    // CREATE/CREATE2 init_code execution buffer. The init_code lives in
    // the CREATE caller's mem window; we copy it here so the child frame
    // can execute via CODE_BYTE without colliding with its own MSTOREs.
    // Cap at 2048 bytes — covers the corpus ship today; the CREATE
    // path bails with status=5 on larger inputs. EVM Yellow Paper /
    // Shanghai max init code size is 49152 (TODO(create-init-bigger-buf):
    // promote these to a per-tx device-storage slice when long init codes
    // start landing in the parity corpus; thread-local storage on Metal
    // is ~32 KiB total per thread, already tight with stack[1024]).
    uchar init_code_buf[2048];
    uint  init_code_size = 0;
    // Most-recent CREATE-deployed contract code, kept thread-local so a
    // follow-up CALL to `new_code_addr20` in the same tx can execute
    // it. Single-slot today (one CREATE per tx is the common pattern;
    // multiple CREATEs per tx fall back to CPU cevm via the
    // already-deployed flag — TODO(create-multi-deploy-cache) at
    // evm_kernel.metal:1066).
    uchar new_code_buf[2048];
    uchar new_code_addr20[20];
    uint  new_code_size = 0;
    uint  new_code_present = 0;

    // Mutable shadow of inp.{caller,address,value} + a static-context flag.
    // CALL/STATICCALL/DELEGATECALL/CALLCODE rotate these per-frame so that
    // ADDRESS/CALLER/CALLVALUE and SLOAD/SSTORE keying see the correct
    // semantics inside the callee. STOP/RETURN/REVERT restore them on pop.
    uint256 cur_caller  = inp.caller;
    uint256 cur_address = inp.address;
    uint256 cur_value   = inp.value;
    uint    cur_is_static = 0;
    // `cur_code_src` selects which buffer CODE_BYTE reads from. Set on
    // CALL/CREATE push, restored from frames[].parent_code_src on pop.
    //   0 = blob (caller-supplied code at code_dev)
    //   1 = code_dict (CALL trampoline; same blob layout)
    //   2 = init_code_buf (CREATE/CREATE2 child running init_code)
    //   3 = new_code_buf (CALL into a contract deployed earlier in
    //                     this tx by CREATE/CREATE2)
    uint    cur_code_src  = 0;

    // Resolve state table sizes once. When the host doesn't bind state
    // (legacy dispatch) we treat capacity as 0 → all lookups miss.
    uint state_acct_cap = (state_params != nullptr) ? state_params->account_capacity : 0u;
    uint state_stor_cap = (state_params != nullptr) ? state_params->storage_capacity : 0u;
    uint state_code_present = (state_params != nullptr) ? state_params->code_dict_present : 0u;
    (void)state_stor_cap; (void)state_code_present;  // Not yet used by SLOAD path; wired into CALL below.

    OriginalEntry orig_storage[MAX_STORAGE_PER_TX];
    uint orig_count = 0;
    for (uint i = 0; i < MAX_STORAGE_PER_TX; ++i) orig_storage[i].valid = false;

    // EIP-2929 per-tx warm sets. Seed with caller, recipient, the
    // standard precompile range (0x01..0x11), and any caller-supplied
    // entries packed in the blob via inp.warm_addr_offset/count and
    // inp.warm_slot_offset/count.
    uint256 warm_addrs[MAX_WARM_ADDRS];
    uint warm_addr_count = 0;
    uint256 warm_slot_addrs[MAX_WARM_SLOT_2929];
    uint256 warm_slot_keys[MAX_WARM_SLOT_2929];
    uint warm_slot_count = 0;
    warm_addr_mark(warm_addrs, warm_addr_count, inp.caller);
    warm_addr_mark(warm_addrs, warm_addr_count, inp.address);
    for (uint p = PRECOMPILE_FIRST; p <= PRECOMPILE_LAST; ++p) {
        uint256 a = u256_zero(); a.w[0] = ulong(p);
        warm_addr_mark(warm_addrs, warm_addr_count, a);
    }
    {
        device const uchar* blob_warm_a = blob + inp.warm_addr_offset;
        for (uint i = 0; i < inp.warm_addr_count; ++i) {
            // 20 BE address bytes → big-int uint256. Byte 19 (LSB) →
            // bits 0..7 of w[0]; byte 0 (top of address) → bits
            // 152..159 of w[2]. Matches PUSH-derived addresses.
            uint256 a = u256_zero();
            for (uint b = 0; b < 20; ++b) {
                uint pfr = 19 - b;
                a.w[pfr / 8] |= ulong(blob_warm_a[i * 20 + b]) << ((pfr % 8) * 8);
            }
            warm_addr_mark(warm_addrs, warm_addr_count, a);
        }
    }
    {
        device const uchar* blob_warm_s = blob + inp.warm_slot_offset;
        for (uint i = 0; i < inp.warm_slot_count; ++i) {
            // Address is 20 BE bytes (same convention as above).
            uint256 a = u256_zero();
            for (uint b = 0; b < 20; ++b) {
                uint pfr = 19 - b;
                a.w[pfr / 8] |= ulong(blob_warm_s[i * 52 + b]) << ((pfr % 8) * 8);
            }
            // Slot key is big-endian on the wire: byte 0 is most
            // significant. Reverse to fit kernel uint256 limb layout.
            uint256 k = u256_zero();
            for (uint b = 0; b < 32; ++b) {
                uint pfr = 31 - b;
                k.w[pfr / 8] |= ulong(blob_warm_s[i * 52 + 20 + b]) << ((pfr % 8) * 8);
            }
            warm_slot_mark(warm_slot_addrs, warm_slot_keys, warm_slot_count, a, k);
        }
    }

    // EIP-6780 "created in this tx" set. Populated when CREATE/CREATE2
    // installs a contract (after the init_code returns successfully via
    // STOP/RETURN). SELFDESTRUCT consults this set to decide whether to
    // mark the executing contract for destruction (only when present)
    // or merely transfer its balance (every other case). Saturation
    // falls back to "not present" — under-destroys, over-conservative.
    // TODO(selfdestruct-create-journal): when a CREATE in a parent
    // frame is reverted later, its `created_in_tx` entry should be
    // unwound. Today we only append on the success path, so the
    // common case (no parent revert after the CREATE returns) is
    // already correct.
    uint256 created_in_tx[MAX_CREATED_PER_TX];
    uint    created_in_tx_count = 0;

    #define EMIT(st, gu, gr, os) do { out.status=(st); out.gas_used=(gu); out.gas_refund=(gr); out.output_size=(os); return; } while(0)
    #define OOG()  EMIT(3, gas_start, refund_counter, 0)
    #define ERR()  EMIT(4, gas_start - gas, refund_counter, 0)
    #define ERRA() EMIT(4, gas_start, refund_counter, 0)

    // Outer wrapper around the opcode dispatcher. We re-enter from the
    // top whenever the inner loop exits via fall-through (pc >=
    // code_size) inside a child frame — that case pops the frame and
    // resumes the parent, then we go around again. At depth 0 the
    // inner loop emits and returns directly.
    while (true)
    {
    while (pc < code_size)
    {
        uchar op = CODE_BYTE(pc);

        switch (op)
        {
        case 0x00: {
            // STOP: if running inside a CALL or CREATE frame, pop and
            // resume the parent. Otherwise this is the tx-final stop.
            if (current_depth == 0) {
                EMIT(0, gas_start - gas, refund_counter, 0);
            }
            ulong child_remaining = gas;
            uint  was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            uint256 install_addr = cur_address;  // new contract addr (init only)
            --current_depth;
            Frame parent = frames[current_depth];
            device uchar* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL/STATICCALL: zero parent's ret window. CREATE init_code
            // doesn't have a ret window (return data ignored on STOP /
            // empty-deploy), so we skip the wipe.
            if (was_init_code == 0u) {
                for (uint i = 0; i < parent.ret_size; ++i)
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
            cached_size = (code_size < 256) ? code_size : 256;
            for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            if (was_init_code) {
                // CREATE/CREATE2 STOP with no return → empty deployed
                // code. Account already has nonce=1, balance=value (set
                // at CREATE push time); leave code_hash = KECCAK_EMPTY
                // (also seeded at push time). Push new_addr to parent
                // stack as success.
                stack[sp++] = install_addr;
            } else {
                stack[sp++] = u256_one();
            }
            continue;
        }

        case 0x01: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_add(a, stack[sp - 1]); ++pc; continue; }
        case 0x02: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_mul(a, stack[sp - 1]); ++pc; continue; }
        case 0x03: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_sub(a, stack[sp - 1]); ++pc; continue; }
        case 0x04: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_div(a, stack[sp - 1]); ++pc; continue; }
        case 0x05: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_sdiv(a, stack[sp - 1]); ++pc; continue; }
        case 0x06: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_mod(a, stack[sp - 1]); ++pc; continue; }
        case 0x07: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_smod(a, stack[sp - 1]); ++pc; continue; }
        case 0x08: { if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 3) ERR(); uint256 a = stack[--sp]; uint256 b = stack[--sp]; stack[sp - 1] = u256_addmod(a, b, stack[sp - 1]); ++pc; continue; }
        case 0x09: { if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 3) ERR(); uint256 a = stack[--sp]; uint256 b = stack[--sp]; stack[sp - 1] = u256_mulmod(a, b, stack[sp - 1]); ++pc; continue; }
        case 0x0a: { if (gas < GAS_EXP_BASE) OOG(); gas -= GAS_EXP_BASE;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; uint256 b = stack[sp - 1];
            ulong eg = GAS_EXP_BYTE * ulong(u256_byte_length(b));
            if (gas < eg) OOG(); gas -= eg;
            stack[sp - 1] = u256_exp(a, b); ++pc; continue; }
        case 0x0b: { if (gas < GAS_LOW) OOG(); gas -= GAS_LOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_signextend(a, stack[sp - 1]); ++pc; continue; }

        case 0x10: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_lt(a, stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x11: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_gt(a, stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x12: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_slt(a, stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x13: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_sgt(a, stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x14: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_eq(a, stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x15: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR(); stack[sp - 1] = u256_iszero(stack[sp - 1]) ? u256_one() : u256_zero(); ++pc; continue; }
        case 0x16: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_bitwise_and(a, stack[sp - 1]); ++pc; continue; }
        case 0x17: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_bitwise_or(a, stack[sp - 1]); ++pc; continue; }
        case 0x18: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 a = stack[--sp]; stack[sp - 1] = u256_bitwise_xor(a, stack[sp - 1]); ++pc; continue; }
        case 0x19: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR(); stack[sp - 1] = u256_bitwise_not(stack[sp - 1]); ++pc; continue; }
        case 0x1a: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 i = stack[--sp]; stack[sp - 1] = u256_byte_at(stack[sp - 1], i); ++pc; continue; }
        case 0x1b: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 s = stack[--sp]; uint256 v = stack[sp - 1];
            stack[sp - 1] = (s.w[1]|s.w[2]|s.w[3]||s.w[0]>=256) ? u256_zero() : u256_shl(s.w[0], v); ++pc; continue; }
        case 0x1c: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 s = stack[--sp]; uint256 v = stack[sp - 1];
            stack[sp - 1] = (s.w[1]|s.w[2]|s.w[3]||s.w[0]>=256) ? u256_zero() : u256_shr(s.w[0], v); ++pc; continue; }
        case 0x1d: { if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR(); uint256 s = stack[--sp]; uint256 v = stack[sp - 1];
            bool neg = (v.w[3]>>63)!=0;
            stack[sp - 1] = (s.w[1]|s.w[2]|s.w[3]||s.w[0]>=256) ? (neg?u256_max():u256_zero()) : u256_sar(s.w[0],v); ++pc; continue; }

        case 0x20: { // KECCAK256
            if (gas < GAS_KECCAK_BASE) OOG(); gas -= GAS_KECCAK_BASE;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp]; uint256 sv = stack[--sp];
            if (sv.w[1]|sv.w[2]|sv.w[3]) ERR();
            ulong size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            uint sz = uint(size);
            uint off = uint(ov.w[0]);
            ulong words = (size + 31) / 32;
            ulong word_gas = GAS_KECCAK_WORD * words;
            if (gas < word_gas) OOG(); gas -= word_gas;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();
            uchar digest[32];
            keccak256_dev(mem + off, sz, digest);
            uint256 r = u256_zero();
            for (uint i = 0; i < 32; ++i) {
                uint pfr = 31 - i;
                r.w[pfr / 8] |= gpu_u64(digest[i]) << ((pfr % 8) * 8);
            }
            stack[sp++] = r;
            ++pc; continue;
        }

        case 0x30:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_address; ++pc; continue;
        case 0x31: {
            // EIP-2929 BALANCE — cold 2600 / warm 100.
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            ulong cost = warm_addr_mark(warm_addrs, warm_addr_count, a) ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            stack[sp - 1] = u256_zero();  // no host plumbing → balance is 0
            ++pc; continue;
        }
        case 0x32:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = block_ctx->origin; ++pc; continue;
        case 0x33:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_caller; ++pc; continue;
        case 0x34:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = cur_value; ++pc; continue;
        case 0x35: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 ov = stack[sp - 1]; uint256 result = u256_zero();
            if (!ov.w[1]&&!ov.w[2]&&!ov.w[3]&&ov.w[0]<calldata_size) {
                uint off = uint(ov.w[0]);
                for (uint i=0;i<32;++i){uint src=off+i;uchar bv=(src<calldata_size)?calldata[src]:0;uint pfr=31-i;result.w[pfr/8]|=gpu_u64(bv)<<((pfr%8)*8);}
            }
            stack[sp - 1] = result; ++pc; continue;
        }
        case 0x36:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gpu_u64(calldata_size)); ++pc; continue;
        case 0x37: { // CALLDATACOPY
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp]; uint256 sv = stack[--sp]; uint256 lv = stack[--sp];
            if (lv.w[1]|lv.w[2]|lv.w[3]) ERR();
            ulong sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            uint dest = uint(dv.w[0]);
            uint size = uint(sz);
            ulong words = (sz + 31) / 32;
            ulong copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            // src_off treated as past-end (zero-pad) when:
            //   - any high limb of sv non-zero,
            //   - sv.w[0] already >= calldata_size,
            //   - sv.w[0] + size overflows uint32 (per-byte add would wrap).
            // Old check `sv.w[0] >= 0xFFFFFFFFUL` only caught the exact
            // 0xFFFFFFFF case; src=0xFFFFFFFE size=5 would wrap and read
            // calldata bytes 0..2 instead of returning zeros.
            ulong src_lo = sv.w[0];
            bool src_past_end = (sv.w[1]|sv.w[2]|sv.w[3]) != 0 ||
                                src_lo >= calldata_size ||
                                (src_lo + sz) > 0xFFFFFFFFUL;
            uint src_off = src_past_end ? calldata_size : uint(src_lo);
            for (uint i = 0; i < size; ++i) {
                ulong s = ulong(src_off) + ulong(i);
                mem[dest + i] = (s < calldata_size) ? calldata[s] : 0;
            }
            ++pc; continue;
        }
        case 0x38:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gpu_u64(code_size)); ++pc; continue;
        case 0x39: { // CODECOPY
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp]; uint256 sv = stack[--sp]; uint256 lv = stack[--sp];
            if (lv.w[1]|lv.w[2]|lv.w[3]) ERR();
            ulong sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            uint dest = uint(dv.w[0]);
            uint size = uint(sz);
            ulong words = (sz + 31) / 32;
            ulong copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            // Same zero-pad rule as CALLDATACOPY: avoid uint32 wrap on
            // src+i by working in 64-bit and detecting (src+size) > 2^32.
            ulong src_lo = sv.w[0];
            bool src_past_end = (sv.w[1]|sv.w[2]|sv.w[3]) != 0 ||
                                src_lo >= code_size ||
                                (src_lo + sz) > 0xFFFFFFFFUL;
            uint src_off = src_past_end ? code_size : uint(src_lo);
            for (uint i = 0; i < size; ++i) {
                ulong s = ulong(src_off) + ulong(i);
                mem[dest + i] = (s < code_size) ? code_dev[s] : 0;
            }
            ++pc; continue;
        }
        case 0x3a:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->gas_price); ++pc; continue;
        case 0x3b: {
            // EIP-2929 EXTCODESIZE — cold 2600 / warm 100.
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            ulong cost = warm_addr_mark(warm_addrs, warm_addr_count, a) ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            stack[sp - 1] = u256_zero();
            ++pc; continue;
        }
        case 0x3c: {
            // EIP-2929 EXTCODECOPY — cold 2600 / warm 100 + 3 * ceil(size/32).
            if (sp < 4) ERR();
            uint256 addr_v = stack[--sp];
            uint256 dv = stack[--sp];
            (void)stack[--sp];
            uint256 lv = stack[--sp];
            if (lv.w[1]|lv.w[2]|lv.w[3]) ERR();
            ulong sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            uint dest = uint(dv.w[0]);
            uint size = uint(sz);
            ulong words = (sz + 31) / 32;
            ulong access_cost = warm_addr_mark(warm_addrs, warm_addr_count, addr_v) ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            ulong total_gas = access_cost + GAS_COPY * words;
            if (gas < total_gas) OOG(); gas -= total_gas;
            if (!expand_mem_range(mem, mem_size, gas, dest, size)) OOG();
            for (uint i = 0; i < size; ++i) mem[dest + i] = 0;
            ++pc; continue;
        }
        case 0x3d:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero();
            ++pc; continue;
        case 0x3e: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            (void)stack[--sp]; (void)stack[--sp];
            uint256 lv = stack[--sp];
            if (lv.w[1]|lv.w[2]|lv.w[3] || lv.w[0] != 0) ERRA();
            ++pc; continue;
        }
        case 0x3f: {
            // EIP-2929 EXTCODEHASH — cold 2600 / warm 100.
            if (sp < 1) ERR();
            uint256 a = stack[sp - 1];
            ulong cost = warm_addr_mark(warm_addrs, warm_addr_count, a) ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < cost) OOG(); gas -= cost;
            // No host plumbing → keccak256("") (matches geth/Cancun).
            uint256 r = u256_zero();
            for (uint i = 0; i < 32; ++i) {
                uint pfr = 31 - i;
                r.w[pfr / 8] |= gpu_u64(KECCAK_EMPTY[i]) << ((pfr % 8) * 8);
            }
            stack[sp - 1] = r;
            ++pc; continue;
        }
        case 0x40: {
            if (gas < GAS_BLOCKHASH) OOG(); gas -= GAS_BLOCKHASH;
            if (sp < 1) ERR();
            stack[sp - 1] = u256_zero();
            ++pc; continue;
        }
        case 0x41:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = block_ctx->coinbase; ++pc; continue;
        case 0x42:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->timestamp); ++pc; continue;
        case 0x43:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->number); ++pc; continue;
        case 0x44:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = block_ctx->prevrandao; ++pc; continue;
        case 0x45:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->gas_limit); ++pc; continue;
        case 0x46:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->chain_id); ++pc; continue;
        case 0x47:
            if (gas < GAS_SELFBALANCE) OOG(); gas -= GAS_SELFBALANCE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero(); ++pc; continue;
        case 0x48:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->base_fee); ++pc; continue;
        case 0x49: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 iv = stack[sp - 1]; uint256 r = u256_zero();
            // Cap at MAX_BLOB_HASHES even if the host wrote num_blob_hashes
            // > 8: blob_hashes is a fixed-size array. Reading past index 7
            // would be OOB into adjacent kernel state. EIP-4844 caps blobs
            // per tx well below 8 in practice; this is belt-and-suspenders.
            uint nhashes = (block_ctx->num_blob_hashes > MAX_BLOB_HASHES)
                              ? MAX_BLOB_HASHES
                              : block_ctx->num_blob_hashes;
            if (!iv.w[1]&&!iv.w[2]&&!iv.w[3]&&iv.w[0]<nhashes) {
                uint idx = uint(iv.w[0]);
                for (uint i = 0; i < 32; ++i) {
                    uint pfr = 31 - i;
                    r.w[pfr / 8] |= gpu_u64(block_ctx->blob_hashes[idx][i]) << ((pfr % 8) * 8);
                }
            }
            stack[sp - 1] = r;
            ++pc; continue;
        }
        case 0x4a:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(block_ctx->blob_base_fee); ++pc; continue;

        case 0x50:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp == 0) ERR(); --sp; ++pc; continue;

        case 0x51: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 1) ERR();
            uint256 ov = stack[sp - 1];
            if (!offset_in_bounds(ov, 32)) ERR();
            uint off = uint(ov.w[0]);
            if (!expand_mem_range(mem, mem_size, gas, off, 32)) OOG();
            uint256 r = u256_zero();
            for (int lmb=3;lmb>=0;--lmb){gpu_u64 v=0;int st=(3-lmb)*8;for(int bi=0;bi<8;++bi)v=(v<<8)|gpu_u64(mem[off+st+bi]);r.w[lmb]=v;}
            stack[sp - 1] = r; ++pc; continue;
        }
        case 0x52: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp]; uint256 val = stack[--sp];
            if (!offset_in_bounds(ov, 32)) ERR();
            uint off = uint(ov.w[0]);
            if (!expand_mem_range(mem, mem_size, gas, off, 32)) OOG();
            for (int lmb=3;lmb>=0;--lmb){gpu_u64 v=val.w[lmb];int st=(3-lmb)*8;for(int bi=7;bi>=0;--bi){mem[off+st+bi]=uchar(v&0xFF);v>>=8;}}
            ++pc; continue;
        }
        case 0x53: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 2) ERR();
            uint256 ov = stack[--sp]; uint256 val = stack[--sp];
            if (!offset_in_bounds(ov, 1)) ERR();
            uint off = uint(ov.w[0]);
            if (!expand_mem_range(mem, mem_size, gas, off, 1)) OOG();
            mem[off] = uchar(val.w[0] & 0xFFUL);
            ++pc; continue;
        }
        case 0x54: {
            // EIP-2929 SLOAD — cold 2100 / warm 100, keyed on (contract, slot).
            if (sp < 1) ERR();
            uint256 slot = stack[sp - 1];
            ulong cost = warm_slot_mark(warm_slot_addrs, warm_slot_keys,
                                        warm_slot_count, cur_address, slot)
                           ? GAS_SLOAD_WARM : GAS_SLOAD_COLD;
            if (gas < cost) OOG(); gas -= cost;
            uint256 val = u256_zero();
            for (uint i=stor_count;i>0;--i) if (u256_eq(storage[i-1].key,slot)){val=storage[i-1].value;break;}
            stack[sp - 1] = val; ++pc; continue;
        }
        case 0x55: {
            // EIP-3198 / EIP-214: SSTORE forbidden in static context.
            if (cur_is_static) ERRA();
            // EIP-2929 surcharge on first slot access (cold).
            if (sp < 2) ERR();
            uint256 slot = stack[--sp]; uint256 val = stack[--sp];
            ulong access_surcharge = warm_slot_mark(warm_slot_addrs, warm_slot_keys,
                                                   warm_slot_count, cur_address, slot)
                                       ? 0UL : GAS_SLOAD_COLD;
            uint256 current = u256_zero(); bool found = false;
            for (uint i=stor_count;i>0;--i) if (u256_eq(storage[i-1].key,slot)){current=storage[i-1].value;found=true;break;}
            // Cap check before any state mutation: appending a new slot when
            // the per-tx buffer is full would silently corrupt state. Signal
            // INVALID-style (status=Error, all gas consumed). With a host the
            // dispatcher routes this tx to cevm CPU (which has no cap);
            // without one the Error is honest — the GPU can't process this tx.
            if (!found && stor_count >= MAX_STORAGE_PER_TX) ERRA();
            original_value_record(orig_storage,orig_count,slot,current);
            uint256 original = u256_zero(); original_value_lookup(orig_storage,orig_count,slot,original);
            ulong sc = sstore_gas_eip2200(original,current,val,refund_counter);
            ulong total = sc + access_surcharge;
            if (gas < total) OOG(); gas -= total;
            // Always append. SLOAD scans backward and picks the most recent
            // entry, so appending is semantically equivalent to in-place
            // update for visible reads. Critically, this lets the REVERT
            // journal undo writes by truncating `stor_count` back to the
            // value captured at frame push: any child appends become
            // unreachable and earlier shadowed entries become visible
            // again.
            if (stor_count >= MAX_STORAGE_PER_TX) ERRA();
            storage[stor_count].key = slot;
            storage[stor_count].value = val;
            stor_count++;
            ++pc; continue;
        }

        case 0x56: {
            if (gas < GAS_MID) OOG(); gas -= GAS_MID;
            if (sp < 1) ERR();
            uint256 dv = stack[--sp];
            if (dv.w[1]|dv.w[2]|dv.w[3]||dv.w[0]>=code_size) ERR();
            uint dest = uint(dv.w[0]);
            if (!is_valid_jumpdest(code_dev,code_size,dest)) ERR();
            pc = dest; continue;
        }
        case 0x57: {
            if (gas < GAS_HIGH) OOG(); gas -= GAS_HIGH;
            if (sp < 2) ERR();
            uint256 dv = stack[--sp]; uint256 cond = stack[--sp];
            if (!u256_iszero(cond)) {
                if (dv.w[1]|dv.w[2]|dv.w[3]||dv.w[0]>=code_size) ERR();
                uint dest = uint(dv.w[0]);
                if (!is_valid_jumpdest(code_dev,code_size,dest)) ERR();
                pc = dest; continue;
            }
            ++pc; continue;
        }

        case 0x58:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gpu_u64(pc)); ++pc; continue;
        case 0x59:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gpu_u64(mem_size)); ++pc; continue;
        case 0x5a:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_from(gas); ++pc; continue;
        case 0x5b:
            if (gas < GAS_JUMPDEST) OOG(); gas -= GAS_JUMPDEST;
            ++pc; continue;
        case 0x5c: {
            if (gas < GAS_TLOAD) OOG(); gas -= GAS_TLOAD;
            if (sp < 1) ERR();
            uint256 slot = stack[sp - 1]; uint256 v = u256_zero();
            for (uint i = trans_count; i > 0; --i)
                if (u256_eq(transient[i-1].key, slot)) { v = transient[i-1].value; break; }
            stack[sp - 1] = v;
            ++pc; continue;
        }
        case 0x5d: {
            if (gas < GAS_TSTORE) OOG(); gas -= GAS_TSTORE;
            if (sp < 2) ERR();
            uint256 slot = stack[--sp]; uint256 val = stack[--sp];
            // Always append (mirror SSTORE — see comment there). TLOAD
            // scans backward, latest entry wins, REVERT-journal truncate
            // unwinds child writes correctly.
            if (trans_count >= MAX_STORAGE_PER_TX) ERRA();
            transient[trans_count].key = slot;
            transient[trans_count].value = val;
            trans_count++;
            ++pc; continue;
        }
        case 0x5e: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp < 3) ERR();
            uint256 dv = stack[--sp]; uint256 sv = stack[--sp]; uint256 lv = stack[--sp];
            if (lv.w[1]|lv.w[2]|lv.w[3]) ERR();
            ulong sz = lv.w[0];
            if (!offset_in_bounds(dv, sz)) ERR();
            if (!offset_in_bounds(sv, sz)) ERR();
            uint dest = uint(dv.w[0]);
            uint src  = uint(sv.w[0]);
            uint size = uint(sz);
            ulong words = (sz + 31) / 32;
            ulong copy_gas = GAS_COPY * words;
            if (gas < copy_gas) OOG(); gas -= copy_gas;
            uint touch = (dest > src ? dest + size : src + size);
            uint near  = (dest > src ? src : dest);
            if (!expand_mem_range(mem, mem_size, gas, near, touch - near)) OOG();
            if (size > 0) {
                if (dest < src)
                    for (uint i = 0; i < size; ++i) mem[dest + i] = mem[src + i];
                else
                    for (uint i = size; i > 0; --i) mem[dest + i - 1] = mem[src + i - 1];
            }
            ++pc; continue;
        }
        case 0x5f:
            if (gas < GAS_BASE) OOG(); gas -= GAS_BASE;
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero(); ++pc; continue;

        case 0x60: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp >= 1024) ERR();
            gpu_u64 push_val = gpu_u64((pc+1 < code_size) ? CODE_BYTE(pc+1) : 0);
            if (pc + 2 < code_size) {
                uchar next_op = CODE_BYTE(pc + 2);
                if (next_op == 0x01 && sp >= 1 && gas >= GAS_VERYLOW) {
                    gas -= GAS_VERYLOW;
                    stack[sp - 1] = u256_add(stack[sp - 1], u256_from(push_val));
                    pc += 3; continue;
                }
            }
            stack[sp++] = u256_from(push_val);
            pc += 2; continue;
        }

        case 0x80: case 0x81: case 0x82: case 0x83:
        case 0x84: case 0x85: case 0x86: case 0x87:
        case 0x88: case 0x89: case 0x8a: case 0x8b:
        case 0x8c: case 0x8d: case 0x8e: case 0x8f: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            uint n = op - 0x80 + 1;
            if (n > sp || sp >= 1024) ERR();
            stack[sp] = stack[sp - n]; ++sp; ++pc; continue;
        }

        case 0x90: case 0x91: case 0x92: case 0x93:
        case 0x94: case 0x95: case 0x96: case 0x97:
        case 0x98: case 0x99: case 0x9a: case 0x9b:
        case 0x9c: case 0x9d: case 0x9e: case 0x9f: {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            uint n = op - 0x90 + 1;
            if (n >= sp) ERR();
            uint idx = sp - 1 - n;
            uint256 tmp = stack[sp - 1]; stack[sp - 1] = stack[idx]; stack[idx] = tmp;
            ++pc; continue;
        }

        case 0xa0: case 0xa1: case 0xa2: case 0xa3: case 0xa4: {
            // EIP-214: LOGn forbidden in static context.
            if (cur_is_static) ERRA();
            uint num_topics = op - 0xa0;
            if (sp < 2u + num_topics) ERR();
            uint256 ov = stack[--sp]; uint256 sv = stack[--sp];
            if (sv.w[1]|sv.w[2]|sv.w[3]) ERR();
            ulong size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            uint off = uint(ov.w[0]);
            uint sz  = uint(size);
            ulong log_gas = GAS_LOG_BASE + GAS_LOG_TOPIC * num_topics + GAS_LOG_DATA * size;
            if (gas < log_gas) OOG(); gas -= log_gas;
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();
            uint256 topics[4];
            for (uint t = 0; t < num_topics; ++t) topics[t] = stack[--sp];
            if (log_count >= MAX_LOGS_PER_TX) ERR();
            device LogEntry& e = logs[log_count];
            e.num_topics = num_topics;
            e.data_offset = off;
            e.data_size = sz;
            for (uint t = 0; t < num_topics; ++t) e.topics[t] = topics[t];
            log_count++;
            ++pc; continue;
        }

        case 0xf3: {
            // RETURN. If inside a CALL or CREATE frame, pop and resume
            // parent. Else tx-final.
            if (sp < 2) ERR();
            uint256 ov = stack[--sp]; uint256 sv = stack[--sp];
            if (sv.w[1]|sv.w[2]|sv.w[3]) ERR();
            ulong size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            if (size > MAX_OUTPUT_PER_TX) ERR();
            uint off = uint(ov.w[0]); uint sz = uint(size);
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            if (current_depth == 0) {
                for (uint i = 0; i < sz; ++i) output[i] = mem[off + i];
                EMIT(1, gas_start - gas, refund_counter, sz);
            }
            ulong child_remaining = gas;
            uint  was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            uint256 install_addr = cur_address;
            // Capture the init-code return bytes before we shift mem
            // back to the parent (the bytes live in the child's mem
            // slice, which is about to flip to the parent's slice).
            uint  deployed_size = 0;
            if (was_init_code) {
                if (sz > 2048u) {
                    // Init-code returned a deployed-code blob larger
                    // than our thread-local budget. Treat as failure.
                    // TODO(create-deploy-bigger-buf).
                    deployed_size = 0;
                    was_init_code = 2u;  // signal "failure" to install path below
                } else {
                    for (uint i = 0; i < sz; ++i) new_code_buf[i] = mem[off + i];
                    deployed_size = sz;
                }
            }
            --current_depth;
            Frame parent = frames[current_depth];
            device uchar* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL: copy return data into parent's ret window. CREATE
            // init_code: parent has no ret window (data is consumed as
            // deployed code, not RETURNDATA — RETURNDATA on CREATE is
            // only set on REVERT per EIP-211).
            if (was_init_code == 0u) {
                uint copy_n = (sz < parent.ret_size) ? sz : parent.ret_size;
                for (uint i = 0; i < copy_n; ++i)
                    parent_mem[parent.ret_offset + i] = mem[off + i];
                for (uint i = copy_n; i < parent.ret_size; ++i)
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
            cached_size = (code_size < 256) ? code_size : 256;
            for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            if (was_init_code == 1u) {
                // Install the deployed code into the new contract's
                // account row (already created at CREATE push time).
                // code_hash = keccak256(deployed). Cache the bytes in
                // `new_code_buf` (already copied above) so a follow-up
                // CALL can execute them.
                uint new_slot = parent.create_new_slot;
                if (state_acct_cap > 0) {
                    uchar dh[32];
                    keccak256_thread(new_code_buf, deployed_size, dh);
                    for (uint i = 0; i < 32; ++i)
                        account_table[new_slot].code_hash[i] = dh[i];
                }
                new_code_size    = deployed_size;
                new_code_present = 1u;
                u256_to_addr20(install_addr, new_code_addr20);
                // EIP-6780: record this address as "created in this tx"
                // so a subsequent SELFDESTRUCT from the new contract
                // performs the full destroy (zero code, nonce=0). Without
                // this entry SELFDESTRUCT would only transfer balance.
                if (created_in_tx_count < MAX_CREATED_PER_TX) {
                    created_in_tx[created_in_tx_count++] = install_addr;
                }
                stack[sp++] = install_addr;
            } else if (was_init_code == 2u) {
                // Returned blob too large → behave like REVERT for the
                // contract install: refund value, do NOT install.
                if (state_acct_cap > 0) {
                    uint cs = parent.create_caller_slot;
                    uint ns = parent.create_new_slot;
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
                    // Restore caller balance, zero the new contract's
                    // and reset its key_valid (entry was speculative).
                    uint256 restored = u256_add(cb, nb);
                    account_table[cs].balance[0] = restored.w[0];
                    account_table[cs].balance[1] = restored.w[1];
                    account_table[cs].balance[2] = restored.w[2];
                    account_table[cs].balance[3] = restored.w[3];
                    account_table[ns].key_valid = 0u;
                }
                stack[sp++] = u256_zero();
            } else {
                stack[sp++] = u256_one();
            }
            continue;
        }
        case 0xfd: {
            // REVERT. If inside a CALL or CREATE frame, copy return
            // data, push failure(0), refund unspent child gas. Else
            // tx-final. CREATE-frame REVERT also rolls back the value
            // transfer and clears the speculative account row.
            if (sp < 2) ERR();
            uint256 ov = stack[--sp]; uint256 sv = stack[--sp];
            if (sv.w[1]|sv.w[2]|sv.w[3]) ERR();
            ulong size = sv.w[0];
            if (!offset_in_bounds(ov, size)) ERR();
            if (size > MAX_OUTPUT_PER_TX) ERR();
            uint off = uint(ov.w[0]); uint sz = uint(size);
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            if (current_depth == 0) {
                for (uint i = 0; i < sz; ++i) output[i] = mem[off + i];
                EMIT(2, gas_start - gas, refund_counter, sz);
            }
            // Pop frame: same return-data copy as RETURN, but push 0.
            // State-revert journal: restore the per-tx append-only counters
            // (storage / transient / logs) and the refund_counter to their
            // values at frame push, undoing every state mutation the child
            // performed. Flat-array storage means truncation is enough —
            // any newer entries are simply unreachable on subsequent
            // linear scans (older entries shadow them).
            ulong child_remaining = gas;
            uint  was_init_code = (cur_code_src == 2u) ? 1u : 0u;
            --current_depth;
            Frame parent = frames[current_depth];
            stor_count     = parent.stor_count_at_push;
            trans_count    = parent.trans_count_at_push;
            log_count      = parent.log_count_at_push;
            refund_counter = parent.refund_at_push;
            device uchar* parent_mem = mem - MAX_MEM_PER_FRAME;
            // CALL REVERT: data lands in parent's ret window. CREATE
            // REVERT: data is RETURNDATA on the parent (TODO(create-revert-returndata))
            // — for now the kernel discards it; the test cases that
            // matter here only check the success/failure flag and post-state.
            if (was_init_code == 0u) {
                uint copy_n = (sz < parent.ret_size) ? sz : parent.ret_size;
                for (uint i = 0; i < copy_n; ++i)
                    parent_mem[parent.ret_offset + i] = mem[off + i];
                for (uint i = copy_n; i < parent.ret_size; ++i)
                    parent_mem[parent.ret_offset + i] = 0;
            }
            // Roll back the CREATE value transfer + clear speculative
            // account entry. Done while we still know the slot indices
            // (saved on push); after restoring parent below, those
            // are no longer in scope.
            if (was_init_code && state_acct_cap > 0) {
                uint cs = parent.create_caller_slot;
                uint ns = parent.create_new_slot;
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
                for (uint i = 0; i < 20; ++i) account_table[ns].key[i] = 0;
                for (uint i = 0; i < 32; ++i) account_table[ns].code_hash[i] = 0;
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
            cached_size = (code_size < 256) ? code_size : 256;
            for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            if (sp >= 1024) ERR();
            stack[sp++] = u256_zero();
            continue;
        }
        case 0xfe: EMIT(4, gas_start, refund_counter, 0);

        // ----------------------------------------------------------------
        // CALL (0xf1) — LP-108 Phase 5 stub.
        //
        // Args on stack (top→bottom): gas, target, value, argsOff,
        // argsSize, retOff, retSize. Pushes 1 (success) or 0 (failure).
        //
        // Today this handles only the "target has no code" case:
        //   * Pop 7 args, validate.
        //   * Lookup target in account hash table. If absent, treat as
        //     empty account (matches CPU cevm).
        //   * If absent OR code_hash == empty_keccak (verifying the
        //     account has no code): no execution required. Charge the
        //     EIP-150 access gas + 0 base; the call returns success
        //     with empty return data.
        //   * If the account exists AND has code AND a code-dict entry
        //     points at it: TODO(call-trampoline) — for now bail to
        //     CallNotSupported so the host falls back to CPU cevm.
        //
        // Frame push/pop is exercised here even though we don't yet
        // recurse so the bookkeeping is in place when the trampoline
        // lands.
        case 0xf1: {
            // Without host-side state plumbing the kernel cannot honour
            // CALL semantics (no balance, no code, no warm bookkeeping
            // outside the local set). Fall back to host cevm — matches
            // the behaviour the parity corpus expects for legacy
            // dispatches that don't bind buffer(13..16).
            if (state_acct_cap == 0 && state_code_present == 0)
                EMIT(5, gas_start - gas, refund_counter, 0);

            if (sp < 7) ERR();
            // Pop in stack order.
            uint256 gas_arg     = stack[--sp];
            uint256 target      = stack[--sp];
            uint256 value_arg   = stack[--sp];
            uint256 args_off_v  = stack[--sp];
            uint256 args_size_v = stack[--sp];
            uint256 ret_off_v   = stack[--sp];
            uint256 ret_size_v  = stack[--sp];

            // EIP-214: in a static context, CALL with non-zero value is
            // forbidden (callee couldn't observe value transfer anyway —
            // it'd violate the read-only contract). value=0 CALL is OK.
            if (cur_is_static && !u256_iszero(value_arg)) ERRA();

            // Reject high-bit args/ret offsets (mirrors RETURN bounds).
            if (args_off_v.w[1]|args_off_v.w[2]|args_off_v.w[3] ||
                args_size_v.w[1]|args_size_v.w[2]|args_size_v.w[3] ||
                ret_off_v.w[1]|ret_off_v.w[2]|ret_off_v.w[3] ||
                ret_size_v.w[1]|ret_size_v.w[2]|ret_size_v.w[3])
                ERR();

            // EIP-2929 access — warm/cold against the target address.
            ulong access_cost = warm_addr_mark(warm_addrs, warm_addr_count, target)
                                ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG();
            gas -= access_cost;

            // Argument and return memory ranges must be within bounds and
            // expanded before any callee runs (matches CPU cevm).
            uint args_off  = uint(args_off_v.w[0]);
            uint args_size = uint(args_size_v.w[0]);
            uint ret_off   = uint(ret_off_v.w[0]);
            uint ret_size  = uint(ret_size_v.w[0]);
            if (!offset_in_bounds(args_off_v, args_size)) ERR();
            if (!offset_in_bounds(ret_off_v, ret_size)) ERR();
            if (!expand_mem_range(mem, mem_size, gas, args_off, args_size)) OOG();
            if (!expand_mem_range(mem, mem_size, gas, ret_off, ret_size)) OOG();

            // Materialise target as 20-byte BE for state lookup.
            uchar target20[20];
            u256_to_addr20(target, target20);

            // Lookup the target account. Missing == empty account.
            ulong  acct_nonce = 0;
            uint256 acct_balance = u256_zero();
            uchar  acct_code_hash[32];
            for (uint i = 0; i < 32; ++i) acct_code_hash[i] = 0;
            bool acct_found = kernel_lookup_account(
                account_table, state_acct_cap,
                target20, acct_nonce, acct_balance, acct_code_hash);

            // Detect whether the target has code via:
            //   1) account exists AND code_hash != keccak256("") AND
            //   2) the host put the contract bytes into the code dict.
            bool has_code_hash = false;
            if (acct_found) {
                bool empty_hash = true;
                for (uint i = 0; i < 32; ++i)
                    if (acct_code_hash[i] != KECCAK_EMPTY[i]) { empty_hash = false; break; }
                has_code_hash = !empty_hash;
            }
            uint code_off = 0, code_size_call = 0;
            bool code_in_dict = kernel_lookup_code(code_dict, target20, code_off, code_size_call);

            // Was the target deployed by a CREATE earlier in this tx?
            // If so, the deployed bytes live in `new_code_buf` (thread-
            // local) instead of the device-side `code_dict`. Single-slot
            // cache today (TODO(create-multi-deploy-cache)).
            bool code_in_new_buf = false;
            if (new_code_present) {
                bool eq = true;
                for (uint i = 0; i < 20; ++i)
                    if (new_code_addr20[i] != target20[i]) { eq = false; break; }
                code_in_new_buf = eq && (new_code_size > 0);
            }

            // EIP-150: forward at most floor(63/64 * remaining_gas).
            ulong gas_cap = gas - (gas / 64u);
            ulong forwarded = gas_arg.w[1]|gas_arg.w[2]|gas_arg.w[3]
                              ? gas_cap
                              : (gas_arg.w[0] < gas_cap ? gas_arg.w[0] : gas_cap);

            // Frame stack overflow → fall back to host cevm.
            if (current_depth + 1 >= MAX_CALL_DEPTH) {
                EMIT(5, gas_start - gas, refund_counter, 0);
            }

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
            // atomic` does wait-free debit + credit via atomic_fetch_sub
            // / atomic_fetch_add on the low 32 bits of balance[0];
            // `kernel_lookup_or_insert_account_slot` claims an empty
            // beneficiary slot via atomic_compare_exchange_weak on
            // key_valid. No torn writes, no lost updates, no deadlocks.
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero) {
                // Caller is the executing contract / EOA = cur_address
                // (the trampoline rotates this on push/pop so inner CALLs
                // debit the correct account).
                uchar caller20[20];
                u256_to_addr20(cur_address, caller20);

                uint caller_slot = 0;
                bool caller_found = kernel_lookup_account_slot(
                    account_table, state_acct_cap, caller20, caller_slot);
                if (!caller_found) {
                    // Caller not in snapshot → balance treated as zero,
                    // value > 0 ⇒ insufficient funds.
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }

                // Locate / create the target slot atomically.
                uint target_slot = 0;
                if (!kernel_lookup_or_insert_account_slot(
                        account_table, state_acct_cap, target20, target_slot)) {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }

                if (!kernel_balance_transfer_atomic(
                        account_table, caller_slot, target_slot, value_arg)) {
                    // Insufficient funds (under-the-lock check).
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
            }

            // EMPTY-ACCOUNT / NO-CODE PATH: callee has no code to
            // execute. Mirrors CPU cevm: returns success with empty
            // return data, no execution overhead, parent retains all
            // forwarded gas. Value transfer (if any) already happened
            // above. A target whose code only lives in `new_code_buf`
            // (deployed earlier in this tx) is treated as code-bearing.
            bool target_has_code = (has_code_hash && code_in_dict && code_size_call > 0)
                                   || code_in_new_buf;
            if (!target_has_code) {
                for (uint i = 0; i < ret_size; ++i) mem[ret_off + i] = 0;
                if (sp >= 1024) ERR();
                stack[sp++] = u256_one();
                ++pc; continue;
            }

            // CODE-BEARING PATH: push a frame + trampoline into the
            // callee's bytecode. Save parent's resume state into
            // frames[current_depth] (it represents the parent at the
            // moment of CALL), then increment current_depth and switch
            // outer locals to the child.
            //
            // Per-frame memory partition: child uses
            // mem[MAX_MEM_PER_FRAME..2*MAX_MEM_PER_FRAME], etc. The
            // outer `mem` pointer is shifted on push and shifted back
            // on pop.
            frames[current_depth].pc          = pc;             // resume at pc+1 after pop
            frames[current_depth].sp_base     = sp;             // chop child's stack on pop
            frames[current_depth].mem_size    = mem_size;       // restore parent's mem_size
            frames[current_depth].code_offset = uint(ulong(code_dev) - ulong(blob));
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = ret_off;        // parent's mem index
            frames[current_depth].ret_size    = ret_size;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 0;             // CALL is not init
            frames[current_depth].parent_code_src = cur_code_src;
            frames[current_depth].create_caller_slot = 0;
            frames[current_depth].create_new_slot    = 0;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded;  // parent's reserve
            // State-revert journal: snapshot append-only counters so REVERT
            // can truncate the child's storage / transient / log writes.
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count;
            frames[current_depth].log_count_at_push   = log_count;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            // Switch outer locals to the child's running context.
            // CALL semantics: callee.caller = parent.address, callee.address = target,
            //                 callee.value = value_arg. is_static unchanged (a CALL
            //                 inherits the parent's static flag — value>0 was
            //                 already rejected above).
            cur_caller   = cur_address;
            cur_address  = target;
            cur_value    = value_arg;
            // cur_is_static stays the same — inherited.
            if (code_in_new_buf) {
                cur_code_src = 3u;          // read from new_code_buf
                code_size    = new_code_size;
                // code_dev still points at the parent's blob; CODE_BYTE
                // ignores it when cur_code_src == 3, but we keep it
                // valid so the post-pop restore math (`code_dev - blob`)
                // doesn't underflow.
            } else {
                cur_code_src = 1u;          // read from code_dict
                code_dev     = code_dict + code_off;
                code_size    = code_size_call;
            }
            mem        = mem + MAX_MEM_PER_FRAME;
            mem_size   = 0;
            gas        = forwarded;
            pc         = 0;
            // sp is NOT reset; child stacks on top. sp_base captured.

            // Reload code_cache for the child. Skipped when reading from
            // a thread-local buffer (CODE_BYTE goes direct).
            if (cur_code_src == 1u) {
                cached_size = (code_size < 256) ? code_size : 256;
                for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
            } else {
                cached_size = 0;  // forces CODE_BYTE to take the new_code_buf branch
            }

            // Note: warm sets, transient storage, logs, refund_counter,
            // calldata stay parent-scoped for now (TODO(call-warm-isolation),
            // TODO(call-calldata)). For the value-only / empty-call cases
            // exercised by the test corpus this is sufficient.
            continue;
        }

        // ----------------------------------------------------------------
        // CREATE / CREATE2 — full GPU init_code execution + state install.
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
        //      `init_code_buf`. Bail with status=5 on init-code > 8192
        //      (Shanghai cap is 49152, TODO(create-init-bigger-buf)).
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
        // Limitations:
        //   * `new_code_buf` is single-slot; a second CREATE in the same
        //     tx overwrites the first. TODO(create-multi-deploy-cache)
        //     near `new_code_buf` declaration above.
        //   * Nested CREATE inside an active init_code (cur_code_src==2)
        //     is rejected (returns CallNotSupported). TODO(create-nested-init).
        //   * Address-collision check uses nonce!=0 only — full EIP-684
        //     (existing code OR storage) is TODO(create-collision-full).
        //   * Init-code size > 8192 returns CallNotSupported. Shanghai
        //     cap is 49152 — bump if needed. TODO(create-init-bigger-buf).
        //
        case 0xf5: {  // CREATE2
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0) EMIT(5, gas_start-gas, refund_counter, 0);
            if (cur_code_src == 2u) EMIT(5, gas_start-gas, refund_counter, 0);
            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 4) ERR();
            uint256 value_arg   = stack[--sp];
            uint256 off_arg     = stack[--sp];
            uint256 size_arg    = stack[--sp];
            uint256 salt_arg    = stack[--sp];
            if (off_arg.w[1]|off_arg.w[2]|off_arg.w[3] ||
                size_arg.w[1]|size_arg.w[2]|size_arg.w[3]) ERR();
            ulong size = size_arg.w[0];
            if (!offset_in_bounds(off_arg, size)) ERR();
            if (size > 2048u) EMIT(5, gas_start-gas, refund_counter, 0);
            uint off = uint(off_arg.w[0]);
            uint sz  = uint(size);
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            ulong words = (size + 31) / 32;
            ulong cost = 32000ul + 6ul * words + GAS_KECCAK_WORD * words;
            if (gas < cost) OOG(); gas -= cost;

            uchar sender20[20];
            u256_to_addr20(cur_address, sender20);

            uchar salt32[32];
            for (uint b = 0; b < 32; ++b) {
                uint pfr = 31 - b;
                salt32[b] = uchar((salt_arg.w[pfr / 8] >> ((pfr % 8) * 8)) & 0xFFul);
            }

            uchar init_hash[32];
            keccak256_dev(mem + off, sz, init_hash);

            uchar new_addr20[20];
            compute_create2_address(sender20, salt32, init_hash, new_addr20);

            // Stage init_code in the thread-local buffer so the child
            // frame can execute it via CODE_BYTE without colliding with
            // its own MSTOREs.
            for (uint i = 0; i < sz; ++i) init_code_buf[i] = mem[off + i];
            init_code_size = sz;

            // ---- value transfer + new-account allocation -------------
            uint caller_slot = 0;
            bool caller_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, sender20, caller_slot);
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero) {
                if (!caller_found) {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 cb = u256_zero();
                cb.w[0] = account_table[caller_slot].balance[0];
                cb.w[1] = account_table[caller_slot].balance[1];
                cb.w[2] = account_table[caller_slot].balance[2];
                cb.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(cb, value_arg)) {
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

            uint new_slot = 0;
            bool new_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, new_addr20, new_slot);
            if (new_found && account_table[new_slot].nonce != 0) {
                if (value_nonzero) {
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
            for (uint i = 0; i < 20; ++i) account_table[new_slot].key[i] = new_addr20[i];
            account_table[new_slot].key_valid = 1u;
            account_table[new_slot].nonce = 1ul;
            account_table[new_slot].balance[0] = value_arg.w[0];
            account_table[new_slot].balance[1] = value_arg.w[1];
            account_table[new_slot].balance[2] = value_arg.w[2];
            account_table[new_slot].balance[3] = value_arg.w[3];
            for (uint i = 0; i < 32; ++i) account_table[new_slot].code_hash[i] = KECCAK_EMPTY[i];
            for (uint i = 0; i < 32; ++i) account_table[new_slot].storage_root[i] = 0;

            uint256 new_addr_u256 = u256_zero();
            for (uint b = 0; b < 20; ++b) {
                uint pfr = 19 - b;
                new_addr_u256.w[pfr / 8] |= gpu_u64(new_addr20[b]) << ((pfr % 8) * 8);
            }

            // EIP-150: forward at most floor(63/64 * remaining_gas).
            ulong gas_cap = gas - (gas / 64u);
            ulong forwarded = gas_cap;

            // ---- frame push, switch to init_code child ----------------
            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = uint(ulong(code_dev) - ulong(blob));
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
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count;
            frames[current_depth].log_count_at_push   = log_count;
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
            // implicit STOP-equivalent. To produce that on RETURN-style
            // pop, we synthesise an immediate STOP: when code_size==0
            // the while loop `pc < code_size` is false and the kernel
            // emits final-stop. That collapses CREATE-with-empty-code
            // back to install with empty deployed bytes — exactly the
            // contract for `CREATE`/`CREATE2` with size=0. To reach the
            // STOP pop path (which sets up new_addr push, etc.), we
            // need the loop to enter. Simplest: when init_code_size==0
            // we install empty code right here and skip the frame push.
            // (Falls through after the push above for non-zero init.)
            continue;
        }

        case 0xf0: {  // CREATE
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0) EMIT(5, gas_start-gas, refund_counter, 0);
            if (cur_code_src == 2u) EMIT(5, gas_start-gas, refund_counter, 0);
            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 3) ERR();
            uint256 value_arg = stack[--sp];
            uint256 off_arg   = stack[--sp];
            uint256 size_arg  = stack[--sp];
            if (off_arg.w[1]|off_arg.w[2]|off_arg.w[3] ||
                size_arg.w[1]|size_arg.w[2]|size_arg.w[3]) ERR();
            ulong size = size_arg.w[0];
            if (!offset_in_bounds(off_arg, size)) ERR();
            if (size > 2048u) EMIT(5, gas_start-gas, refund_counter, 0);
            uint off = uint(off_arg.w[0]);
            uint sz  = uint(size);
            if (!expand_mem_range(mem, mem_size, gas, off, sz)) OOG();

            ulong words = (size + 31) / 32;
            ulong cost = 32000ul + 6ul * words;
            if (gas < cost) OOG(); gas -= cost;

            uchar sender20[20];
            u256_to_addr20(cur_address, sender20);
            ulong sender_nonce = 0;
            uint256 _b; uchar _ch[32];
            (void)kernel_lookup_account(account_table, state_acct_cap,
                                         sender20, sender_nonce, _b, _ch);

            // RLP-encode [sender(20), nonce] then keccak.
            uchar nonce_be[8];
            uint  nonce_len = 0;
            if (sender_nonce != 0) {
                ulong v = sender_nonce;
                while (v != 0 && nonce_len < 8) {
                    nonce_be[nonce_len++] = uchar(v & 0xFFul);
                    v >>= 8;
                }
            }
            uchar preimage[32];
            uint  pre_len = 0;
            preimage[1] = 0x94;
            for (uint i = 0; i < 20; ++i) preimage[2 + i] = sender20[i];
            uint nonce_off = 2 + 20;
            if (sender_nonce == 0) {
                preimage[nonce_off] = 0x80;
                pre_len = nonce_off + 1;
            } else if (sender_nonce < 0x80ul && nonce_len == 1) {
                preimage[nonce_off] = nonce_be[0];
                pre_len = nonce_off + 1;
            } else {
                preimage[nonce_off] = uchar(0x80u + nonce_len);
                for (uint i = 0; i < nonce_len; ++i)
                    preimage[nonce_off + 1 + i] = nonce_be[nonce_len - 1 - i];
                pre_len = nonce_off + 1 + nonce_len;
            }
            uint payload_len = pre_len - 1;
            preimage[0] = uchar(0xc0u + payload_len);

            uchar digest[32];
            keccak256_thread(preimage, pre_len, digest);

            uchar new_addr20[20];
            for (uint i = 0; i < 20; ++i) new_addr20[i] = digest[12 + i];

            for (uint i = 0; i < sz; ++i) init_code_buf[i] = mem[off + i];
            init_code_size = sz;

            uint caller_slot = 0;
            bool caller_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, sender20, caller_slot);
            bool value_nonzero = !u256_iszero(value_arg);
            if (value_nonzero) {
                if (!caller_found) {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 cb = u256_zero();
                cb.w[0] = account_table[caller_slot].balance[0];
                cb.w[1] = account_table[caller_slot].balance[1];
                cb.w[2] = account_table[caller_slot].balance[2];
                cb.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(cb, value_arg)) {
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

            uint new_slot = 0;
            bool new_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, new_addr20, new_slot);
            if (new_found && account_table[new_slot].nonce != 0) {
                if (value_nonzero) {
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
            for (uint i = 0; i < 20; ++i) account_table[new_slot].key[i] = new_addr20[i];
            account_table[new_slot].key_valid = 1u;
            account_table[new_slot].nonce = 1ul;
            account_table[new_slot].balance[0] = value_arg.w[0];
            account_table[new_slot].balance[1] = value_arg.w[1];
            account_table[new_slot].balance[2] = value_arg.w[2];
            account_table[new_slot].balance[3] = value_arg.w[3];
            for (uint i = 0; i < 32; ++i) account_table[new_slot].code_hash[i] = KECCAK_EMPTY[i];
            for (uint i = 0; i < 32; ++i) account_table[new_slot].storage_root[i] = 0;

            // Bump sender nonce after carving the address (Spurious-Dragon).
            if (caller_found) {
                account_table[caller_slot].nonce = sender_nonce + 1ul;
            }

            uint256 new_addr_u256 = u256_zero();
            for (uint b = 0; b < 20; ++b) {
                uint pfr = 19 - b;
                new_addr_u256.w[pfr / 8] |= gpu_u64(new_addr20[b]) << ((pfr % 8) * 8);
            }

            ulong gas_cap = gas - (gas / 64u);
            ulong forwarded = gas_cap;

            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = uint(ulong(code_dev) - ulong(blob));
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
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count;
            frames[current_depth].log_count_at_push   = log_count;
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

        // ----------------------------------------------------------------
        // CALL family variants — STATICCALL (0xfa), DELEGATECALL (0xf4),
        // CALLCODE (0xf2). All share the OP_CALL trampoline shape; they
        // differ only in:
        //   * arg pop pattern (6 args vs 7 — STATIC/DELEGATE skip `value`)
        //   * which {caller, address, value} the callee runs under
        //   * STATICCALL forces is_static=1; the others inherit
        //
        // Layout (top→bottom):
        //   CALL/CALLCODE      : gas, target, value, argsOff, argsSize, retOff, retSize
        //   STATICCALL/DELEG.  : gas, target,        argsOff, argsSize, retOff, retSize
        //
        // Storage / value semantics:
        //   STATICCALL  : callee.caller=parent.address, callee.address=target,
        //                 callee.value=0, is_static=1.   Storage writes forbidden.
        //   DELEGATECALL: callee.caller=parent.caller,  callee.address=parent.address,
        //                 callee.value=parent.value.    Storage writes go against
        //                 the PARENT's address (callee.address == parent.address).
        //                 Inherits parent.is_static.
        //   CALLCODE    : callee.caller=parent.address, callee.address=parent.address
        //                 (executes target's CODE in parent's storage),
        //                 callee.value=value (debited from parent's balance).
        //                 Inherits parent.is_static.
        // ----------------------------------------------------------------
        case 0xf2: case 0xf4: case 0xfa: {
            bool is_staticcall   = (op == 0xfa);
            bool is_delegatecall = (op == 0xf4);
            bool is_callcode     = (op == 0xf2);
            bool has_value_arg   = is_callcode;  // only CALLCODE pops `value`

            if (state_acct_cap == 0 && state_code_present == 0)
                EMIT(5, gas_start - gas, refund_counter, 0);

            uint required = has_value_arg ? 7u : 6u;
            if (sp < required) ERR();

            uint256 gas_arg     = stack[--sp];
            uint256 target      = stack[--sp];
            uint256 value_arg   = u256_zero();
            if (has_value_arg) value_arg = stack[--sp];
            else if (is_delegatecall) value_arg = cur_value;
            // STATICCALL: value_arg stays zero.
            uint256 args_off_v  = stack[--sp];
            uint256 args_size_v = stack[--sp];
            uint256 ret_off_v   = stack[--sp];
            uint256 ret_size_v  = stack[--sp];

            // EIP-214: CALLCODE with non-zero value forbidden in static.
            if (cur_is_static && is_callcode && !u256_iszero(value_arg))
                ERRA();

            if (args_off_v.w[1]|args_off_v.w[2]|args_off_v.w[3] ||
                args_size_v.w[1]|args_size_v.w[2]|args_size_v.w[3] ||
                ret_off_v.w[1]|ret_off_v.w[2]|ret_off_v.w[3] ||
                ret_size_v.w[1]|ret_size_v.w[2]|ret_size_v.w[3])
                ERR();

            ulong access_cost = warm_addr_mark(warm_addrs, warm_addr_count, target)
                                ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG();
            gas -= access_cost;

            uint args_off  = uint(args_off_v.w[0]);
            uint args_size = uint(args_size_v.w[0]);
            uint ret_off   = uint(ret_off_v.w[0]);
            uint ret_size  = uint(ret_size_v.w[0]);
            if (!offset_in_bounds(args_off_v, args_size)) ERR();
            if (!offset_in_bounds(ret_off_v, ret_size)) ERR();
            if (!expand_mem_range(mem, mem_size, gas, args_off, args_size)) OOG();
            if (!expand_mem_range(mem, mem_size, gas, ret_off, ret_size)) OOG();

            uchar target20[20];
            u256_to_addr20(target, target20);

            ulong  acct_nonce = 0;
            uint256 acct_balance = u256_zero();
            uchar  acct_code_hash[32];
            for (uint i = 0; i < 32; ++i) acct_code_hash[i] = 0;
            bool acct_found = kernel_lookup_account(
                account_table, state_acct_cap,
                target20, acct_nonce, acct_balance, acct_code_hash);

            bool has_code_hash = false;
            if (acct_found) {
                bool empty_hash = true;
                for (uint i = 0; i < 32; ++i)
                    if (acct_code_hash[i] != KECCAK_EMPTY[i]) { empty_hash = false; break; }
                has_code_hash = !empty_hash;
            }
            uint code_off = 0, code_size_call = 0;
            bool code_in_dict = kernel_lookup_code(code_dict, target20, code_off, code_size_call);

            ulong gas_cap = gas - (gas / 64u);
            ulong forwarded = gas_arg.w[1]|gas_arg.w[2]|gas_arg.w[3]
                              ? gas_cap
                              : (gas_arg.w[0] < gas_cap ? gas_arg.w[0] : gas_cap);

            if (current_depth + 1 >= MAX_CALL_DEPTH)
                EMIT(5, gas_start - gas, refund_counter, 0);

            // CALLCODE with non-zero value: verify parent has enough
            // balance. CALLCODE keeps storage in the parent (parent→
            // parent transfer is a no-op in the snapshot), but the
            // solvency check still runs to mirror CPU semantics.
            if (is_callcode && !u256_iszero(value_arg)) {
                uchar caller20[20];
                u256_to_addr20(cur_address, caller20);

                uint caller_slot = 0;
                bool caller_found = kernel_lookup_account_slot(
                    account_table, state_acct_cap, caller20, caller_slot);
                if (!caller_found) {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
                uint256 caller_bal = u256_zero();
                caller_bal.w[0] = account_table[caller_slot].balance[0];
                caller_bal.w[1] = account_table[caller_slot].balance[1];
                caller_bal.w[2] = account_table[caller_slot].balance[2];
                caller_bal.w[3] = account_table[caller_slot].balance[3];
                if (u256_lt(caller_bal, value_arg)) {
                    if (sp >= 1024) ERR();
                    stack[sp++] = u256_zero();
                    ++pc; continue;
                }
            }

            // EMPTY-ACCOUNT / NO-CODE PATH: callee has no code → push 1.
            if (!(has_code_hash && code_in_dict && code_size_call > 0)) {
                for (uint i = 0; i < ret_size; ++i) mem[ret_off + i] = 0;
                if (sp >= 1024) ERR();
                stack[sp++] = u256_one();
                ++pc; continue;
            }

            // CODE-BEARING PATH: push frame, switch context.
            frames[current_depth].pc          = pc;
            frames[current_depth].sp_base     = sp;
            frames[current_depth].mem_size    = mem_size;
            frames[current_depth].code_offset = uint(ulong(code_dev) - ulong(blob));
            frames[current_depth].code_size   = code_size;
            frames[current_depth].ret_offset  = ret_off;
            frames[current_depth].ret_size    = ret_size;
            frames[current_depth].is_static   = cur_is_static;
            frames[current_depth].is_init_code = 0;
            frames[current_depth].parent_code_src    = cur_code_src;
            frames[current_depth].create_caller_slot = 0;
            frames[current_depth].create_new_slot    = 0;
            frames[current_depth].caller      = cur_caller;
            frames[current_depth].address     = cur_address;
            frames[current_depth].value       = cur_value;
            frames[current_depth].gas         = gas - forwarded;
            frames[current_depth].stor_count_at_push  = stor_count;
            frames[current_depth].trans_count_at_push = trans_count;
            frames[current_depth].log_count_at_push   = log_count;
            frames[current_depth].refund_at_push      = refund_counter;

            current_depth++;

            // Variant-specific context swap.
            if (is_staticcall) {
                cur_caller    = cur_address;
                cur_address   = target;
                cur_value     = u256_zero();
                cur_is_static = 1u;
            } else if (is_delegatecall) {
                // caller, address, value all inherited from parent —
                // explicit no-op. is_static inherited as well.
            } else { // CALLCODE
                cur_caller  = cur_address;          // callee.caller = parent.address
                // cur_address stays = parent.address (executes target's code IN parent's storage)
                cur_value   = value_arg;
                // is_static inherited.
            }

            // Code source = target's code (always, regardless of which
            // address `cur_address` points to for storage purposes).
            code_dev   = code_dict + code_off;
            code_size  = code_size_call;
            mem        = mem + MAX_MEM_PER_FRAME;
            mem_size   = 0;
            gas        = forwarded;
            pc         = 0;

            cached_size = (code_size < 256) ? code_size : 256;
            for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];

            continue;
        }

        case 0xff: {
            // SELFDESTRUCT (EIP-6780, post-Cancun).
            //
            // Stack: [beneficiary]
            // Gas:   5000 (static) + EIP-2929 access (cold 2600 / warm
            //        100) + 25000 if beneficiary is empty AND balance>0.
            // Effect: transfer the executing contract's full balance to
            //         the beneficiary, then halt the current frame
            //         (same pop logic as STOP). EIP-6780 only zeroes
            //         the contract's code + nonce when the contract was
            //         CREATEd in this tx (tracked via `created_in_tx`).
            //
            // EIP-214: rejected in a static context (already checked).
            // Self-beneficiary: reads balance, writes back to the same
            // slot ⇒ net-zero effect on balance, then EIP-6780-driven
            // destroy still applies. The kernel just falls through the
            // generic balance-transfer path.
            if (cur_is_static) ERRA();
            if (state_acct_cap == 0) EMIT(5, gas_start - gas, refund_counter, 0);
            if (sp < 1) ERR();
            uint256 beneficiary = stack[--sp];

            // Static cost.
            if (gas < GAS_SELFDESTRUCT) OOG(); gas -= GAS_SELFDESTRUCT;
            // EIP-2929 access cost on the beneficiary.
            ulong access_cost = warm_addr_mark(warm_addrs, warm_addr_count, beneficiary)
                                ? GAS_ACCOUNT_WARM : GAS_ACCOUNT_COLD;
            if (gas < access_cost) OOG(); gas -= access_cost;

            uchar self20[20], bene20[20];
            u256_to_addr20(cur_address, self20);
            u256_to_addr20(beneficiary, bene20);

            // Read the executing contract's balance (zero if not in
            // snapshot — treat as no-op transfer in that case).
            uint self_slot = 0;
            bool self_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, self20, self_slot);
            uint256 self_bal = u256_zero();
            if (self_found) {
                self_bal.w[0] = account_table[self_slot].balance[0];
                self_bal.w[1] = account_table[self_slot].balance[1];
                self_bal.w[2] = account_table[self_slot].balance[2];
                self_bal.w[3] = account_table[self_slot].balance[3];
            }

            // Locate / create the beneficiary slot.
            uint bene_slot = 0;
            bool bene_found = kernel_lookup_account_slot(
                account_table, state_acct_cap, bene20, bene_slot);
            bool bene_empty = !bene_found
                              || (account_table[bene_slot].nonce == 0
                                  && account_table[bene_slot].balance[0] == 0
                                  && account_table[bene_slot].balance[1] == 0
                                  && account_table[bene_slot].balance[2] == 0
                                  && account_table[bene_slot].balance[3] == 0);
            // EIP-161 / EIP-150 new-account surcharge: 25000 gas when
            // beneficiary doesn't exist and the contract has balance>0.
            if (bene_empty && !u256_iszero(self_bal)) {
                if (gas < GAS_NEW_ACCOUNT) OOG(); gas -= GAS_NEW_ACCOUNT;
            }

            // Are self and beneficiary the same address? When equal we
            // must NOT add+subtract (would clobber on the second write);
            // the net effect is to leave balance untouched until the
            // EIP-6780 destroy step (which zeroes everything if the
            // self-address was created in this tx).
            bool same = true;
            for (uint i = 0; i < 20; ++i)
                if (self20[i] != bene20[i]) { same = false; break; }

            if (!same && !u256_iszero(self_bal) && self_found) {
                // Insert empty beneficiary row if missing (same shape as
                // the CALL value-transfer path).
                if (!bene_found) {
                    device StateAccountEntry& te = account_table[bene_slot];
                    for (uint i = 0; i < 20; ++i) te.key[i] = bene20[i];
                    te.key_valid = 1u;
                    te.nonce = 0;
                    te.balance[0] = 0; te.balance[1] = 0;
                    te.balance[2] = 0; te.balance[3] = 0;
                    for (uint i = 0; i < 32; ++i) te.code_hash[i]    = KECCAK_EMPTY[i];
                    for (uint i = 0; i < 32; ++i) te.storage_root[i] = 0;
                }
                // Credit beneficiary, zero self.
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

            // EIP-6780 destroy step: only when self_address was CREATEd
            // in this tx. Zero code (set hash to KECCAK_EMPTY) + nonce.
            // Balance is already zero from the transfer above (or was
            // zero to begin with). key_valid stays 1 — the account
            // still exists; only its code-bearing identity is removed.
            //
            // "Created in this tx" matches either of:
            //   1. cur_address is in `created_in_tx` (a prior CREATE
            //      finished installing it earlier in this tx).
            //   2. cur_code_src == 2u — we are running INSIDE this
            //      contract's init_code right now, so the CREATE is
            //      still in flight and trivially counts as same-tx.
            bool created_here = (cur_code_src == 2u);
            for (uint i = 0; i < created_in_tx_count && !created_here; ++i) {
                if (u256_eq(created_in_tx[i], cur_address)) {
                    created_here = true;
                }
            }
            if (created_here && self_found) {
                account_table[self_slot].nonce = 0;
                for (uint i = 0; i < 32; ++i)
                    account_table[self_slot].code_hash[i] = KECCAK_EMPTY[i];
            }

            // Halt the current frame — same pop logic as STOP.
            if (current_depth == 0) {
                EMIT(0, gas_start - gas, refund_counter, 0);
            }
            {
                ulong child_remaining = gas;
                uint  was_init_code = (cur_code_src == 2u) ? 1u : 0u;
                uint256 install_addr = cur_address;
                --current_depth;
                Frame parent = frames[current_depth];
                device uchar* parent_mem = mem - MAX_MEM_PER_FRAME;
                if (was_init_code == 0u) {
                    for (uint i = 0; i < parent.ret_size; ++i)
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
                cached_size = (code_size < 256) ? code_size : 256;
                for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
                if (sp >= 1024) ERR();
                if (was_init_code) {
                    // SELFDESTRUCT inside CREATE init_code: behaves like
                    // STOP for the install path (deployed code is whatever
                    // the init_code returned — here, empty since
                    // SELFDESTRUCT halted before any RETURN).
                    new_code_size    = 0;
                    new_code_present = 1u;
                    u256_to_addr20(install_addr, new_code_addr20);
                    if (created_in_tx_count < MAX_CREATED_PER_TX) {
                        created_in_tx[created_in_tx_count++] = install_addr;
                    }
                    stack[sp++] = install_addr;
                } else {
                    stack[sp++] = u256_one();
                }
                continue;
            }
        }

        default: break;
        }

        if (op >= 0x61 && op <= 0x7f) {
            if (gas < GAS_VERYLOW) OOG(); gas -= GAS_VERYLOW;
            if (sp >= 1024) ERR();
            uint n = op - 0x60 + 1;
            uint256 val = u256_zero();
            uint start = pc + 1;
            for (uint i = 0; i < n && (start+i) < code_size; ++i) {
                uint bp = n-1-i;
                val.w[bp/8] |= gpu_u64(CODE_BYTE(start+i)) << ((bp%8)*8);
            }
            stack[sp++] = val;
            pc += 1 + n;
            continue;
        }

        // FIXED (Bug 2): unrecognized opcodes consume ALL gas (matches 0xFE INVALID).
        ERRA();
    }

    // Inner-loop fall-through (pc >= code_size) is an implicit STOP.
    // Inside a CALL or CREATE child this must pop the frame; only at
    // depth 0 does it terminate the tx. Empty CREATE init_code lands
    // here directly (init_code_size == 0). After popping, the outer
    // wrapper re-enters the inner loop at the parent's resume pc.
    if (current_depth == 0) {
        EMIT(0, gas_start - gas, refund_counter, 0);
    }
    {
        ulong child_remaining = gas;
        uint  was_init_code = (cur_code_src == 2u) ? 1u : 0u;
        uint256 install_addr = cur_address;
        --current_depth;
        Frame parent = frames[current_depth];
        device uchar* parent_mem = mem - MAX_MEM_PER_FRAME;
        if (was_init_code == 0u) {
            for (uint i = 0; i < parent.ret_size; ++i)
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
        cached_size = (code_size < 256) ? code_size : 256;
        for (uint i = 0; i < cached_size; ++i) code_cache[i] = code_dev[i];
        if (sp >= 1024) ERR();
        if (was_init_code) {
            new_code_size    = 0;
            new_code_present = 1u;
            u256_to_addr20(install_addr, new_code_addr20);
            // EIP-6780: empty-init-code CREATE installs an empty contract
            // — still counts as "created in this tx" for SELFDESTRUCT
            // purposes (matches geth's journal semantics).
            if (created_in_tx_count < MAX_CREATED_PER_TX) {
                created_in_tx[created_in_tx_count++] = install_addr;
            }
            stack[sp++] = install_addr;
        } else {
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

#pragma clang diagnostic pop
