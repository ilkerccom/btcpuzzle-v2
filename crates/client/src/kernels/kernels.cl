// btcpuzzle.info client - range-scan kernel, compiled as OpenCL C *and* as
// CUDA (nvcc -x cu). The few differences are hidden behind the macros below.
//
// Each work item owns a contiguous slice of the range. Per step it handles
// 2*HALF consecutive keys around a "center" point C (key c):
//   C, C + i*G and C - i*G for i = 1..HALF-1, and C - HALF*G,
// i.e. keys c-HALF .. c+HALF-1. The +i and -i points share one inverse, and
// all inverses of a step come from a single field inversion (Montgomery's
// trick). The step ends by moving the center to C + 2*HALF*G.
//
// For every key the compressed public key is hashed (SHA-256, RIPEMD-160)
// and compared with the target hashes. A match is reported as the key's
// offset from the start of the range; the host re-checks every match.
//
// Build option: -D HALF=<n> (the host and this default must agree)

#ifndef HALF
#define HALF 512
#endif

#ifdef __CUDACC__
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned char u8;
typedef unsigned short u16;
#define KERNEL extern "C" __global__
#define RESTRICT __restrict__
#define GLOBAL
#define CONST_ARG const
#define CONST_DATA __constant__
#ifndef FN_SMALL
#define FN_SMALL __forceinline__
#endif
#ifndef FN_BIG_ATTR
#define FN_BIG_ATTR __noinline__
#endif
#define FN static __device__ FN_SMALL
#define FN_BIG static __device__ FN_BIG_ATTR
#ifndef FN_HASH_ATTR
#define FN_HASH_ATTR __forceinline__
#endif
#define FN_HASH static __device__ FN_HASH_ATTR
#define GID0 (blockIdx.x * blockDim.x + threadIdx.x)
#define ATOMIC_INC(p) atomicAdd((unsigned int *)(p), 1u)
#define LOCAL_MEM __shared__
#define LOCAL_ARG
#define LID0 threadIdx.x
#define LSIZE0 blockDim.x
#define BARRIER() __syncthreads()
#define ROTL32(x, n) __funnelshift_l((x), (x), (n))
#else
typedef uint u32;
typedef ulong u64;
typedef uchar u8;
typedef ushort u16;
#define KERNEL __kernel
#define RESTRICT restrict
#define GLOBAL __global
#define CONST_ARG __constant const
#define CONST_DATA __constant
#define FN static inline
#define FN_BIG static inline
#define FN_HASH static inline
#define GID0 get_global_id(0)
#define ATOMIC_INC(p) atomic_inc(p)
#define LOCAL_MEM __local
#define LOCAL_ARG __local
#define LID0 get_local_id(0)
#define LSIZE0 get_local_size(0)
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define ROTL32(x, n) rotate((u32)(x), (u32)(n))
#endif
#define ROTR32(x, n) ROTL32((x), 32 - (n))

typedef struct { u32 d[8]; } fe;   // little-endian 32-bit words, < p

// ------------------------------------------------------------ field mod p

FN int fe_ge_p(const fe *a) {
    for (int i = 7; i >= 2; i--)
        if (a->d[i] != 0xFFFFFFFFu) return 0;
    if (a->d[1] != 0xFFFFFFFEu) return a->d[1] > 0xFFFFFFFEu;
    return a->d[0] >= 0xFFFFFC2Fu;
}

// a += 2^256 - p (= 0x1000003D1), modulo 2^256
FN void fe_add_c(fe *a) {
    u64 c = (u64)a->d[0] + 0x3D1u;
    a->d[0] = (u32)c; c >>= 32;
    c += (u64)a->d[1] + 1u;
    a->d[1] = (u32)c; c >>= 32;
    #pragma unroll
    for (int i = 2; i < 8; i++) { c += a->d[i]; a->d[i] = (u32)c; c >>= 32; }
}

#if defined(__CUDACC__) && !defined(PORTABLE_FIELD)
// ---- CUDA: PTX carry chains ------------------------------------------------
// add/sub use 64-bit limbs (after VanitySearch by Jean-Luc Pons, GPLv3);
// mul/sqr use 32-bit limbs with multiply-add carry chains (see below).
// Results are below 2^256 but not always below p ("lazy" reduction):
// fe_canon() is applied wherever exact bits matter (hash input, y parity,
// kangaroo x). Inputs >= p are handled by mul/sqr; add/sub may misbehave
// for such inputs with probability ~2^-224 per operation, and every GPU
// result is re-checked on the CPU.
#define C64 0x1000003D1ULL
#define P0_64 0xFFFFFFFEFFFFFC2FULL
#define ADDO(c, a, b) asm volatile("add.cc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b) : "memory")
#define ADDC(c, a, b) asm volatile("addc.cc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b) : "memory")
#define ADDZ(c, a, b) asm volatile("addc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b))
#define ADDO1(c, a) asm volatile("add.cc.u64 %0, %0, %1;" : "+l"(c) : "l"(a) : "memory")
#define ADDC1(c, a) asm volatile("addc.cc.u64 %0, %0, %1;" : "+l"(c) : "l"(a) : "memory")
#define ADDZ1(c, a) asm volatile("addc.u64 %0, %0, %1;" : "+l"(c) : "l"(a))
#define SUBO(c, a, b) asm volatile("sub.cc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b) : "memory")
#define SUBC(c, a, b) asm volatile("subc.cc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b) : "memory")
#define SUBZ(c, a, b) asm volatile("subc.u64 %0, %1, %2;" : "=l"(c) : "l"(a), "l"(b))

// Multiplication with 32-bit limbs and PTX multiply-add carry chains: every
// mad.lo/hi.cc.u32 is one instruction with the carry folded in, about 30%
// fewer instructions than 64-bit limbs (mul.lo/hi.u64 expand to several
// 32-bit multiplies): kangaroo walk +12%, range scan +3% on an RTX 3090.
// The product rows are split into the even and the odd words of `a` so that
// each pass is one unbroken carry chain.
#define M32_MADLO_CC(d, a, b, c) asm volatile("mad.lo.cc.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define M32_MADCLO_CC(d, a, b, c) asm volatile("madc.lo.cc.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define M32_MADCHI_CC(d, a, b, c) asm volatile("madc.hi.cc.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define M32_MADCHI(d, a, b, c) asm volatile("madc.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define M32_ADD_CC(d, a, b) asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define M32_ADDC_CC(d, a, b) asm volatile("addc.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define M32_ADDC(d, a, b) asm volatile("addc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))

// t[i .. i+9] += a * bi * 2^(32 i). Before row i the partial product is below
// 2^(32 (i + 8)), so t[i+8] and t[i+9] are zero and take the carries.
FN void m32_row(u32 t[16], const u32 a[8], u32 bi, int i) {
    M32_MADLO_CC(t[i + 0], a[0], bi, t[i + 0]);
    M32_MADCHI_CC(t[i + 1], a[0], bi, t[i + 1]);
    M32_MADCLO_CC(t[i + 2], a[2], bi, t[i + 2]);
    M32_MADCHI_CC(t[i + 3], a[2], bi, t[i + 3]);
    M32_MADCLO_CC(t[i + 4], a[4], bi, t[i + 4]);
    M32_MADCHI_CC(t[i + 5], a[4], bi, t[i + 5]);
    M32_MADCLO_CC(t[i + 6], a[6], bi, t[i + 6]);
    M32_MADCHI_CC(t[i + 7], a[6], bi, t[i + 7]);
    M32_ADDC(t[i + 8], t[i + 8], 0u);
    M32_MADLO_CC(t[i + 1], a[1], bi, t[i + 1]);
    M32_MADCHI_CC(t[i + 2], a[1], bi, t[i + 2]);
    M32_MADCLO_CC(t[i + 3], a[3], bi, t[i + 3]);
    M32_MADCHI_CC(t[i + 4], a[3], bi, t[i + 4]);
    M32_MADCLO_CC(t[i + 5], a[5], bi, t[i + 5]);
    M32_MADCHI_CC(t[i + 6], a[5], bi, t[i + 6]);
    M32_MADCLO_CC(t[i + 7], a[7], bi, t[i + 7]);
    if (i < 7) {
        M32_MADCHI_CC(t[i + 8], a[7], bi, t[i + 8]);
        M32_ADDC(t[i + 9], t[i + 9], 0u);
    } else {
        M32_MADCHI(t[i + 8], a[7], bi, t[i + 8]);
    }
}

// t (512 bits) -> r < 2^256, congruent mod p: t_lo + t_hi * (2^32 + 977).
FN fe m32_reduce(const u32 t[16]) {
    u32 r[10];
    M32_MADLO_CC(r[0], t[8], 977u, t[0]);
    M32_MADCHI_CC(r[1], t[8], 977u, t[1]);
    M32_MADCLO_CC(r[2], t[10], 977u, t[2]);
    M32_MADCHI_CC(r[3], t[10], 977u, t[3]);
    M32_MADCLO_CC(r[4], t[12], 977u, t[4]);
    M32_MADCHI_CC(r[5], t[12], 977u, t[5]);
    M32_MADCLO_CC(r[6], t[14], 977u, t[6]);
    M32_MADCHI_CC(r[7], t[14], 977u, t[7]);
    M32_ADDC(r[8], 0u, 0u);
    M32_MADLO_CC(r[1], t[9], 977u, r[1]);
    M32_MADCHI_CC(r[2], t[9], 977u, r[2]);
    M32_MADCLO_CC(r[3], t[11], 977u, r[3]);
    M32_MADCHI_CC(r[4], t[11], 977u, r[4]);
    M32_MADCLO_CC(r[5], t[13], 977u, r[5]);
    M32_MADCHI_CC(r[6], t[13], 977u, r[6]);
    M32_MADCLO_CC(r[7], t[15], 977u, r[7]);
    M32_MADCHI(r[8], t[15], 977u, r[8]);    // at most 2^10 + 1: no carry out
    M32_ADD_CC(r[1], r[1], t[8]);
    M32_ADDC_CC(r[2], r[2], t[9]);
    M32_ADDC_CC(r[3], r[3], t[10]);
    M32_ADDC_CC(r[4], r[4], t[11]);
    M32_ADDC_CC(r[5], r[5], t[12]);
    M32_ADDC_CC(r[6], r[6], t[13]);
    M32_ADDC_CC(r[7], r[7], t[14]);
    M32_ADDC_CC(r[8], r[8], t[15]);
    M32_ADDC(r[9], 0u, 0u);
    // c = r[9]:r[8] < 2^33; c * 2^256 = c * (2^32 + 977) mod p: c*977 (below
    // 2^43) at word 0, c at word 1.
    u64 v = (u64)r[8] * 977u + ((u64)(r[9] * 977u) << 32);
    u32 lo = (u32)v, hi = (u32)(v >> 32), k1, k2;
    fe o;
    M32_ADD_CC(o.d[0], r[0], lo);
    M32_ADDC_CC(o.d[1], r[1], hi);
    M32_ADDC_CC(o.d[2], r[2], r[9]);
    M32_ADDC_CC(o.d[3], r[3], 0u);
    M32_ADDC_CC(o.d[4], r[4], 0u);
    M32_ADDC_CC(o.d[5], r[5], 0u);
    M32_ADDC_CC(o.d[6], r[6], 0u);
    M32_ADDC_CC(o.d[7], r[7], 0u);
    M32_ADDC(k1, 0u, 0u);
    M32_ADD_CC(o.d[1], o.d[1], r[8]);
    M32_ADDC_CC(o.d[2], o.d[2], 0u);
    M32_ADDC_CC(o.d[3], o.d[3], 0u);
    M32_ADDC_CC(o.d[4], o.d[4], 0u);
    M32_ADDC_CC(o.d[5], o.d[5], 0u);
    M32_ADDC_CC(o.d[6], o.d[6], 0u);
    M32_ADDC_CC(o.d[7], o.d[7], 0u);
    M32_ADDC(k2, 0u, 0u);
    // The sum is below 2^256 + 2^66, so it wraps at most once, and then the
    // remainder is below 2^66: adding 2^32 + 977 cannot carry past word 2.
    u32 k = k1 + k2;
    M32_ADD_CC(o.d[0], o.d[0], k * 977u);
    M32_ADDC_CC(o.d[1], o.d[1], k);
    M32_ADDC(o.d[2], o.d[2], 0u);
    return o;
}

FN fe fe_mul(fe A, fe B) {
    u32 t[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) m32_row(t, A.d, B.d[i], i);
    return m32_reduce(t);
}

// Cross products a[i] * a[j] for j = j0, j0 + 2, ... (j > i), added into t
// with one carry chain; the carry is carried up to word i + 9 (the partial
// sum after row i is below 2^(32 (i + 9))).
FN void s32_pass(u32 t[16], const u32 a[8], int i, int j0) {
    M32_MADLO_CC(t[i + j0], a[i], a[j0], t[i + j0]);
    M32_MADCHI_CC(t[i + j0 + 1], a[i], a[j0], t[i + j0 + 1]);
    int w = i + j0 + 2;
    #pragma unroll
    for (int j = j0 + 2; j < 8; j += 2) {
        M32_MADCLO_CC(t[i + j], a[i], a[j], t[i + j]);
        M32_MADCHI_CC(t[i + j + 1], a[i], a[j], t[i + j + 1]);
        w = i + j + 2;
    }
    #pragma unroll
    for (; w < 16 && w <= i + 9; w++) M32_ADDC_CC(t[w], t[w], 0u);
}

// a^2: the 28 cross products once, doubled, plus the 8 squares.
FN fe fe_sqr(fe A) {
    u32 t[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 7; i++) {
        s32_pass(t, A.d, i, i + 1);
        if (i + 2 < 8) s32_pass(t, A.d, i, i + 2);
    }
    #pragma unroll
    for (int k = 15; k > 0; k--) t[k] = __funnelshift_l(t[k - 1], t[k], 1);
    t[0] <<= 1;
    M32_MADLO_CC(t[0], A.d[0], A.d[0], t[0]);
    M32_MADCHI_CC(t[1], A.d[0], A.d[0], t[1]);
    #pragma unroll
    for (int i = 1; i < 7; i++) {
        M32_MADCLO_CC(t[2 * i], A.d[i], A.d[i], t[2 * i]);
        M32_MADCHI_CC(t[2 * i + 1], A.d[i], A.d[i], t[2 * i + 1]);
    }
    M32_MADCLO_CC(t[14], A.d[7], A.d[7], t[14]);
    M32_MADCHI(t[15], A.d[7], A.d[7], t[15]);
    return m32_reduce(t);
}

FN void to64(const fe *a, u64 r[4]) {
    #pragma unroll
    for (int i = 0; i < 4; i++) r[i] = (u64)a->d[2 * i] | ((u64)a->d[2 * i + 1] << 32);
}

FN fe from64(const u64 r[4]) {
    fe o;
    #pragma unroll
    for (int i = 0; i < 4; i++) { o.d[2 * i] = (u32)r[i]; o.d[2 * i + 1] = (u32)(r[i] >> 32); }
    return o;
}


FN fe fe_sub(fe A, fe B) {
    u64 a[4], b[4], r[4], t;
    to64(&A, a); to64(&B, b);
    SUBO(r[0], a[0], b[0]); SUBC(r[1], a[1], b[1]); SUBC(r[2], a[2], b[2]); SUBC(r[3], a[3], b[3]);
    SUBZ(t, 0ULL, 0ULL);            // all ones on borrow: add p back
    ADDO1(r[0], P0_64 & t); ADDC1(r[1], t); ADDC1(r[2], t); ADDZ1(r[3], t);
    return from64(r);
}

FN fe fe_add(fe A, fe B) {
    u64 a[4], b[4], r[4], c;
    to64(&A, a); to64(&B, b);
    ADDO(r[0], a[0], b[0]); ADDC(r[1], a[1], b[1]); ADDC(r[2], a[2], b[2]); ADDC(r[3], a[3], b[3]);
    ADDZ(c, 0ULL, 0ULL);            // on overflow subtract p, i.e. add 2^256 - p
    ADDO1(r[0], C64 & (0ULL - c)); ADDC1(r[1], 0ULL); ADDC1(r[2], 0ULL); ADDZ1(r[3], 0ULL);
    return from64(r);
}

#else
// ---- Portable (OpenCL): 32-bit limbs, always fully reduced ------------------
FN fe fe_add(fe a, fe b) {
    fe r; u64 c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) { c += (u64)a.d[i] + b.d[i]; r.d[i] = (u32)c; c >>= 32; }
    if (c) fe_add_c(&r);
    if (fe_ge_p(&r)) fe_add_c(&r);
    return r;
}

FN fe fe_sub(fe a, fe b) {
    fe r; u32 br = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)a.d[i] - b.d[i] - br;
        r.d[i] = (u32)t; br = (u32)(t >> 63);
    }
    if (br) {   // r = a - b + 2^256; subtract 0x1000003D1 to get a - b + p
        u64 t = (u64)r.d[0] - 0x3D1u; r.d[0] = (u32)t; u32 b2 = (u32)(t >> 63);
        t = (u64)r.d[1] - 1u - b2;    r.d[1] = (u32)t; b2 = (u32)(t >> 63);
        #pragma unroll
        for (int i = 2; i < 8; i++) { t = (u64)r.d[i] - b2; r.d[i] = (u32)t; b2 = (u32)(t >> 63); }
    }
    return r;
}

// value = t[0..8] + t[8..16] * (2^32 + 977), reduced below p
FN fe fe_reduce512(const u32 t[16]) {
    fe r; u64 c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (u64)t[i] + (u64)t[8 + i] * 977u;
        if (i > 0) c += t[7 + i];
        r.d[i] = (u32)c; c >>= 32;
    }
    c += t[15];
    // fold the overflow (c * 2^256) once more
    u64 top = c;
    c = (u64)r.d[0] + top * 977u; r.d[0] = (u32)c; c >>= 32;
    c += (u64)r.d[1] + top;       r.d[1] = (u32)c; c >>= 32;
    #pragma unroll
    for (int i = 2; i < 8; i++) { c += r.d[i]; r.d[i] = (u32)c; c >>= 32; }
    if (c) fe_add_c(&r);
    if (fe_ge_p(&r)) fe_add_c(&r);
    return r;
}


FN fe fe_mul(fe a, fe b) {
    u32 t[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 c = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            c += (u64)a.d[i] * b.d[j] + t[i + j];
            t[i + j] = (u32)c; c >>= 32;
        }
        t[i + 8] = (u32)c;
    }
    return fe_reduce512(t);
}


// a^2 with the cross products computed once (36 word products instead of 64).
FN fe fe_sqr(fe a) {
    u32 t[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
    #pragma unroll
    for (int i = 0; i < 7; i++) {
        u64 c = 0;
        #pragma unroll
        for (int j = i + 1; j < 8; j++) {
            c += (u64)a.d[i] * a.d[j] + t[i + j];
            t[i + j] = (u32)c; c >>= 32;
        }
        t[i + 8] = (u32)c;
    }
    // double the cross products, then add the squares a_i^2 at position 2i
    u32 top = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) { u32 v = t[i]; t[i] = (v << 1) | top; top = v >> 31; }
    u64 c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 sq = (u64)a.d[i] * a.d[i];
        c += (u64)t[2 * i] + (u32)sq;       t[2 * i] = (u32)c;     c >>= 32;
        c += (u64)t[2 * i + 1] + (sq >> 32); t[2 * i + 1] = (u32)c; c >>= 32;
    }
    return fe_reduce512(t);
}

#endif

FN fe fe_neg(fe a) {
    fe z;
    #pragma unroll
    for (int i = 0; i < 8; i++) z.d[i] = 0;
    return fe_sub(z, a);
}

// The canonical value (< p) of a lazily reduced element.
FN fe fe_canon(fe a) {
    if (fe_ge_p(&a)) fe_add_c(&a);
    return a;
}
FN fe fe_sqr_n(fe a, int n) {
    for (int i = 0; i < n; i++) a = fe_sqr(a);
    return a;
}

// a^(p-2), with the addition chain of libsecp256k1 (255 squarings, 15 multiplications).
FN_BIG fe fe_inv(fe a) {
    fe x2 = fe_mul(fe_sqr(a), a);
    fe x3 = fe_mul(fe_sqr(x2), a);
    fe x6 = fe_mul(fe_sqr_n(x3, 3), x3);
    fe x9 = fe_mul(fe_sqr_n(x6, 3), x3);
    fe x11 = fe_mul(fe_sqr_n(x9, 2), x2);
    fe x22 = fe_mul(fe_sqr_n(x11, 11), x11);
    fe x44 = fe_mul(fe_sqr_n(x22, 22), x22);
    fe x88 = fe_mul(fe_sqr_n(x44, 44), x44);
    fe x176 = fe_mul(fe_sqr_n(x88, 88), x88);
    fe x220 = fe_mul(fe_sqr_n(x176, 44), x44);
    fe x223 = fe_mul(fe_sqr_n(x220, 3), x3);
    fe t1 = fe_mul(fe_sqr_n(x223, 23), x22);
    t1 = fe_mul(fe_sqr_n(t1, 5), a);
    t1 = fe_mul(fe_sqr_n(t1, 3), x2);
    return fe_mul(fe_sqr_n(t1, 2), a);
}

#ifdef __CUDACC__
// Field inversion by a binary GCD with 30-bit transition matrices (Bernstein
// and Yang, "Fast constant-time gcd computation and modular inversion", in a
// variable-time form). Adapted from RCKangaroo by RetiredCoder (GPLv3),
// RCGpuUtils.h InvModP. Values are 288-bit two's complement (9 words). Used
// for the kangaroo walk's one inversion per step, where it is about three
// times cheaper than Fermat's a^(p-2).
#define I32_ADD_CC(d, a, b) asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_ADDC_CC(d, a, b) asm volatile("addc.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_ADDC(d, a, b) asm volatile("addc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_SUB_CC(d, a, b) asm volatile("sub.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_SUBC_CC(d, a, b) asm volatile("subc.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_SUBC(d, a, b) asm volatile("subc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
#define I32_MADC_LO(d, a, b, c) asm volatile("madc.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define I32_MUL_WIDE(d, a, b) asm volatile("mul.wide.u32 %0, %1, %2;" : "=l"(d) : "r"(a), "r"(b))

FN void i288_add(u32 *r, const u32 *a, const u32 *b) {
    I32_ADD_CC(r[0], a[0], b[0]);
    I32_ADDC_CC(r[1], a[1], b[1]);
    I32_ADDC_CC(r[2], a[2], b[2]);
    I32_ADDC_CC(r[3], a[3], b[3]);
    I32_ADDC_CC(r[4], a[4], b[4]);
    I32_ADDC_CC(r[5], a[5], b[5]);
    I32_ADDC_CC(r[6], a[6], b[6]);
    I32_ADDC_CC(r[7], a[7], b[7]);
    I32_ADDC(r[8], a[8], b[8]);
}

FN void i288_neg(u32 *r) {
    I32_SUB_CC(r[0], 0u, r[0]);
    I32_SUBC_CC(r[1], 0u, r[1]);
    I32_SUBC_CC(r[2], 0u, r[2]);
    I32_SUBC_CC(r[3], 0u, r[3]);
    I32_SUBC_CC(r[4], 0u, r[4]);
    I32_SUBC_CC(r[5], 0u, r[5]);
    I32_SUBC_CC(r[6], 0u, r[6]);
    I32_SUBC_CC(r[7], 0u, r[7]);
    I32_SUBC(r[8], 0u, r[8]);
}

// r = v * m for a signed 32-bit m (|m| <= 2^30).
FN void i288_mul_i32(u32 *r, const u32 *v, int m) {
    u32 um = (u32)(m < 0 ? -m : m);
    u64 p0, p1, p2, p3, q0, q1, q2, q3;
    I32_MUL_WIDE(p0, v[0], um);
    I32_MUL_WIDE(p1, v[2], um);
    I32_MUL_WIDE(p2, v[4], um);
    I32_MUL_WIDE(p3, v[6], um);
    I32_MUL_WIDE(q0, v[1], um);
    I32_MUL_WIDE(q1, v[3], um);
    I32_MUL_WIDE(q2, v[5], um);
    I32_MUL_WIDE(q3, v[7], um);
    r[0] = (u32)p0;
    I32_ADD_CC(r[1], (u32)(p0 >> 32), (u32)q0);
    I32_ADDC_CC(r[2], (u32)p1, (u32)(q0 >> 32));
    I32_ADDC_CC(r[3], (u32)(p1 >> 32), (u32)q1);
    I32_ADDC_CC(r[4], (u32)p2, (u32)(q1 >> 32));
    I32_ADDC_CC(r[5], (u32)(p2 >> 32), (u32)q2);
    I32_ADDC_CC(r[6], (u32)p3, (u32)(q2 >> 32));
    I32_ADDC_CC(r[7], (u32)(p3 >> 32), (u32)q3);
    I32_MADC_LO(r[8], v[8], um, (u32)(q3 >> 32));
    if (m < 0) i288_neg(r);
}

FN void i288_set_i32(u32 *r, int v) {
    r[0] = (u32)v;
    u32 s = v < 0 ? 0xFFFFFFFFu : 0u;
    #pragma unroll
    for (int i = 1; i < 9; i++) r[i] = s;
}

// r = p * m for 0 <= m < 2^30 (the multiple of p that makes a value divisible
// by 2^30 when added).
FN void i288_mul_p(u32 *r, u32 m) {
    u64 t;
    I32_MUL_WIDE(t, m, 977u);
    u32 t0 = (u32)t, t1, t2;
    I32_ADD_CC(t1, (u32)(t >> 32), m);
    I32_ADDC(t2, 0u, 0u);
    I32_SUB_CC(r[0], 0u, t0);
    I32_SUBC_CC(r[1], 0u, t1);
    I32_SUBC_CC(r[2], 0u, t2);
    I32_SUBC_CC(r[3], 0u, 0u);
    I32_SUBC_CC(r[4], 0u, 0u);
    I32_SUBC_CC(r[5], 0u, 0u);
    I32_SUBC_CC(r[6], 0u, 0u);
    I32_SUBC_CC(r[7], 0u, 0u);
    I32_SUBC(r[8], m, 0u);
}

FN void i288_shr30(u32 *r) {
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = __funnelshift_r(r[i], r[i + 1], 30);
    r[8] = (u32)(((int)r[8]) >> 30);
}

FN void i288_add_p(u32 *r) {
    I32_ADD_CC(r[0], r[0], 0xFFFFFC2Fu);
    I32_ADDC_CC(r[1], r[1], 0xFFFFFFFEu);
    I32_ADDC_CC(r[2], r[2], 0xFFFFFFFFu);
    I32_ADDC_CC(r[3], r[3], 0xFFFFFFFFu);
    I32_ADDC_CC(r[4], r[4], 0xFFFFFFFFu);
    I32_ADDC_CC(r[5], r[5], 0xFFFFFFFFu);
    I32_ADDC_CC(r[6], r[6], 0xFFFFFFFFu);
    I32_ADDC_CC(r[7], r[7], 0xFFFFFFFFu);
    I32_ADDC(r[8], r[8], 0u);
}

FN void i288_sub_p(u32 *r) {
    I32_SUB_CC(r[0], r[0], 0xFFFFFC2Fu);
    I32_SUBC_CC(r[1], r[1], 0xFFFFFFFEu);
    I32_SUBC_CC(r[2], r[2], 0xFFFFFFFFu);
    I32_SUBC_CC(r[3], r[3], 0xFFFFFFFFu);
    I32_SUBC_CC(r[4], r[4], 0xFFFFFFFFu);
    I32_SUBC_CC(r[5], r[5], 0xFFFFFFFFu);
    I32_SUBC_CC(r[6], r[6], 0xFFFFFFFFu);
    I32_SUBC_CC(r[7], r[7], 0xFFFFFFFFu);
    I32_SUBC(r[8], r[8], 0u);
}

// Up to 30 division steps on the low words of f (modp) and g (val); the
// transition matrix m (scaled by 2^30) and the state kbnt are updated.
#define GCD_SHIFT() { m[0] = (int)((u32)m[0] << idx); m[1] = (int)((u32)m[1] << idx); kbnt -= idx; g >>= idx; }
#define GCD_SWAP() { kbnt = -kbnt; int t_ = -f; f = g; g = t_; t_ = -m[0]; m[0] = m[2]; m[2] = t_; \
                     t_ = -m[1]; m[1] = m[3]; m[3] = t_; }
FN void gcd_divsteps(int m[4], int *kb, int f, int g) {
    int kbnt = *kb;
    m[0] = m[3] = 1;
    m[1] = m[2] = 0;
    int idx = __ffs(g | 0x40000000) - 1;
    GCD_SHIFT();
    int cnt = 30 - idx;
    while (cnt > 0) {
        if (kbnt < 0) GCD_SWAP();
        int mx = (kbnt + 1 < cnt) ? 31 - kbnt : 32 - cnt;
        // Signed overflow is avoided: the arithmetic is modulo 2^32.
        u32 mul = ((0u - (u32)f) * (u32)g) & 7u;
        mul &= 0xFFFFFFFFu >> mx;
        g = (int)((u32)g + (u32)f * mul);
        m[2] = (int)((u32)m[2] + (u32)m[0] * mul);
        m[3] = (int)((u32)m[3] + (u32)m[1] * mul);
        idx = __ffs(g | (1 << cnt)) - 1;
        GCD_SHIFT();
        cnt -= idx;
    }
    *kb = kbnt;
}

// (f, g) = (m0 f + m1 g, m2 f + m3 g) / 2^30.
FN void gcd_apply_fg(u32 *f, u32 *g, const int m[4]) {
    u32 t0[9], t1[9], t2[9], t3[9];
    i288_mul_i32(t0, f, m[0]);
    i288_mul_i32(t1, g, m[1]);
    i288_mul_i32(t2, f, m[2]);
    i288_mul_i32(t3, g, m[3]);
    i288_add(f, t0, t1);
    i288_shr30(f);
    i288_add(g, t2, t3);
    i288_shr30(g);
}

// x = (x0 + x1 - p*k) / 2^30, with k chosen so that the sum is divisible by
// 2^30 (0xD2253531 = -1/p mod 2^32).
FN void gcd_reduce(u32 *x, const u32 *x0, const u32 *x1) {
    i288_mul_p(x, ((x0[0] + x1[0]) * 0xD2253531u) & 0x3FFFFFFFu);
    i288_add(x, x, x0);
    i288_add(x, x, x1);
    i288_shr30(x);
}

FN fe fe_inv_gcd(fe in) {
    fe c = fe_canon(in);
    u32 f[9], g[9], d[9], e[9], z[9];
    f[0] = 0xFFFFFC2Fu; f[1] = 0xFFFFFFFEu;
    #pragma unroll
    for (int i = 2; i < 8; i++) f[i] = 0xFFFFFFFFu;
    f[8] = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) g[i] = c.d[i];
    g[8] = 0;
    #pragma unroll
    for (int i = 0; i < 9; i++) z[i] = 0;
    int m[4];
    int kbnt = -1;
    gcd_divsteps(m, &kbnt, (int)f[0], (int)g[0]);
    gcd_apply_fg(f, g, m);
    // d, e: the coefficients of the input (start 0 and 1) under the same
    // matrices, kept below p up to sign and divided by 2^30 per round.
    u32 t1[9], t3[9];
    i288_set_i32(t1, m[1]);
    i288_set_i32(t3, m[3]);
    gcd_reduce(d, t1, z);
    gcd_reduce(e, t3, z);
    u32 t0[9];
    while (1) {
        gcd_divsteps(m, &kbnt, (int)f[0], (int)g[0]);
        gcd_apply_fg(f, g, m);
        i288_mul_i32(t0, d, m[0]);
        i288_mul_i32(t1, e, m[1]);
        u32 o = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) o |= g[i];
        if (o == 0) break;
        u32 t2[9];
        i288_mul_i32(t2, d, m[2]);
        i288_mul_i32(t3, e, m[3]);
        gcd_reduce(d, t0, t1);
        gcd_reduce(e, t2, t3);
    }
    gcd_reduce(d, t0, t1);
    if ((int)f[8] < 0) i288_neg(d);
    while ((int)d[8] < 0) i288_add_p(d);
    while ((int)d[8] > 0) i288_sub_p(d);
    fe r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.d[i] = d[i];
    return r;
}
#endif


// ------------------------------------------------------------------ SHA-256

CONST_DATA u32 SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };

// SHA-256 of the 33-byte compressed key (prefix, x big-endian).
FN_HASH void sha256_pubkey(u32 prefix, const fe *x, u32 h[8]) {
    u32 w[64];
    w[0] = (prefix << 24) | (x->d[7] >> 8);
    #pragma unroll
    for (int k = 1; k < 8; k++) w[k] = (x->d[8 - k] << 24) | (x->d[7 - k] >> 8);
    w[8] = (x->d[0] << 24) | 0x00800000u;
    for (int k = 9; k < 15; k++) w[k] = 0;
    w[15] = 264;
    #pragma unroll
    for (int k = 16; k < 64; k++) {
        u32 s0 = ROTR32(w[k - 15], 7) ^ ROTR32(w[k - 15], 18) ^ (w[k - 15] >> 3);
        u32 s1 = ROTR32(w[k - 2], 17) ^ ROTR32(w[k - 2], 19) ^ (w[k - 2] >> 10);
        w[k] = w[k - 16] + s0 + w[k - 7] + s1;
    }
    u32 a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
    u32 e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, hh = 0x5be0cd19;
    #pragma unroll
    for (int k = 0; k < 64; k++) {
        u32 S1 = ROTR32(e, 6) ^ ROTR32(e, 11) ^ ROTR32(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        u32 t1 = hh + S1 + ch + SHA_K[k] + w[k];
        u32 S0 = ROTR32(a, 2) ^ ROTR32(a, 13) ^ ROTR32(a, 22);
        u32 mj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] = a + 0x6a09e667; h[1] = b + 0xbb67ae85; h[2] = c + 0x3c6ef372; h[3] = d + 0xa54ff53a;
    h[4] = e + 0x510e527f; h[5] = f + 0x9b05688c; h[6] = g + 0x1f83d9ab; h[7] = hh + 0x5be0cd19;
}

// --------------------------------------------------------------- RIPEMD-160

// The 160 steps are written out with literal word indexes, shifts and
// constants (generated), so that the message stays in registers on every
// compiler: CUDA cannot constant-fold reads from __constant__ tables.
#define RMD_F0(x, y, z) ((x) ^ (y) ^ (z))
#define RMD_F1(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define RMD_F2(x, y, z) (((x) | ~(y)) ^ (z))
#define RMD_F3(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define RMD_F4(x, y, z) ((x) ^ ((y) | ~(z)))
#define RMD_L(F, x, k, s) { u32 t_ = ROTL32(al + F(bl, cl, dl) + (x) + (k), (s)) + el; \
    al = el; el = dl; dl = ROTL32(cl, 10); cl = bl; bl = t_; }
#define RMD_R(F, x, k, s) { u32 t_ = ROTL32(ar + F(br, cr, dr) + (x) + (k), (s)) + er; \
    ar = er; er = dr; dr = ROTL32(cr, 10); cr = br; br = t_; }

// RIPEMD-160 of a 32-byte message given as 8 big-endian words (a SHA-256 digest).
FN_HASH void ripemd160_32(const u32 m[8], u32 out[5]) {
    u32 X[16];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        u32 v = m[k];
        X[k] = (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
    }
    X[8] = 0x80; for (int k = 9; k < 14; k++) X[k] = 0;
    X[14] = 256; X[15] = 0;

    u32 al = 0x67452301, bl = 0xEFCDAB89, cl = 0x98BADCFE, dl = 0x10325476, el = 0xC3D2E1F0;
    u32 ar = al, br = bl, cr = cl, dr = dl, er = el;
    RMD_L(RMD_F0, X[0], 0x00000000u, 11); RMD_R(RMD_F4, X[5], 0x50A28BE6u, 8);
    RMD_L(RMD_F0, X[1], 0x00000000u, 14); RMD_R(RMD_F4, X[14], 0x50A28BE6u, 9);
    RMD_L(RMD_F0, X[2], 0x00000000u, 15); RMD_R(RMD_F4, X[7], 0x50A28BE6u, 9);
    RMD_L(RMD_F0, X[3], 0x00000000u, 12); RMD_R(RMD_F4, X[0], 0x50A28BE6u, 11);
    RMD_L(RMD_F0, X[4], 0x00000000u, 5); RMD_R(RMD_F4, X[9], 0x50A28BE6u, 13);
    RMD_L(RMD_F0, X[5], 0x00000000u, 8); RMD_R(RMD_F4, X[2], 0x50A28BE6u, 15);
    RMD_L(RMD_F0, X[6], 0x00000000u, 7); RMD_R(RMD_F4, X[11], 0x50A28BE6u, 15);
    RMD_L(RMD_F0, X[7], 0x00000000u, 9); RMD_R(RMD_F4, X[4], 0x50A28BE6u, 5);
    RMD_L(RMD_F0, X[8], 0x00000000u, 11); RMD_R(RMD_F4, X[13], 0x50A28BE6u, 7);
    RMD_L(RMD_F0, X[9], 0x00000000u, 13); RMD_R(RMD_F4, X[6], 0x50A28BE6u, 7);
    RMD_L(RMD_F0, X[10], 0x00000000u, 14); RMD_R(RMD_F4, X[15], 0x50A28BE6u, 8);
    RMD_L(RMD_F0, X[11], 0x00000000u, 15); RMD_R(RMD_F4, X[8], 0x50A28BE6u, 11);
    RMD_L(RMD_F0, X[12], 0x00000000u, 6); RMD_R(RMD_F4, X[1], 0x50A28BE6u, 14);
    RMD_L(RMD_F0, X[13], 0x00000000u, 7); RMD_R(RMD_F4, X[10], 0x50A28BE6u, 14);
    RMD_L(RMD_F0, X[14], 0x00000000u, 9); RMD_R(RMD_F4, X[3], 0x50A28BE6u, 12);
    RMD_L(RMD_F0, X[15], 0x00000000u, 8); RMD_R(RMD_F4, X[12], 0x50A28BE6u, 6);
    RMD_L(RMD_F1, X[7], 0x5A827999u, 7); RMD_R(RMD_F3, X[6], 0x5C4DD124u, 9);
    RMD_L(RMD_F1, X[4], 0x5A827999u, 6); RMD_R(RMD_F3, X[11], 0x5C4DD124u, 13);
    RMD_L(RMD_F1, X[13], 0x5A827999u, 8); RMD_R(RMD_F3, X[3], 0x5C4DD124u, 15);
    RMD_L(RMD_F1, X[1], 0x5A827999u, 13); RMD_R(RMD_F3, X[7], 0x5C4DD124u, 7);
    RMD_L(RMD_F1, X[10], 0x5A827999u, 11); RMD_R(RMD_F3, X[0], 0x5C4DD124u, 12);
    RMD_L(RMD_F1, X[6], 0x5A827999u, 9); RMD_R(RMD_F3, X[13], 0x5C4DD124u, 8);
    RMD_L(RMD_F1, X[15], 0x5A827999u, 7); RMD_R(RMD_F3, X[5], 0x5C4DD124u, 9);
    RMD_L(RMD_F1, X[3], 0x5A827999u, 15); RMD_R(RMD_F3, X[10], 0x5C4DD124u, 11);
    RMD_L(RMD_F1, X[12], 0x5A827999u, 7); RMD_R(RMD_F3, X[14], 0x5C4DD124u, 7);
    RMD_L(RMD_F1, X[0], 0x5A827999u, 12); RMD_R(RMD_F3, X[15], 0x5C4DD124u, 7);
    RMD_L(RMD_F1, X[9], 0x5A827999u, 15); RMD_R(RMD_F3, X[8], 0x5C4DD124u, 12);
    RMD_L(RMD_F1, X[5], 0x5A827999u, 9); RMD_R(RMD_F3, X[12], 0x5C4DD124u, 7);
    RMD_L(RMD_F1, X[2], 0x5A827999u, 11); RMD_R(RMD_F3, X[4], 0x5C4DD124u, 6);
    RMD_L(RMD_F1, X[14], 0x5A827999u, 7); RMD_R(RMD_F3, X[9], 0x5C4DD124u, 15);
    RMD_L(RMD_F1, X[11], 0x5A827999u, 13); RMD_R(RMD_F3, X[1], 0x5C4DD124u, 13);
    RMD_L(RMD_F1, X[8], 0x5A827999u, 12); RMD_R(RMD_F3, X[2], 0x5C4DD124u, 11);
    RMD_L(RMD_F2, X[3], 0x6ED9EBA1u, 11); RMD_R(RMD_F2, X[15], 0x6D703EF3u, 9);
    RMD_L(RMD_F2, X[10], 0x6ED9EBA1u, 13); RMD_R(RMD_F2, X[5], 0x6D703EF3u, 7);
    RMD_L(RMD_F2, X[14], 0x6ED9EBA1u, 6); RMD_R(RMD_F2, X[1], 0x6D703EF3u, 15);
    RMD_L(RMD_F2, X[4], 0x6ED9EBA1u, 7); RMD_R(RMD_F2, X[3], 0x6D703EF3u, 11);
    RMD_L(RMD_F2, X[9], 0x6ED9EBA1u, 14); RMD_R(RMD_F2, X[7], 0x6D703EF3u, 8);
    RMD_L(RMD_F2, X[15], 0x6ED9EBA1u, 9); RMD_R(RMD_F2, X[14], 0x6D703EF3u, 6);
    RMD_L(RMD_F2, X[8], 0x6ED9EBA1u, 13); RMD_R(RMD_F2, X[6], 0x6D703EF3u, 6);
    RMD_L(RMD_F2, X[1], 0x6ED9EBA1u, 15); RMD_R(RMD_F2, X[9], 0x6D703EF3u, 14);
    RMD_L(RMD_F2, X[2], 0x6ED9EBA1u, 14); RMD_R(RMD_F2, X[11], 0x6D703EF3u, 12);
    RMD_L(RMD_F2, X[7], 0x6ED9EBA1u, 8); RMD_R(RMD_F2, X[8], 0x6D703EF3u, 13);
    RMD_L(RMD_F2, X[0], 0x6ED9EBA1u, 13); RMD_R(RMD_F2, X[12], 0x6D703EF3u, 5);
    RMD_L(RMD_F2, X[6], 0x6ED9EBA1u, 6); RMD_R(RMD_F2, X[2], 0x6D703EF3u, 14);
    RMD_L(RMD_F2, X[13], 0x6ED9EBA1u, 5); RMD_R(RMD_F2, X[10], 0x6D703EF3u, 13);
    RMD_L(RMD_F2, X[11], 0x6ED9EBA1u, 12); RMD_R(RMD_F2, X[0], 0x6D703EF3u, 13);
    RMD_L(RMD_F2, X[5], 0x6ED9EBA1u, 7); RMD_R(RMD_F2, X[4], 0x6D703EF3u, 7);
    RMD_L(RMD_F2, X[12], 0x6ED9EBA1u, 5); RMD_R(RMD_F2, X[13], 0x6D703EF3u, 5);
    RMD_L(RMD_F3, X[1], 0x8F1BBCDCu, 11); RMD_R(RMD_F1, X[8], 0x7A6D76E9u, 15);
    RMD_L(RMD_F3, X[9], 0x8F1BBCDCu, 12); RMD_R(RMD_F1, X[6], 0x7A6D76E9u, 5);
    RMD_L(RMD_F3, X[11], 0x8F1BBCDCu, 14); RMD_R(RMD_F1, X[4], 0x7A6D76E9u, 8);
    RMD_L(RMD_F3, X[10], 0x8F1BBCDCu, 15); RMD_R(RMD_F1, X[1], 0x7A6D76E9u, 11);
    RMD_L(RMD_F3, X[0], 0x8F1BBCDCu, 14); RMD_R(RMD_F1, X[3], 0x7A6D76E9u, 14);
    RMD_L(RMD_F3, X[8], 0x8F1BBCDCu, 15); RMD_R(RMD_F1, X[11], 0x7A6D76E9u, 14);
    RMD_L(RMD_F3, X[12], 0x8F1BBCDCu, 9); RMD_R(RMD_F1, X[15], 0x7A6D76E9u, 6);
    RMD_L(RMD_F3, X[4], 0x8F1BBCDCu, 8); RMD_R(RMD_F1, X[0], 0x7A6D76E9u, 14);
    RMD_L(RMD_F3, X[13], 0x8F1BBCDCu, 9); RMD_R(RMD_F1, X[5], 0x7A6D76E9u, 6);
    RMD_L(RMD_F3, X[3], 0x8F1BBCDCu, 14); RMD_R(RMD_F1, X[12], 0x7A6D76E9u, 9);
    RMD_L(RMD_F3, X[7], 0x8F1BBCDCu, 5); RMD_R(RMD_F1, X[2], 0x7A6D76E9u, 12);
    RMD_L(RMD_F3, X[15], 0x8F1BBCDCu, 6); RMD_R(RMD_F1, X[13], 0x7A6D76E9u, 9);
    RMD_L(RMD_F3, X[14], 0x8F1BBCDCu, 8); RMD_R(RMD_F1, X[9], 0x7A6D76E9u, 12);
    RMD_L(RMD_F3, X[5], 0x8F1BBCDCu, 6); RMD_R(RMD_F1, X[7], 0x7A6D76E9u, 5);
    RMD_L(RMD_F3, X[6], 0x8F1BBCDCu, 5); RMD_R(RMD_F1, X[10], 0x7A6D76E9u, 15);
    RMD_L(RMD_F3, X[2], 0x8F1BBCDCu, 12); RMD_R(RMD_F1, X[14], 0x7A6D76E9u, 8);
    RMD_L(RMD_F4, X[4], 0xA953FD4Eu, 9); RMD_R(RMD_F0, X[12], 0x00000000u, 8);
    RMD_L(RMD_F4, X[0], 0xA953FD4Eu, 15); RMD_R(RMD_F0, X[15], 0x00000000u, 5);
    RMD_L(RMD_F4, X[5], 0xA953FD4Eu, 5); RMD_R(RMD_F0, X[10], 0x00000000u, 12);
    RMD_L(RMD_F4, X[9], 0xA953FD4Eu, 11); RMD_R(RMD_F0, X[4], 0x00000000u, 9);
    RMD_L(RMD_F4, X[7], 0xA953FD4Eu, 6); RMD_R(RMD_F0, X[1], 0x00000000u, 12);
    RMD_L(RMD_F4, X[12], 0xA953FD4Eu, 8); RMD_R(RMD_F0, X[5], 0x00000000u, 5);
    RMD_L(RMD_F4, X[2], 0xA953FD4Eu, 13); RMD_R(RMD_F0, X[8], 0x00000000u, 14);
    RMD_L(RMD_F4, X[10], 0xA953FD4Eu, 12); RMD_R(RMD_F0, X[7], 0x00000000u, 6);
    RMD_L(RMD_F4, X[14], 0xA953FD4Eu, 5); RMD_R(RMD_F0, X[6], 0x00000000u, 8);
    RMD_L(RMD_F4, X[1], 0xA953FD4Eu, 12); RMD_R(RMD_F0, X[2], 0x00000000u, 13);
    RMD_L(RMD_F4, X[3], 0xA953FD4Eu, 13); RMD_R(RMD_F0, X[13], 0x00000000u, 6);
    RMD_L(RMD_F4, X[8], 0xA953FD4Eu, 14); RMD_R(RMD_F0, X[14], 0x00000000u, 5);
    RMD_L(RMD_F4, X[11], 0xA953FD4Eu, 11); RMD_R(RMD_F0, X[0], 0x00000000u, 15);
    RMD_L(RMD_F4, X[6], 0xA953FD4Eu, 8); RMD_R(RMD_F0, X[3], 0x00000000u, 13);
    RMD_L(RMD_F4, X[15], 0xA953FD4Eu, 5); RMD_R(RMD_F0, X[9], 0x00000000u, 11);
    RMD_L(RMD_F4, X[13], 0xA953FD4Eu, 6); RMD_R(RMD_F0, X[11], 0x00000000u, 11);

    u32 t = 0xEFCDAB89 + cl + dr;
    out[1] = 0x98BADCFE + dl + er;
    out[2] = 0x10325476 + el + ar;
    out[3] = 0xC3D2E1F0 + al + br;
    out[4] = 0x67452301 + bl + cr;
    out[0] = t;
}
// ------------------------------------------------------------------- kernel

#ifdef __CUDACC__
// Target hashes (up to 128 addresses: the target and its proof addresses).
CONST_DATA u32 TGT_C[128 * 5];
#endif

FN_BIG void check_point(const fe *x, const fe *y, u64 offset,
                    CONST_ARG u32 *targets, u32 ntargets,
                    volatile GLOBAL u32 *out_count, GLOBAL u64 *out_keys, u32 out_max) {
    u32 sh[8], h[5];
#ifdef BENCH_NO_HASH
    #pragma unroll
    for (int i = 0; i < 5; i++) h[i] = x->d[i] ^ y->d[0];
    (void)sh;
#else
    // Exact bits matter here: hash the canonical x with the parity of the canonical y.
    fe xc = fe_canon(*x), yc = fe_canon(*y);
    sha256_pubkey((yc.d[0] & 1u) ? 0x03u : 0x02u, &xc, sh);
    ripemd160_32(sh, h);
#endif
    for (u32 t = 0; t < ntargets; t++) {
#ifdef __CUDACC__
        const u32 *tg = TGT_C + t * 5;     // constant memory: one broadcast per word
#else
        CONST_ARG u32 *tg = targets + t * 5;
#endif
        if (h[0] == tg[0] && h[1] == tg[1] && h[2] == tg[2] && h[3] == tg[3] && h[4] == tg[4]) {
            u32 idx = ATOMIC_INC(out_count);
            if (idx < out_max) out_keys[idx] = offset;
        }
    }
}
FN fe load_fe(GLOBAL const u32 *RESTRICT p, u32 idx) {
    fe r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.d[i] = p[idx * 8 + i];
    return r;
}

// The i*G table is read with the same index by every work item of a warp at
// the same time: constant memory serves that as one broadcast. CUDA keeps it
// in __constant__ symbols filled by the host; OpenCL passes it as __constant
// arguments.
#ifdef __CUDACC__
CONST_DATA u32 GX_C[HALF * 8];
CONST_DATA u32 GY_C[HALF * 8];
CONST_DATA u32 G2_C[16];
#define TGX(i) tbl_load(GX_C, (i))
#define TGY(i) tbl_load(GY_C, (i))
#define TG2(i) tbl_load(G2_C, (i))
FN fe tbl_load(const u32 *p, u32 idx) {
    fe r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.d[i] = p[idx * 8 + i];
    return r;
}
#else
#define TGX(i) tbl_load(gx, (i))
#define TGY(i) tbl_load(gy, (i))
#define TG2(i) tbl_load(g2, (i))
FN fe tbl_load(__constant const u32 *p, u32 idx) {
    fe r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.d[i] = p[idx * 8 + i];
    return r;
}
#endif

// cx, cy:   current center of every work item (updated in place)
// gx, gy:   i*G for i = 1..HALF   (entry i-1)
// g2:       2*HALF*G (x then y)
// slice:    keys per work item; work item t starts at offset t*slice
// step0:    index of the first step of this launch; steps: steps to run
KERNEL void scan(GLOBAL u32 *RESTRICT cx, GLOBAL u32 *RESTRICT cy,
                 CONST_ARG u32 *RESTRICT gx, CONST_ARG u32 *RESTRICT gy,
                 CONST_ARG u32 *RESTRICT g2,
                 CONST_ARG u32 *RESTRICT targets, u32 ntargets,
                 u64 slice, u64 step0, u32 steps,
                 volatile GLOBAL u32 *out_count, GLOBAL u64 *out_keys, u32 out_max) {
    u32 tid = GID0;
    fe X = load_fe(cx, tid), Y = load_fe(cy, tid);
    fe G2x = TG2(0), G2y = TG2(1);
    fe inv[HALF + 1];

    for (u32 s = 0; s < steps; s++) {
        u64 base = (u64)tid * slice + (step0 + s) * (u64)(2 * HALF);   // offset of key c-HALF

        check_point(&X, &Y, base + HALF, targets, ntargets, out_count, out_keys, out_max);

        // prefix products of dx_i = Gx_i - X (i = 1..HALF) and dx_{HALF+1} = G2x - X
        fe acc = fe_sub(TGX(0), X);
        inv[0] = acc;
        for (int i = 1; i < HALF; i++) {
            acc = fe_mul(acc, fe_sub(TGX(i), X));
            inv[i] = acc;
        }
        acc = fe_mul(acc, fe_sub(G2x, X));
        inv[HALF] = acc;

        fe r = fe_inv(acc);
        // walk back: inv[k] becomes 1/dx_k
        {
            fe d = fe_sub(G2x, X);
            fe ik = fe_mul(r, inv[HALF - 1]);
            r = fe_mul(r, d);
            inv[HALF] = ik;
        }
        for (int i = HALF - 1; i >= 1; i--) {
            fe d = fe_sub(TGX(i), X);
            fe ik = fe_mul(r, inv[i - 1]);
            r = fe_mul(r, d);
            inv[i] = ik;
        }
        inv[0] = r;

        fe negY = fe_neg(Y);                      // for the C - k*G points
        for (int i = 0; i < HALF; i++) {          // table entry i is (i+1)*G
            fe px = TGX(i), py = TGY(i);
            u32 k = (u32)i + 1;
            // C - k*G
            fe lam = fe_mul(fe_sub(negY, py), inv[i]);
            fe x3 = fe_sub(fe_sub(fe_sqr(lam), X), px);
            fe y3 = fe_sub(fe_mul(lam, fe_sub(X, x3)), Y);
            check_point(&x3, &y3, base + HALF - k, targets, ntargets, out_count, out_keys, out_max);
            if (k < HALF) {                        // C + k*G
                lam = fe_mul(fe_sub(py, Y), inv[i]);
                x3 = fe_sub(fe_sub(fe_sqr(lam), X), px);
                y3 = fe_sub(fe_mul(lam, fe_sub(X, x3)), Y);
                check_point(&x3, &y3, base + HALF + k, targets, ntargets, out_count, out_keys, out_max);
            }
        }

        // next center: C + 2*HALF*G
        fe lam = fe_mul(fe_sub(G2y, Y), inv[HALF]);
        fe nx = fe_sub(fe_sub(fe_sqr(lam), X), G2x);
        fe ny = fe_sub(fe_mul(lam, fe_sub(X, nx)), Y);
        X = nx; Y = ny;
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) { cx[tid * 8 + i] = X.d[i]; cy[tid * 8 + i] = Y.d[i]; }
}

// ============================================================ kangaroo walk
//
// Algorithm tw-v3 (docs/kangaroo-tw-v3.md).
// The reference is `walk` in crates/core/src/kangaroo_v3.rs; this kernel must
// give the same states, DPs and re-seeds bit for bit (`kangaroo-test` checks it).
//
// A kangaroo sits on the canonical point P = e*(B + d*G) (even y). A step
// adds J[i]*G with i = x mod jumpCount; when the sum has an odd y and its x
// selects the same i (it would lead straight back), i+1, i+2, ... are tried
// instead (look-ahead, rare). The sum is made canonical, d += e*J[i] with the
// old e, and e flips when the sum was negated.
//
// Every iteration makes exactly one point addition for every kangaroo, with
// one batched inversion. A look-ahead addition is not done at once with an
// inversion of its own (a single lane doing that stalls its whole warp, which
// halved the speed): the kangaroo stays where it is and tries the next jump
// in the next iteration, like `walk` in kangaroo_v3.rs (Kangaroo::ahead).
// DP: the top dp_bits of x are zero; audit point: audit_bits; cycle
// checkpoint: check_bits (client side only, see `checkpoint_bits`).
//
// State is stored as a structure of arrays (word w of kangaroo k at
// [w * n + k]) so that neighbouring work items read neighbouring addresses:
//   kx, ky  canonical point (8 words each)
//   kd      distance d, 256-bit two's complement
//   ka      distance of the last audit point (0 = none since the start)
//   kc      distance at the anchor checkpoint (Brent: checkpoints 1, 2, 4, ...)
//   kf      word 0: bit 0 e = -1, bit 1 frozen (kernel B), bit 2 retired by
//           kernel A, bits 3..19 additions since the last checkpoint (quiet),
//           bits 20..31 look-ahead additions of the step in progress (kernel A);
//           word 1: checkpoints passed since the start
// Kernel A (`kangaroo`): work item t walks kangaroos k = i * T + t, i = 0..KGROUP-1,
// with one field inversion per step for all of them, and writes one jump
// record per kangaroo and step. Kernel B (`kangaroo_dist`) then replays the
// records with the distances: d, the cycle rules and the events.
//
// Output records of kernel B (26 words): type (0 = DP, 1 = re-seed), k, x[8],
// d[8], p[8] (p = last audit distance before the DP; for a DP, x[0] holds the
// step and the host takes x from kernel A's DP list). A kangaroo to re-seed
// (distance limit, cycle, exceptional point) is frozen until the host writes a
// new one.

#ifndef KGROUP
#define KGROUP 128
#endif
// CUDA also builds kernel A with small groups (`kangaroo_small`): on GPUs
// whose persisting L2 cache holds the whole herd (RTX 40/50: 49-60 MB) the
// state then stays in L2 (RTX 4090: 7.5 against 3.8 Gstep/s, with
// block_inv and 512 threads per SM).
#ifndef KGROUP_SMALL
#define KGROUP_SMALL 12
#endif
// 1: kangaroo_small shares one field inversion per block (block_inv).
#ifndef KANG_BINV
#define KANG_BINV 1
#endif
// 1: kangaroo_small loads the next kangaroo of the group while it computes
// the current one.
#ifndef KANG_PF
#define KANG_PF 1
#endif
#define REC_WORDS 26
#define KF_NEG 1u
#define KF_FROZEN 2u
#define KF_ADEAD 4u
#define KF_QSHIFT 3
#define KF_QMASK 0x1FFFFu
#define KF_ASHIFT 20

// The top `bits` bits of x are zero (bits <= 64).
FN int lz_bits(const fe *x, u32 bits) {
    if (bits == 0) return 1;
    if (bits <= 32) return (x->d[7] >> (32 - bits)) == 0;
    if (x->d[7] != 0) return 0;
    return bits == 64 ? x->d[6] == 0 : (x->d[6] >> (64 - bits)) == 0;
}

// Bit length of d is at least `limit` (1 <= limit <= 256).
FN int reaches(const fe *d, u32 limit) {
    u32 b = limit - 1, w = b / 32;
    for (u32 i = w + 1; i < 8; i++)
        if (d->d[i]) return 1;
    return (d->d[w] >> (b % 32)) != 0;
}

// Bit length of |d| is at least `limit`, d in two's complement.
FN int reaches_signed(const fe *d, u32 limit) {
    if ((d->d[7] >> 31) == 0) return reaches(d, limit);
    fe m;
    u64 c = 1;
    #pragma unroll
    for (int i = 0; i < 8; i++) { c += (u64)(~d->d[i]); m.d[i] = (u32)c; c >>= 32; }
    return reaches(&m, limit);
}

FN int fe_is_zero(const fe *a) {
    u32 o = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) o |= a->d[i];
    return o == 0;
}

FN int fe_eq(const fe *a, const fe *b) {
    u32 o = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) o |= a->d[i] ^ b->d[i];
    return o == 0;
}

FN fe load_soa(GLOBAL const u32 *RESTRICT p, u32 k, u32 n) {
    fe r;
    #pragma unroll
    for (int w = 0; w < 8; w++) r.d[w] = p[w * n + k];
    return r;
}

FN void store_soa(GLOBAL u32 *RESTRICT p, u32 k, u32 n, const fe *v) {
    #pragma unroll
    for (int w = 0; w < 8; w++) p[w * n + k] = v->d[w];
}

// Jump table: JT_WORDS words per jump: x[8], y[8], distance[8], padding, so
// that one step touches a single 128-byte line, read with 16-byte loads.
#define JT_WORDS 32
#define JT_X 0
#define JT_Y 8
#define JT_D 16
FN fe load_jt(GLOBAL const u32 *RESTRICT jt, u32 j, u32 off) {
    GLOBAL const uint4 *p = (GLOBAL const uint4 *)(jt + j * JT_WORDS + off);
    uint4 a = p[0], b = p[1];
    fe r;
    r.d[0] = a.x; r.d[1] = a.y; r.d[2] = a.z; r.d[3] = a.w;
    r.d[4] = b.x; r.d[5] = b.y; r.d[6] = b.z; r.d[7] = b.w;
    return r;
}

#if defined(__CUDACC__)
#define SJT_MAX 512
// x (off 0) or y (off 8) of jump j from the shared copy: 4 uint4 per jump.
FN fe load_sjt(const uint4 *s, u32 j, u32 off) {
    uint4 a = s[j * 4 + off / 4], b = s[j * 4 + off / 4 + 1];
    fe r;
    r.d[0] = a.x; r.d[1] = a.y; r.d[2] = a.z; r.d[3] = a.w;
    r.d[4] = b.x; r.d[5] = b.y; r.d[6] = b.z; r.d[7] = b.w;
    return r;
}
#endif

FN void emit(u32 type, u32 k, const fe *x, const fe *d, const fe *a,
             volatile GLOBAL u32 *out_count, GLOBAL u32 *out, u32 out_max) {
    u32 idx = ATOMIC_INC(out_count);
    if (idx >= out_max) return;
    GLOBAL u32 *r = out + (u64)idx * REC_WORDS;
    r[0] = type; r[1] = k;
    #pragma unroll
    for (int w = 0; w < 8; w++) { r[2 + w] = x->d[w]; r[10 + w] = d->d[w]; r[18 + w] = a->d[w]; }
}

// Jump records (kernel A -> kernel B), one 16-bit word per kangaroo and step
// at jl[s * n + k]: bits 0..9 the jump taken, bit 10 the sum was negated
// (e flips), bits 11..13 the new x is a checkpoint / audit point / DP.
// JR_PEND: a look-ahead addition that led back (the kangaroo stays);
// JR_DEAD: an exceptional point or every jump tried (retire).
#define JR_FLIP 0x400u
#define JR_CKPT 0x800u
#define JR_AUDIT 0x1000u
#define JR_DP 0x2000u
#define JR_PEND 0xFFFFu
#define JR_DEAD 0xFFFEu
// The jump records are written once and read once: on CUDA they bypass the
// caches (evict-first), so they do not push the kangaroo state out of L2.
#if defined(__CUDACC__)
#define JL_STORE(p, v) __stcs((p), (v))
#define JL_LOAD(p) __ldcs(p)
#else
#define JL_STORE(p, v) (*(p) = (v))
#define JL_LOAD(p) (*(p))
#endif

// DP x records of kernel A: k, step, x[8].
#define DPX_WORDS 10

// The inversion of the kangaroo walk. On OpenCL it is not inlined: NVIDIA's
// OpenCL compiler builds the walk about 25% faster that way (2.23 against
// 1.74 Gstep/s on an RTX 3090), while the range scan is slower without inlining.
#if defined(__CUDACC__)
#define fe_inv_walk fe_inv_gcd

FN fe fe_shfl_up(fe a, int o) {
    fe r;
    #pragma unroll
    for (int w = 0; w < 8; w++) r.d[w] = __shfl_up_sync(0xFFFFFFFFu, a.d[w], o);
    return r;
}
FN fe fe_shfl_down(fe a, int o) {
    fe r;
    #pragma unroll
    for (int w = 0; w < 8; w++) r.d[w] = __shfl_down_sync(0xFFFFFFFFu, a.d[w], o);
    return r;
}
FN fe fe_shfl_idx(fe a, int l) {
    fe r;
    #pragma unroll
    for (int w = 0; w < 8; w++) r.d[w] = __shfl_sync(0xFFFFFFFFu, a.d[w], l);
    return r;
}

// Products of the other lanes of the warp: *pex of the lanes below, *sex of
// the lanes above (one where there are none).
FN void warp_excl(fe a, fe one, fe *pex, fe *sex) {
    int lane = threadIdx.x & 31;
    fe pre = a, suf = a;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        fe v = fe_shfl_up(pre, o);
        fe u = fe_shfl_down(suf, o);
        if (lane >= o) pre = fe_mul(pre, v);
        if (lane + o < 32) suf = fe_mul(suf, u);
    }
    fe p = fe_shfl_up(pre, 1);
    fe q = fe_shfl_down(suf, 1);
    *pex = lane == 0 ? one : p;
    *sex = lane == 31 ? one : q;
}

// 1/a for every thread of the block with a single field inversion
// (Montgomery's trick across the threads). Every thread of the block must
// call it, the block size a multiple of 32, and no a zero. The inverse is
// unique, so the result equals fe_inv_gcd(a) as a field element (it need not
// be canonical; the walk canonicalizes what it stores). With one inversion
// per block instead of one per warp, the inversion no longer dominates the
// walk with small groups. (Splitting the block into groups with their own
// inversions and barriers was slower on an RTX 4090 and 5090.)
static __device__ __noinline__ fe block_inv(fe a) {
    __shared__ fe s_tot[32];
    __shared__ fe s_inv[32];
    fe one;
    #pragma unroll
    for (int w = 0; w < 8; w++) one.d[w] = 0;
    one.d[0] = 1;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    fe pex, sex;
    warp_excl(a, one, &pex, &sex);
    if (lane == 31) s_tot[warp] = fe_mul(pex, a);
    __syncthreads();
    if (warp == 0) {
        fe w = lane < nw ? s_tot[lane] : one;
        fe p2, q2;
        warp_excl(w, one, &p2, &q2);
        fe tot = fe_shfl_idx(fe_mul(p2, w), 31);
#ifdef KANG_FAKEINV // timing experiments only: wrong results
        fe inv = tot;
#else
        fe inv = fe_inv_gcd(tot);
#endif
        if (lane < nw) s_inv[lane] = fe_mul(inv, fe_mul(p2, q2));
    }
    __syncthreads();
    fe r = fe_mul(s_inv[warp], fe_mul(pex, sex));
    __syncthreads(); // s_tot and s_inv are reused by the next call
    return r;
}
#else
__attribute__((noinline)) static fe fe_inv_walk(fe a) { return fe_inv(a); }
#endif

// Kernel A: the point walk only. kx, ky: canonical points; kf: flags (A
// reads KF_FROZEN and owns KF_ADEAD and the look-ahead bits); jt: jump table.
// Distances, cycle checks and events are kernel B's (kangaroo_dist), which
// replays the records afterwards: keeping them out of this loop made the
// walk about 30% faster.
#if defined(__CUDACC__) && defined(KANG_MINB)
#define KANG_BOUNDS __launch_bounds__(128, KANG_MINB)
#else
#define KANG_BOUNDS
#endif
#define KANG_A_PARAMS GLOBAL u32 *RESTRICT kx, GLOBAL u32 *RESTRICT ky, \
    GLOBAL u32 *RESTRICT kf, GLOBAL const u32 *RESTRICT jt, \
    u32 jmask, u32 dp_bits, u32 audit_bits, u32 check_bits, \
    u32 n, u32 steps, GLOBAL u16 *RESTRICT jl, \
    volatile GLOBAL u32 *dpx_count, GLOBAL u32 *dpx, u32 dpx_max
#if defined(__CUDACC__)
// KG kangaroos per work item; the kernels below instantiate it. BINV: one
// inversion per block (block_inv) instead of one per thread. PF: load the
// next kangaroo's state ahead.
template <int KG, int BINV, int PF>
static __device__ __forceinline__ void kangaroo_walk(KANG_A_PARAMS) {
#else
#define KG KGROUP
#define PF 0
KERNEL KANG_BOUNDS void kangaroo(KANG_A_PARAMS) {
#endif
    u32 t = GID0;
    u32 T = n / KG;
#if defined(__CUDACC__)
    // The x and y of the jumps in shared memory (up to SJT_MAX jumps, 32 KB):
    // every lane reads another jump, and from global memory these gathers
    // cost about 5% (3.08 against 2.93 Gstep/s on an RTX 3090, 512 threads
    // per block). Larger tables are read from global memory.
    __shared__ uint4 sjt[SJT_MAX * 4];
    int use_s = jmask < SJT_MAX;
    if (use_s)
        for (u32 i = LID0; i < (jmask + 1) * 4; i += LSIZE0)
            sjt[i] = ((GLOBAL const uint4 *)jt)[(i / 4) * (JT_WORDS / 4) + (i % 4)];
    BARRIER();
#define LJT(j, off) (use_s ? load_sjt(sjt, j, off) : load_jt(jt, j, off))
#else
#define LJT(j, off) load_jt(jt, j, off)
#endif
    // pre[slot]: running product of dx = Jx - x over the kangaroos accumulated
    // so far (frozen kangaroos, and the astronomically rare dx = 0, take no
    // part). One pass per step walks the slots in the reverse of the
    // accumulation order (Montgomery's trick: individual inverses from one
    // field inversion) and, while doing so, accumulates the products of the
    // next step in that new order, in place. So the direction alternates and
    // a step needs no separate forward pass.
    fe pre[KG];
    fe one;
    #pragma unroll
    for (int w = 0; w < 8; w++) one.d[w] = 0;
    one.d[0] = 1;

    // Products for the first step (the host may have changed kangaroos).
    fe acc = one;
    for (int i = 0; i < KG; i++) {
        u32 k = (u32)i * T + t;
        u32 f0 = kf[k];
        if (!(f0 & (KF_FROZEN | KF_ADEAD))) {
            fe x = load_soa(kx, k, n);
            fe px = LJT((x.d[0] + (f0 >> KF_ASHIFT)) & jmask, JT_X);
            if (!fe_eq(&px, &x)) acc = fe_mul(acc, fe_sub(px, x));
        }
        pre[i] = acc;
    }

    int up = 0; // slots in descending order first (accumulated ascending)
    for (u32 s = 0; s < steps; s++) {
        int more = s + 1 < steps;
#if defined(__CUDACC__)
        // The block size is the same for every thread, so all of a block
        // take the same branch (block_inv needs whole warps).
        fe r = (BINV && (LSIZE0 & 31) == 0) ? block_inv(acc) : fe_inv_walk(acc);
#else
        fe r = fe_inv_walk(acc);
#endif
        fe nacc = one;
        // PF: the state of the next kangaroo of the group, loaded while the
        // current one is computed (more loads in flight per thread). Only
        // this thread writes these kangaroos, so the values are current.
        u32 pf_f = 0;
        fe pf_x, pf_y;
        if (PF) {
            u32 k0 = (u32)(up ? 0 : KG - 1) * T + t;
            pf_f = kf[k0];
            pf_x = load_soa(kx, k0, n);
            pf_y = load_soa(ky, k0, n);
        }
        for (int c = 0; c < KG; c++) {
            int slot = up ? c : KG - 1 - c;
            u32 k = (u32)slot * T + t;
            u32 flags;
            fe x, y;
            if (PF) {
                flags = pf_f;
                x = pf_x;
                y = pf_y;
                if (c + 1 < KG) {
                    u32 k1 = (u32)(up ? c + 1 : KG - 2 - c) * T + t;
                    pf_f = kf[k1];
                    pf_x = load_soa(kx, k1, n);
                    pf_y = load_soa(ky, k1, n);
                }
            } else {
                flags = kf[k];
            }
            u32 flags0 = flags;
            if (flags & (KF_FROZEN | KF_ADEAD)) {
                pre[slot] = nacc;
                continue;
            }
            if (!PF) {
                x = load_soa(kx, k, n);
                y = load_soa(ky, k, n);
            }
            u32 ahead = flags >> KF_ASHIFT; // look-ahead additions made so far
            u32 j = (x.d[0] + ahead) & jmask;
            fe px = LJT(j, JT_X);
            u32 rec = JR_DEAD;
            fe x3 = x;
            if (!fe_eq(&px, &x)) { // +-J exactly: retire (as the CPU walk)
                fe dx = fe_sub(px, x);
                fe ik = (c < KG - 1) ? fe_mul(r, pre[up ? slot + 1 : slot - 1]) : r;
                r = fe_mul(r, dx);
                fe py = LJT(j, JT_Y);
                fe lam = fe_mul(fe_sub(py, y), ik);
                // x and y must be canonical: x selects the next jump and is
                // tested for DPs, the parity of y gives the class.
                x3 = fe_canon(fe_sub(fe_sub(fe_sqr(lam), x), px));
                fe y3 = fe_canon(fe_sub(fe_mul(lam, fe_sub(x, x3)), y));
                if ((y3.d[0] & 1) && (x3.d[0] & jmask) == j) {
                    // Look-ahead: -sum would select the same jump and lead
                    // back. Stay, and try the next jump in the next iteration.
                    ahead++;
                    x3 = x;
                    rec = ahead > jmask ? JR_DEAD : JR_PEND; // every jump tried
                    flags = (flags & ~(0xFFFu << KF_ASHIFT)) | (ahead << KF_ASHIFT);
                } else {
                    rec = j;
                    if (y3.d[0] & 1) {
                        y3 = fe_canon(fe_neg(y3));
                        rec |= JR_FLIP;
                    }
                    if (lz_bits(&x3, check_bits)) rec |= JR_CKPT;
                    if (lz_bits(&x3, audit_bits)) {
                        rec |= JR_AUDIT;
                        if (lz_bits(&x3, dp_bits)) {
                            rec |= JR_DP;
                            u32 idx = ATOMIC_INC(dpx_count);
                            if (idx < dpx_max) {
                                GLOBAL u32 *o = dpx + (u64)idx * DPX_WORDS;
                                o[0] = k; o[1] = s;
                                #pragma unroll
                                for (int w = 0; w < 8; w++) o[2 + w] = x3.d[w];
                            }
                        }
                    }
                    store_soa(kx, k, n, &x3);
                    store_soa(ky, k, n, &y3);
                    ahead = 0;
                    flags &= ~(0xFFFu << KF_ASHIFT);
                }
            }
            JL_STORE(&jl[(u64)s * n + k], (u16)rec);
            if (rec == JR_DEAD) {
                flags |= KF_ADEAD;
            } else if (more) {
                fe nx = LJT((x3.d[0] + ahead) & jmask, JT_X);
                if (!fe_eq(&nx, &x3)) nacc = fe_mul(nacc, fe_sub(nx, x3));
            }
            if (flags != flags0) kf[k] = flags; // only look-ahead and retire change it
            pre[slot] = nacc;
        }
        acc = nacc;
        up = !up;
    }
}
#if defined(__CUDACC__)
#define KANG_A_ARGS kx, ky, kf, jt, jmask, dp_bits, audit_bits, check_bits, n, steps, jl, \
    dpx_count, dpx, dpx_max
KERNEL KANG_BOUNDS void kangaroo(KANG_A_PARAMS) { kangaroo_walk<KGROUP, 0, 0>(KANG_A_ARGS); }
KERNEL KANG_BOUNDS void kangaroo_small(KANG_A_PARAMS) {
    kangaroo_walk<KGROUP_SMALL, KANG_BINV, KANG_PF>(KANG_A_ARGS);
}
#else
#undef KG
#undef PF
#endif

#if defined(__CUDACC__)
// ---------------------------------------------------------------- turbo
// Kernel A with the field inversion taken off the walk (`kangaroo_turbo`,
// RTX 40/50). A block of 512 threads has TB_SETS inverter warps and TB_W
// walking threads. The KGROUP_SMALL kangaroos of a walking thread form
// TB_SETS sets of consecutive slots; each set has its own product per step.
// While the threads walk the other sets, the set's inverter warp inverts
// its TB_W products (one field inversion, Montgomery's trick over them), so
// the walk does not wait for inversions and does no work for them beyond
// posting its products. Every kangaroo makes exactly the steps of
// `kangaroo`; only where its inverse comes from differs (it is unique).
// Measured: RTX 5090 10.1 Gstep/s, RTX 4090 7.5 (block_inv: 9.7 and 7.4).
// More sets give the inverters more time but leave no room for the jump
// table in shared memory: slower (3 sets 9.4, 4 sets 9.2 on the 5090), as
// were the inverters' running products in local memory (8.7). Inverting on
// separate SMs was slower still.
#ifndef TB_SETS
#define TB_SETS 2
#endif
#define TB_W (512 - 32 * TB_SETS)
#define TB_THREADS 512
#define TB_SYNC_N (TB_W + 32) // the walkers and one inverter warp
// Dynamic shared memory: per set the products (the inverses replace them)
// and the inverters' running products, then the jump table.
#define TB_SMEM (TB_SETS * TB_W * 32 * 2 + SJT_MAX * 4 * 16)

FN void tb_sync(int id) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(TB_SYNC_N) : "memory");
}
FN void tb_arrive(int id) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(TB_SYNC_N) : "memory");
}
// Named barriers of set `set`: products posted, inverses ready.
#define TB_POSTED(set) (1 + 2 * (set))
#define TB_READY(set) (2 + 2 * (set))

// Inverter warp of one set: `steps` times, replaces the TB_W products in buf
// by their inverses.
static __device__ __noinline__ void tb_inverter(fe *buf, fe *spre, int set, u32 steps) {
    int lane = threadIdx.x & 31;
#define TB_PRE(i) spre[(i) * 32 + lane]
    fe one;
    #pragma unroll
    for (int w = 0; w < 8; w++) one.d[w] = 0;
    one.d[0] = 1;
    for (u32 s = 0; s < steps; s++) {
        tb_sync(TB_POSTED(set));
        fe acc = one;
        for (int i = 0; i < TB_W / 32; i++) {
            acc = fe_mul(acc, buf[i * 32 + lane]);
            TB_PRE(i) = acc;
        }
        fe pex, sex;
        warp_excl(acc, one, &pex, &sex);
        fe tot = fe_shfl_idx(fe_mul(pex, acc), 31);
#ifdef KANG_FAKEINV // timing experiments only: wrong results
        fe inv = tot;
#else
        fe inv = fe_inv_gcd(tot);
#endif
        fe li = fe_mul(inv, fe_mul(pex, sex)); // 1 / acc of this lane
        for (int i = TB_W / 32 - 1; i >= 0; i--) {
            fe a = buf[i * 32 + lane];
            buf[i * 32 + lane] = i > 0 ? fe_mul(li, TB_PRE(i - 1)) : li;
            li = fe_mul(li, a);
        }
        tb_arrive(TB_READY(set));
    }
#undef TB_PRE
}

template <int KG>
static __device__ __forceinline__ void turbo_walk(KANG_A_PARAMS) {
    static_assert(KG % TB_SETS == 0, "KGROUP_SMALL must be a multiple of TB_SETS");
    const int H = KG / TB_SETS; // kangaroos per set
    extern __shared__ uint4 tb_smem[];
    fe *sbuf = (fe *)tb_smem;              // [set][TB_W]
    fe *spre = sbuf + TB_SETS * TB_W;      // [set][TB_W]
    uint4 *sjt = (uint4 *)(sbuf + TB_SETS * TB_W * 2);
    int use_s = jmask < SJT_MAX;
    if (use_s)
        for (u32 i = LID0; i < (jmask + 1) * 4; i += LSIZE0)
            sjt[i] = ((GLOBAL const uint4 *)jt)[(i / 4) * (JT_WORDS / 4) + (i % 4)];
    BARRIER();
    int tid = threadIdx.x;
    if (tid >= TB_W) {
        int set = (tid - TB_W) >> 5;
        tb_inverter(sbuf + set * TB_W, spre + set * TB_W, set, steps);
        return;
    }
    u32 t = blockIdx.x * TB_W + tid;
    u32 T = n / KG;
    fe pre[KG];
    fe one;
    #pragma unroll
    for (int w = 0; w < 8; w++) one.d[w] = 0;
    one.d[0] = 1;

    // Products of the first step, per set (the host may have changed kangaroos).
    for (int set = 0; set < TB_SETS; set++) {
        fe acc = one;
        for (int i = set * H; i < set * H + H; i++) {
            u32 k = (u32)i * T + t;
            u32 f0 = kf[k];
            if (!(f0 & (KF_FROZEN | KF_ADEAD))) {
                fe x = load_soa(kx, k, n);
                fe px = LJT((x.d[0] + (f0 >> KF_ASHIFT)) & jmask, JT_X);
                if (!fe_eq(&px, &x)) acc = fe_mul(acc, fe_sub(px, x));
            }
            pre[i] = acc;
        }
        sbuf[set * TB_W + tid] = acc;
        tb_arrive(TB_POSTED(set));
    }

    int up = 0; // slots of a set in descending order first
    for (u32 s = 0; s < steps; s++) {
        int more = s + 1 < steps;
        for (int set = 0; set < TB_SETS; set++) {
            int base = set * H;
            tb_sync(TB_READY(set));
            fe r = sbuf[set * TB_W + tid];
            fe nacc = one;
            for (int c = 0; c < H; c++) {
                int slot = base + (up ? c : H - 1 - c);
                u32 k = (u32)slot * T + t;
                u32 flags = kf[k], flags0 = flags;
                if (flags & (KF_FROZEN | KF_ADEAD)) {
                    pre[slot] = nacc;
                    continue;
                }
                fe x = load_soa(kx, k, n);
                fe y = load_soa(ky, k, n);
                u32 ahead = flags >> KF_ASHIFT;
                u32 j = (x.d[0] + ahead) & jmask;
                fe px = LJT(j, JT_X);
                u32 rec = JR_DEAD;
                fe x3 = x;
                if (!fe_eq(&px, &x)) {
                    fe dx = fe_sub(px, x);
                    fe ik = (c < H - 1) ? fe_mul(r, pre[up ? slot + 1 : slot - 1]) : r;
                    r = fe_mul(r, dx);
                    fe py = LJT(j, JT_Y);
                    fe lam = fe_mul(fe_sub(py, y), ik);
                    x3 = fe_canon(fe_sub(fe_sub(fe_sqr(lam), x), px));
                    fe y3 = fe_canon(fe_sub(fe_mul(lam, fe_sub(x, x3)), y));
                    if ((y3.d[0] & 1) && (x3.d[0] & jmask) == j) {
                        ahead++;
                        x3 = x;
                        rec = ahead > jmask ? JR_DEAD : JR_PEND;
                        flags = (flags & ~(0xFFFu << KF_ASHIFT)) | (ahead << KF_ASHIFT);
                    } else {
                        rec = j;
                        if (y3.d[0] & 1) {
                            y3 = fe_canon(fe_neg(y3));
                            rec |= JR_FLIP;
                        }
                        if (lz_bits(&x3, check_bits)) rec |= JR_CKPT;
                        if (lz_bits(&x3, audit_bits)) {
                            rec |= JR_AUDIT;
                            if (lz_bits(&x3, dp_bits)) {
                                rec |= JR_DP;
                                u32 idx = ATOMIC_INC(dpx_count);
                                if (idx < dpx_max) {
                                    GLOBAL u32 *o = dpx + (u64)idx * DPX_WORDS;
                                    o[0] = k; o[1] = s;
                                    #pragma unroll
                                    for (int w = 0; w < 8; w++) o[2 + w] = x3.d[w];
                                }
                            }
                        }
                        store_soa(kx, k, n, &x3);
                        store_soa(ky, k, n, &y3);
                        ahead = 0;
                        flags &= ~(0xFFFu << KF_ASHIFT);
                    }
                }
                JL_STORE(&jl[(u64)s * n + k], (u16)rec);
                if (rec == JR_DEAD) {
                    flags |= KF_ADEAD;
                } else if (more) {
                    fe nx = LJT((x3.d[0] + ahead) & jmask, JT_X);
                    if (!fe_eq(&nx, &x3)) nacc = fe_mul(nacc, fe_sub(nx, x3));
                }
                if (flags != flags0) kf[k] = flags;
                pre[slot] = nacc;
            }
            if (more) {
                sbuf[set * TB_W + tid] = nacc;
                tb_arrive(TB_POSTED(set));
            }
        }
        up = !up;
    }
}
KERNEL __launch_bounds__(TB_THREADS, 1) void kangaroo_turbo(KANG_A_PARAMS) {
    turbo_walk<KGROUP_SMALL>(KANG_A_ARGS);
}
#endif

// Kernel B: replays the jump records of the last `steps` steps of kernel A,
// one kangaroo per work item, with the distances in registers: d += e*J[j]
// with the old e, then the rules of `walk` in kangaroo_v3.rs in the same
// order (anchor checkpoint, audit point and DP, distance limit, quiet). A
// kangaroo that must be re-seeded is reported and frozen; kernel A may have
// walked it further in the same launch, which is ignored here.
KERNEL void kangaroo_dist(GLOBAL u32 *RESTRICT kd, GLOBAL u32 *RESTRICT ka,
                          GLOBAL u32 *RESTRICT kc, GLOBAL u32 *RESTRICT kf,
                          GLOBAL const u32 *RESTRICT jt, GLOBAL const u16 *RESTRICT jl,
                          u32 jcount, u32 n, u32 steps, u32 limit_bits, u32 jump_bits,
                          u32 quiet_limit, volatile GLOBAL u32 *out_count,
                          GLOBAL u32 *out, u32 out_max) {
    // The jump distances in local memory: read straight from the jump table,
    // every lane of a warp touched another cache line, and these gathers bound
    // the kernel.
    LOCAL_MEM u32 sjd[1024 * 8];
    for (u32 i = LID0; i < jcount * 8; i += LSIZE0) sjd[i] = jt[(i / 8) * JT_WORDS + JT_D + i % 8];
    BARRIER();
    u32 k = GID0;
    if (k >= n) return;
    u32 flags = kf[k];
    if (flags & KF_FROZEN) return;
    fe d = load_soa(kd, k, n);
    fe a, anchor;
    int a_loaded = 0, a_dirty = 0, c_loaded = 0, c_dirty = 0, checks_dirty = 0;
    u32 checks = 0;
    u32 neg = flags & KF_NEG;
    u32 quiet = (flags >> KF_QSHIFT) & KF_QMASK;
    int dead = 0;
    // |d| grows by less than steps * 2^jump_bits < 2^(jump_bits + sb) in this
    // launch (sb = bit length of steps): when |d| is below 2^(limit - 2) and so
    // is that growth, the distance limit cannot be reached, and the per-step
    // test is skipped.
    u32 sb = 0;
    while (sb < 31 && (1u << sb) <= steps) sb++;
    int near_limit = jump_bits + sb + 2 > limit_bits || reaches_signed(&d, limit_bits - 1);
    for (u32 s = 0; s < steps && !dead; s++) {
        u32 rec = JL_LOAD(&jl[(u64)s * n + k]);
        if (rec == JR_DEAD) { dead = 1; break; }
        quiet++; // one point addition
        if (rec == JR_PEND) continue;
        fe jd;
        #pragma unroll
        for (int w = 0; w < 8; w++) jd.d[w] = sjd[(rec & 0x3FFu) * 8 + w];
        // d += e*J with the old e: for e = -1, d + ~J + 1.
        u32 flipm = neg ? 0xFFFFFFFFu : 0u;
        u64 cy = neg ? 1u : 0u;
        #pragma unroll
        for (int w = 0; w < 8; w++) { cy += (u64)d.d[w] + (jd.d[w] ^ flipm); d.d[w] = (u32)cy; cy >>= 32; }
        if (rec & JR_FLIP) neg ^= KF_NEG;
        if (rec & JR_CKPT) {
            if (!c_loaded) { anchor = load_soa(kc, k, n); checks = kf[n + k]; c_loaded = 1; }
            if (checks > 0 && fe_eq(&d, &anchor)) {
                // Back on its anchor at the same distance: a cycle.
                dead = 1;
                break;
            }
            if (checks != 0xFFFFFFFFu) checks++;
            checks_dirty = 1;
            if ((checks & (checks - 1)) == 0) { anchor = d; c_dirty = 1; }
            quiet = 0;
        }
        if (rec & JR_AUDIT) {
            if (!a_loaded) { a = load_soa(ka, k, n); a_loaded = 1; }
            if (fe_eq(&d, &a)) {
                // Back on its last audit point (p == d): a cycle.
                dead = 1;
                break;
            }
            if ((rec & JR_DP) && !fe_is_zero(&a)) {
                // x comes from kernel A's DP list (k, s); x[0] carries s.
                fe sx;
                #pragma unroll
                for (int w = 0; w < 8; w++) sx.d[w] = 0;
                sx.d[0] = s;
                emit(0u, k, &sx, &d, &a, out_count, out, out_max);
            }
            a = d;
            a_dirty = 1;
        }
        if ((near_limit && reaches_signed(&d, limit_bits)) || quiet > quiet_limit) { dead = 1; break; }
    }
    store_soa(kd, k, n, &d);
    if (a_dirty) store_soa(ka, k, n, &a);
    if (c_dirty) store_soa(kc, k, n, &anchor);
    if (checks_dirty) kf[n + k] = checks;
    flags = (kf[k] & ~(KF_NEG | (KF_QMASK << KF_QSHIFT))) | neg | (quiet << KF_QSHIFT);
    if (dead) {
        emit(1u, k, &d, &d, &d, out_count, out, out_max);
        flags |= KF_FROZEN;
    }
    kf[k] = flags;
}

// Writes re-seeded kangaroos in one launch. Record i (KSET_WORDS words): k,
// then the state words in array order: x[8], y[8], d[8], a[8], c[8], f[2].
#define KSET_WORDS 43
KERNEL void kangaroo_set(GLOBAL u32 *RESTRICT kx, GLOBAL u32 *RESTRICT ky,
                         GLOBAL u32 *RESTRICT kd, GLOBAL u32 *RESTRICT ka,
                         GLOBAL u32 *RESTRICT kc, GLOBAL u32 *RESTRICT kf,
                         GLOBAL const u32 *RESTRICT recs, u32 count, u32 n) {
    u32 i = GID0;
    if (i >= count) return;
    GLOBAL const u32 *r = recs + (u64)i * KSET_WORDS;
    u32 k = r[0];
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        kx[w * n + k] = r[1 + w];
        ky[w * n + k] = r[9 + w];
        kd[w * n + k] = r[17 + w];
        ka[w * n + k] = r[25 + w];
        kc[w * n + k] = r[33 + w];
    }
    kf[k] = r[41];
    kf[n + k] = r[42];
}
