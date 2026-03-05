#version 450

// fp16 arithmetic in shader code
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// fp16 values stored inside SSBOs
#extension GL_EXT_shader_16bit_storage                      : require

// ─── Network dimensions ────────────────────────────────────────────────────
//   u_input :  16×2048  (BATCH_SIZE columns; each fragment processes one column)
//   WA      :  64×16  →  (fused into temp2 directly, no temp1 array)
//   WB      :  16×64  →  temp2 : 16×1  (per fragment)
//   WC      :   8×16  →  temp3 :  8×1  (per fragment)
//   u_output:   8×2048  (BATCH_SIZE columns of results)
const int IN_DIM     = 16;
const int DIM_A      = 4096;  // WA rows, WB cols
const int DIM_B      = 16;    // WB rows, WC cols
const int OUT_DIM    =  8;    // WC rows
const int BATCH_SIZE = 2048;  // number of input columns processed in parallel

// ─── SSBOs – fp16, column-major for input/output ──────────────────────────
layout(std430, set = 0, binding = 0) readonly buffer InputBuf {
    float16_t u_input[IN_DIM * BATCH_SIZE];    // 16×2048 = 32768 elements
};

layout(std430, set = 0, binding = 1) readonly buffer WABuf {
    float16_t WA[DIM_A * IN_DIM];              // 64×16 = 1024 elements
};

layout(std430, set = 0, binding = 2) readonly buffer WBBuf {
    float16_t WB[DIM_B * DIM_A];               // 16×64 = 1024 elements
};

layout(std430, set = 0, binding = 3) readonly buffer WCBuf {
    float16_t WC[OUT_DIM * DIM_B];             // 8×16 = 128 elements
};

layout(std430, set = 0, binding = 4) writeonly buffer OutputBuf {
    float16_t u_output[OUT_DIM * BATCH_SIZE];  // 8×2048 = 16384 elements
};

layout(location = 0) out vec4 fragColor;

// ──────────────────────────────────────────────────────────────────────────
// FUSED VERSION  (f16vec4 + loop fusion of Steps 1 and 2)
//
// Builds on matmul_vectorize by eliminating the temp1[64] intermediate
// array entirely through loop fusion of Steps 1 and 2.
//
// Fusion insight
// ──────────────
//   temp2[j] = Σ_k  WB[j,k] · temp1[k]
//   temp1[k] = dot( WA[k,:], input_col )          (scalar float16_t)
//
//   Substitute temp1[k] inline:
//   temp2[j] = Σ_k  WB[j,k] · dot( WA[k,:], input_col )
//
//   Reorder: for each k, compute temp1[k] once, then scatter-accumulate
//   into all 16 elements of temp2 simultaneously.
//
// Register footprint during fused Step 1+2
// ─────────────────────────────────────────
//   inp0..inp3   : 4 × f16vec4  =  16 fp16  (hoisted, live throughout)
//   t2_0..t2_3  : 4 × f16vec4  =  16 fp16  (accumulators, live throughout)
//   wa0..wa3     : 4 × f16vec4  =  16 fp16  (per-k transient, reused)
//   t1k          : 1 × float16_t =  1 fp16  (per-k scalar result)
//   ─────────────────────────────────────────────────────────────────
//   Peak live   :  ~49 fp16  vs  80 fp16 in matmul_vectorize  (–39%)
//   No spill-prone 64-element array in flight.
//
// WB access pattern in fused loop
// ────────────────────────────────
//   For fixed k, we read WB[j*DIM_A+k] for j=0..15 — column k of WB.
//   Grouped into 4 f16vec4 (rows 0..3, 4..7, 8..11, 12..15).
//   These are stride-DIM_A reads (non-contiguous), but WB is only 2 KB
//   and fits entirely in L1/L2 on any GPU, so the stride cost is minimal.
// ──────────────────────────────────────────────────────────────────────────

void main()
{
    if (int(gl_FragCoord.x) >= BATCH_SIZE || gl_FragCoord.y >= 1.0) discard;

    int col = int(gl_FragCoord.x);

    // ── Hoist input column into registers (16 fp16 = 4 f16vec4) ──────────
    int inp_base = col * IN_DIM;
    f16vec4 inp0 = f16vec4(u_input[inp_base +  0], u_input[inp_base +  1],
                            u_input[inp_base +  2], u_input[inp_base +  3]);
    f16vec4 inp1 = f16vec4(u_input[inp_base +  4], u_input[inp_base +  5],
                            u_input[inp_base +  6], u_input[inp_base +  7]);
    f16vec4 inp2 = f16vec4(u_input[inp_base +  8], u_input[inp_base +  9],
                            u_input[inp_base + 10], u_input[inp_base + 11]);
    f16vec4 inp3 = f16vec4(u_input[inp_base + 12], u_input[inp_base + 13],
                            u_input[inp_base + 14], u_input[inp_base + 15]);

    // ── Fused Steps 1+2 : temp2 = WB · (WA · input)   no temp1 array ─────
    // temp2 stored as four f16vec4 accumulators (16 fp16 total, no array).
    // t2_0 accumulates temp2[0..3], t2_1 → [4..7], t2_2 → [8..11], t2_3 → [12..15].
    f16vec4 t2_0 = f16vec4(float16_t(0.0));
    f16vec4 t2_1 = f16vec4(float16_t(0.0));
    f16vec4 t2_2 = f16vec4(float16_t(0.0));
    f16vec4 t2_3 = f16vec4(float16_t(0.0));

    for (int k = 0; k < DIM_A; k++) {
        // ── Compute temp1[k] = dot( WA[k,:], input_col ) ─────────────────
        int wa_base = k * IN_DIM;
        f16vec4 wa0 = f16vec4(WA[wa_base +  0], WA[wa_base +  1],
                               WA[wa_base +  2], WA[wa_base +  3]);
        f16vec4 wa1 = f16vec4(WA[wa_base +  4], WA[wa_base +  5],
                               WA[wa_base +  6], WA[wa_base +  7]);
        f16vec4 wa2 = f16vec4(WA[wa_base +  8], WA[wa_base +  9],
                               WA[wa_base + 10], WA[wa_base + 11]);
        f16vec4 wa3 = f16vec4(WA[wa_base + 12], WA[wa_base + 13],
                               WA[wa_base + 14], WA[wa_base + 15]);
        float16_t t1k = dot(wa0, inp0) + dot(wa1, inp1)
                      + dot(wa2, inp2) + dot(wa3, inp3);

        // ── Scatter-accumulate into temp2 via column k of WB ─────────────
        // WB[j*DIM_A+k] = element at row j, column k of WB (row-major).
        t2_0 += f16vec4(WB[ 0*DIM_A+k], WB[ 1*DIM_A+k],
                         WB[ 2*DIM_A+k], WB[ 3*DIM_A+k]) * t1k;
        t2_1 += f16vec4(WB[ 4*DIM_A+k], WB[ 5*DIM_A+k],
                         WB[ 6*DIM_A+k], WB[ 7*DIM_A+k]) * t1k;
        t2_2 += f16vec4(WB[ 8*DIM_A+k], WB[ 9*DIM_A+k],
                         WB[10*DIM_A+k], WB[11*DIM_A+k]) * t1k;
        t2_3 += f16vec4(WB[12*DIM_A+k], WB[13*DIM_A+k],
                         WB[14*DIM_A+k], WB[15*DIM_A+k]) * t1k;
    }

    // ── Step 3 : temp3 = WC · temp2     (8×1) ────────────────────────────
    // t2_0..t2_3 directly hold temp2 as f16vec4 — no reload needed.
    // DIM_B=16 → 4 f16vec4 dot products per WC row.
    float16_t temp3[OUT_DIM];
    for (int row = 0; row < OUT_DIM; row++) {
        int wc_base = row * DIM_B;
        f16vec4 wc0 = f16vec4(WC[wc_base +  0], WC[wc_base +  1],
                               WC[wc_base +  2], WC[wc_base +  3]);
        f16vec4 wc1 = f16vec4(WC[wc_base +  4], WC[wc_base +  5],
                               WC[wc_base +  6], WC[wc_base +  7]);
        f16vec4 wc2 = f16vec4(WC[wc_base +  8], WC[wc_base +  9],
                               WC[wc_base + 10], WC[wc_base + 11]);
        f16vec4 wc3 = f16vec4(WC[wc_base + 12], WC[wc_base + 13],
                               WC[wc_base + 14], WC[wc_base + 15]);
        temp3[row] = dot(wc0, t2_0) + dot(wc1, t2_1)
                   + dot(wc2, t2_2) + dot(wc3, t2_3);
    }

    // ── Write output ──────────────────────────────────────────────────────
    for (int i = 0; i < OUT_DIM; i++) {
        u_output[col * OUT_DIM + i] = temp3[i];
    }

    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
}
