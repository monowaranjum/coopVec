#version 450

// fp16 arithmetic in shader code
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// fp16 values stored inside SSBOs
#extension GL_EXT_shader_16bit_storage                      : require

// ─── Network dimensions ────────────────────────────────────────────────────
//   u_input :  16×2048  (BATCH_SIZE columns; each fragment processes one column)
//   WA      :  64×16  →  temp1 : 64×1  (per fragment)
//   WB      :  16×64  →  temp2 : 16×1  (per fragment)
//   WC      :   8×16  →  temp3 :  8×1  (per fragment)
//   u_output:   8×2048  (BATCH_SIZE columns of results)
const int IN_DIM     = 16;
const int DIM_A      = 64;    // WA rows, WB cols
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
// VECTORISED VERSION  (f16vec4 dot products)
//
// Each fragment invocation handles one input column (identified by
// gl_FragCoord.x) and runs the full 3-stage chain using f16vec4 dot
// products instead of scalar MACs.  This gives 4× fewer loop iterations
// and maps inner loops to native vector MAC units.
//
// Strategy per step
// ─────────────────
//   Step 1  (WA 64×16 · input 16×1):
//     Hoist the 16-element input column into 4 f16vec4 registers (inp0..3)
//     once before the outer loop.  Each of the 64 WA rows is then reduced
//     with 4 dot() calls → 4 MACs replacing 16 scalar MACs.
//
//   Step 2  (WB 16×64 · temp1 64×1):
//     Inner loop over DIM_A/4 = 16 groups; load WB and temp1 as f16vec4,
//     accumulate dot() into a scalar float16_t accumulator.
//
//   Step 3  (WC 8×16 · temp2 16×1):
//     Hoist temp2 into 4 f16vec4 (t2_0..3) before the outer loop.  Each
//     of the 8 WC rows uses 4 dot() calls.
//
// Register count compared to matmul_naive.frag
// ─────────────────────────────────────────────
//   temp1[64]  still present (64 fp16), but Step 2's DIM_A=64 inner loop
//   is reduced from 64 scalar to 16 vector iterations.
//   temp2[16]  still present; hoisted into 4 f16vec4 before Step 3.
// ──────────────────────────────────────────────────────────────────────────

void main()
{
    if (int(gl_FragCoord.x) >= BATCH_SIZE || gl_FragCoord.y >= 1.0) discard;

    int col = int(gl_FragCoord.x);

    // ── Hoist input column into registers (16 fp16 = 4 f16vec4) ──────────
    // All 64 rows of WA share the same input column, so load it once.
    int inp_base = col * IN_DIM;
    f16vec4 inp0 = f16vec4(u_input[inp_base +  0], u_input[inp_base +  1],
                            u_input[inp_base +  2], u_input[inp_base +  3]);
    f16vec4 inp1 = f16vec4(u_input[inp_base +  4], u_input[inp_base +  5],
                            u_input[inp_base +  6], u_input[inp_base +  7]);
    f16vec4 inp2 = f16vec4(u_input[inp_base +  8], u_input[inp_base +  9],
                            u_input[inp_base + 10], u_input[inp_base + 11]);
    f16vec4 inp3 = f16vec4(u_input[inp_base + 12], u_input[inp_base + 13],
                            u_input[inp_base + 14], u_input[inp_base + 15]);

    // ── Step 1 : temp1 = WA · u_input[:, col]   (64×1) ───────────────────
    // IN_DIM=16 → 4 f16vec4 dot products per WA row.
    float16_t temp1[DIM_A];
    for (int row = 0; row < DIM_A; row++) {
        int wa_base = row * IN_DIM;
        f16vec4 wa0 = f16vec4(WA[wa_base +  0], WA[wa_base +  1],
                               WA[wa_base +  2], WA[wa_base +  3]);
        f16vec4 wa1 = f16vec4(WA[wa_base +  4], WA[wa_base +  5],
                               WA[wa_base +  6], WA[wa_base +  7]);
        f16vec4 wa2 = f16vec4(WA[wa_base +  8], WA[wa_base +  9],
                               WA[wa_base + 10], WA[wa_base + 11]);
        f16vec4 wa3 = f16vec4(WA[wa_base + 12], WA[wa_base + 13],
                               WA[wa_base + 14], WA[wa_base + 15]);
        temp1[row] = dot(wa0, inp0) + dot(wa1, inp1)
                   + dot(wa2, inp2) + dot(wa3, inp3);
    }

    // ── Step 2 : temp2 = WB · temp1     (16×1) ───────────────────────────
    // DIM_A=64 → 16 f16vec4 dot products per WB row.
    float16_t temp2[DIM_B];
    for (int row = 0; row < DIM_B; row++) {
        float16_t acc = float16_t(0.0);
        int wb_base = row * DIM_A;
        for (int g = 0; g < DIM_A / 4; g++) {
            f16vec4 wb_v = f16vec4(WB[wb_base + g*4 + 0], WB[wb_base + g*4 + 1],
                                    WB[wb_base + g*4 + 2], WB[wb_base + g*4 + 3]);
            f16vec4 t1_v = f16vec4(temp1[g*4 + 0], temp1[g*4 + 1],
                                    temp1[g*4 + 2], temp1[g*4 + 3]);
            acc += dot(wb_v, t1_v);
        }
        temp2[row] = acc;
    }

    // ── Hoist temp2 into f16vec4 registers before Step 3 ─────────────────
    f16vec4 t2_0 = f16vec4(temp2[ 0], temp2[ 1], temp2[ 2], temp2[ 3]);
    f16vec4 t2_1 = f16vec4(temp2[ 4], temp2[ 5], temp2[ 6], temp2[ 7]);
    f16vec4 t2_2 = f16vec4(temp2[ 8], temp2[ 9], temp2[10], temp2[11]);
    f16vec4 t2_3 = f16vec4(temp2[12], temp2[13], temp2[14], temp2[15]);

    // ── Step 3 : temp3 = WC · temp2     (8×1) ────────────────────────────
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
