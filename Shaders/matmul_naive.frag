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
// Vulkan GLSL requires both `set` (descriptor set index) and `binding`.
//
// Input layout  (column-major): column c occupies u_input[c*IN_DIM .. c*IN_DIM+15]
// Output layout (column-major): column c occupies u_output[c*OUT_DIM .. c*OUT_DIM+7]
// Weight matrices remain row-major and are shared across all fragment invocations.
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

// Fragment output – location is mandatory in Vulkan GLSL.
layout(location = 0) out vec4 fragColor;

// ──────────────────────────────────────────────────────────────────────────
// NAIVE VERSION  (baseline; no software pipelining)
//
// Each fragment invocation handles one input column (identified by
// gl_FragCoord.x) and runs the full 3-stage chain serially.
// ──────────────────────────────────────────────────────────────────────────

void main()
{
    // ── Lane guard ─────────────────────────────────────────────────────────
    if (int(gl_FragCoord.x) >= BATCH_SIZE || gl_FragCoord.y >= 1.0) {
        discard;
    }

    // Column index for this invocation.
    int col = int(gl_FragCoord.x);

    // ── Step 1 : temp1 = WA · u_input[:, col]   (64×1) ───────────────────
    float16_t temp1[DIM_A];
    for (int row = 0; row < DIM_A; row++) {
        float16_t acc = float16_t(0.0);
        for (int k = 0; k < IN_DIM; k++) {
            acc += WA[row * IN_DIM + k] * u_input[col * IN_DIM + k];
        }
        temp1[row] = acc;
    }

    // ── Step 2 : temp2 = WB · temp1     (16×1) ───────────────────────────
    float16_t temp2[DIM_B];
    for (int row = 0; row < DIM_B; row++) {
        float16_t acc = float16_t(0.0);
        for (int k = 0; k < DIM_A; k++) {
            acc += WB[row * DIM_A + k] * temp1[k];
        }
        temp2[row] = acc;
    }

    // ── Step 3 : temp3 = WC · temp2     (8×1) ────────────────────────────
    float16_t temp3[OUT_DIM];
    for (int row = 0; row < OUT_DIM; row++) {
        float16_t acc = float16_t(0.0);
        for (int k = 0; k < DIM_B; k++) {
            acc += WC[row * DIM_B + k] * temp2[k];
        }
        temp3[row] = acc;
    }

    // ── Write output ──────────────────────────────────────────────────────
    // u_output is column-major: column col occupies [col*OUT_DIM .. col*OUT_DIM+7].
    for (int i = 0; i < OUT_DIM; i++) {
        u_output[col * OUT_DIM + i] = temp3[i];
    }

    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
}
