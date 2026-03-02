#version 450

// fp16 arithmetic in shader code
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// fp16 values stored inside SSBOs
#extension GL_EXT_shader_16bit_storage                      : require

// ─── Network dimensions ────────────────────────────────────────────────────
//   u_input :  16×2048  (BATCH_SIZE columns; each fragment processes one column)
//   WA      :  64×16   →  temp1 : 64×1  (per fragment)
//   WB      :  16×64   →  temp2 : 16×1  (per fragment)
//   WC      :   8×16   →  temp3 :  8×1  (per fragment)
//   u_output:   8×2048  (BATCH_SIZE columns of results)
const int IN_DIM    = 16;
const int DIM_A     = 64;   // WA rows, WB cols
const int DIM_B     = 16;   // WB rows, WC cols
const int OUT_DIM   =  8;   // WC rows
const int BATCH_SIZE = 2048;  // number of input columns processed in parallel

// ─── SSBOs – fp16, column-major for input/output ──────────────────────────
// Vulkan GLSL requires both `set` (descriptor set index) and `binding`.
//
// Input layout  (column-major): column c occupies u_input[c*IN_DIM .. c*IN_DIM+15]
// Output layout (column-major): column c occupies u_output[c*OUT_DIM .. c*OUT_DIM+7]
// Weight matrices remain row-major and are shared across all fragment invocations.
layout(std430, set = 0, binding = 0) readonly buffer InputBuf {
    float16_t u_input[IN_DIM * BATCH_SIZE];   // 16×2048 = 32768 elements
};

layout(std430, set = 0, binding = 1) readonly buffer WABuf {
    float16_t WA[DIM_A * IN_DIM];             // 64×16 = 1024 elements
};

layout(std430, set = 0, binding = 2) readonly buffer WBBuf {
    float16_t WB[DIM_B * DIM_A];              // 16×64 = 1024 elements
};

layout(std430, set = 0, binding = 3) readonly buffer WCBuf {
    float16_t WC[OUT_DIM * DIM_B];            // 8×16 = 128 elements
};

layout(std430, set = 0, binding = 4) writeonly buffer OutputBuf {
    float16_t u_output[OUT_DIM * BATCH_SIZE]; // 8×2048 = 16384 elements
};

// Fragment output – location is mandatory in Vulkan GLSL.
layout(location = 0) out vec4 fragColor;

// ──────────────────────────────────────────────────────────────────────────
// NAIVE VERSION
//
// Dispatch strategy:
//   Render exactly a 1×1 pixel quad.  A single fragment runs the entire
//   chain WA → WB → WC serially.  The guard below discards any extra
//   fragments if a larger quad is accidentally used.
//
// Known limitations of this version (to be addressed in later iterations):
//   • No parallelism: all FLOPS land on one thread.
//   • No vectorisation: scalar fp16 multiplies, no f16vec4 dot products.
//   • No memory-access optimisation: matrices are read once per element;
//     accesses to WB (16×64) are not coalesced.
//   • Intermediate arrays (temp1, temp2) live in thread-private registers /
//     local memory – no reuse across threads.
// ──────────────────────────────────────────────────────────────────────────

void main()
{
    // ── Lane guard ─────────────────────────────────────────────────────────
    // The framebuffer is BATCH_SIZE×1.  Each fragment invocation handles
    // one input column identified by its x-coordinate.  Discard any stray
    // fragments outside the [0, BATCH_SIZE) × [0, 1) window (can't happen
    // with the current setup, but kept as a safety net).
    if (int(gl_FragCoord.x) >= BATCH_SIZE || gl_FragCoord.y >= 1.0) {
        discard;
    }

    // Column index for this invocation: which of the 32 input columns to process.
    int col = int(gl_FragCoord.x);

    // ── Step 1 : temp1 = WA · u_input[:, col]   (64×1) ───────────────────
    // u_input is column-major: column col occupies [col*IN_DIM .. col*IN_DIM+15].
    //
    // The inner k-loop is software-pipelined to decouple loads from MACs:
    //
    //   Prologue  : load the two operands for k=0
    //   Loop body : load operands for k, then MAC for k-1 (overlaps load latency)
    //   Epilogue  : MAC for the last pair (k = IN_DIM-1) using values loaded
    //               at the tail of the final loop iteration
    float16_t temp1[DIM_A];
    for (int row = 0; row < DIM_A; row++) {
        float16_t acc = float16_t(0.0);

        // ── Prologue: load operands for k=0 ─────────────────────────────
        float16_t wa_curr  = WA[row * IN_DIM + 0];
        float16_t inp_curr = u_input[col * IN_DIM + 0];

        // ── Pipelined loop: issue loads for k, then MAC for k-1 ─────────
        for (int k = 1; k < IN_DIM; k++) {
            float16_t wa_next  = WA[row * IN_DIM + k];
            float16_t inp_next = u_input[col * IN_DIM + k];

            acc += wa_curr * inp_curr;   // MAC for k-1

            wa_curr  = wa_next;
            inp_curr = inp_next;
        }

        // ── Epilogue: MAC for k = IN_DIM-1 ──────────────────────────────
        acc += wa_curr * inp_curr;

        temp1[row] = acc;
    }

    // ── Step 2 : temp2 = WB · temp1     (16×1) ───────────────────────────
    float16_t temp2[DIM_B];
    for (int row = 0; row < DIM_B; row++) {
        float16_t acc = float16_t(0.0);

        // ── Prologue: load operands for k=0 ─────────────────────────────
        float16_t wb_curr   = WB[row * DIM_A + 0];
        float16_t tmp1_curr = temp1[0];

        // ── Pipelined loop: issue loads for k, then MAC for k-1 ─────────
        for (int k = 1; k < DIM_A; k++) {
            float16_t wb_next   = WB[row * DIM_A + k];
            float16_t tmp1_next = temp1[k];

            acc += wb_curr * tmp1_curr;   // MAC for k-1

            wb_curr   = wb_next;
            tmp1_curr = tmp1_next;
        }

        // ── Epilogue: MAC for k = DIM_A-1 ───────────────────────────────
        acc += wb_curr * tmp1_curr;

        temp2[row] = acc;
    }

    // ── Step 3 : temp3 = WC · temp2     (8×1) ────────────────────────────
    float16_t temp3[OUT_DIM];
    for (int row = 0; row < OUT_DIM; row++) {
        float16_t acc = float16_t(0.0);

        // ── Prologue: load operands for k=0 ─────────────────────────────
        float16_t wc_curr   = WC[row * DIM_B + 0];
        float16_t tmp2_curr = temp2[0];

        // ── Pipelined loop: issue loads for k, then MAC for k-1 ─────────
        for (int k = 1; k < DIM_B; k++) {
            float16_t wc_next   = WC[row * DIM_B + k];
            float16_t tmp2_next = temp2[k];

            acc += wc_curr * tmp2_curr;   // MAC for k-1

            wc_curr   = wc_next;
            tmp2_curr = tmp2_next;
        }

        // ── Epilogue: MAC for k = DIM_B-1 ───────────────────────────────
        acc += wc_curr * tmp2_curr;

        temp3[row] = acc;
    }

    // ── Write output ──────────────────────────────────────────────────────
    // u_output is column-major: column col occupies [col*OUT_DIM .. col*OUT_DIM+7].
    for (int i = 0; i < OUT_DIM; i++) {
        u_output[col * OUT_DIM + i] = temp3[i];
    }

    // Colour attachment is unused; write a transparent black to satisfy
    // the pipeline.  You can also attach no colour target and set
    // glColorMask(GL_FALSE, ...) on the CPU side.
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
}
