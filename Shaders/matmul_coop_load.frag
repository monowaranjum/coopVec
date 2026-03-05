#version 450

// fp16 arithmetic in shader code
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// fp16 values stored inside SSBOs
#extension GL_EXT_shader_16bit_storage                      : require
// Subgroup operations
#extension GL_KHR_shader_subgroup_basic                     : require
#extension GL_KHR_shader_subgroup_shuffle                   : require

// ─── Network dimensions ────────────────────────────────────────────────────
const int IN_DIM     = 16;
const int DIM_A      = 4096;  // WA rows, WB cols
const int DIM_B      = 16;    // WB rows, WC cols
const int OUT_DIM    =  8;    // WC rows
const int BATCH_SIZE = 2048;  // number of input columns processed in parallel

// WA (4096×16) is tiled into NUM_TILES=128 tiles of SUBGROUP_SIZE=32 rows.
// For each tile, thread t loads exactly 1 row from SSBO; the other 31 rows
// arrive via subgroup shuffle.  Total SSBO loads per thread: 128 rows × 16
// elements = 2 048 fp16 reads (vs 4 096×16 = 65 536 in naive — 32× reduction).
const int SUBGROUP_SIZE = 32;
const int NUM_TILES     = DIM_A / SUBGROUP_SIZE;  // 128

// ─── SSBOs – fp16, column-major for input/output ──────────────────────────
layout(std430, set = 0, binding = 0) readonly buffer InputBuf {
    float16_t u_input[IN_DIM * BATCH_SIZE];    // 16×2048 = 32768 elements
};

layout(std430, set = 0, binding = 1) readonly buffer WABuf {
    float16_t WA[DIM_A * IN_DIM];              // 4096×16 = 65536 elements, row-major
};

layout(std430, set = 0, binding = 2) readonly buffer WBBuf {
    float16_t WB[DIM_B * DIM_A];               // 32×4096 = 131072 elements, row-major
};

layout(std430, set = 0, binding = 3) readonly buffer WCBuf {
    float16_t WC[OUT_DIM * DIM_B];             // 8×32 = 256 elements
};

layout(std430, set = 0, binding = 4) writeonly buffer OutputBuf {
    float16_t u_output[OUT_DIM * BATCH_SIZE];  // 8×2048 = 16384 elements
};

layout(location = 0) out vec4 fragColor;

// ──────────────────────────────────────────────────────────────────────────
// COOPERATIVE LOAD VERSION  (tiled WA, naive WB/WC)
//
// Step 1 – temp1 = WA · u_input[:, col]   (4096×1)  ← cooperative
//   WA is tiled into NUM_TILES=128 tiles of 32 rows each.
//   For each tile:
//     • Thread t loads its 1 assigned row: WA[tile*32 + t, :] → rowA[IN_DIM]
//     • 32-round cooperative ring:
//         round r: thread t currently holds the row originally owned by
//                  srcThread = (myLane + r) % 32.
//         Compute dot(rowA, inp) → write to temp1[tile*32 + srcThread].
//         Shuffle: thread t receives rowA from lane (t+1)%32.
//     • After 32 rounds, all 32 elements of this tile's temp1 slice are filled.
//   Total SSBO reads per thread: 128 × 16 fp16  (32× fewer than naive).
//
// Step 2 – temp2 = WB · temp1             (32×1)  ← naive for now
//   (Tiled cooperative WB version is commented out below.)
//
// Step 3 – temp3 = WC · temp2             (8×1)   ← naive
//   WC is 8×32 = 256 bytes, always L1-resident.
// ──────────────────────────────────────────────────────────────────────────

void main()
{
    int  col    = int(gl_FragCoord.x);
    uint myLane = gl_SubgroupInvocationID;   // 0 .. SUBGROUP_SIZE-1

    // ── Load this invocation's input column ────────────────────────────────
    float16_t inp[IN_DIM];
    for (int k = 0; k < IN_DIM; k++) {
        inp[k] = u_input[col * IN_DIM + k];
    }

    // ── Step 1: temp1 = WA · inp  (tiled cooperative) ────────────────────
    //
    // Process WA one tile (32 rows) at a time.
    // Thread t loads row (tile*32 + t), then rotates it around the warp for
    // 32 rounds so that every thread can compute dot products for all 32 rows
    // in the tile.  Only 1 SSBO load per thread per tile.
    float16_t temp1[DIM_A];
    float16_t rowA[IN_DIM];   // single WA row, rotated around the warp

    for (int tile = 0; tile < NUM_TILES; tile++) {
        // Each thread loads its one assigned row for this tile.
        int rowIdx = tile * SUBGROUP_SIZE + int(myLane);
        for (int k = 0; k < IN_DIM; k++) {
            rowA[k] = WA[rowIdx * IN_DIM + k];
        }

        // 32-round cooperative ring.
        // In round r, thread t holds the row originally loaded by srcThread.
        // All threads compute the dot product for that row and write temp1.
        // Each temp1 element is written redundantly (32×) but always with the
        // same correct value — final write wins.
        for (int r = 0; r < SUBGROUP_SIZE; r++) {
            int srcThread = (int(myLane) + r) % SUBGROUP_SIZE;

            float16_t dot_val = float16_t(0.0);
            for (int k = 0; k < IN_DIM; k++) {
                dot_val += rowA[k] * inp[k];
            }
            temp1[tile * SUBGROUP_SIZE + srcThread] = dot_val;

            // Shuffle rowA to next lane (thread t receives from lane (t+1)%32).
            if (r < SUBGROUP_SIZE - 1) {
                uint nextLane = (myLane + 1u) % uint(SUBGROUP_SIZE);
                for (int k = 0; k < IN_DIM; k++) {
                    rowA[k] = float16_t(subgroupShuffle(float(rowA[k]), nextLane));
                }
            }
        }
    }

    // ── Step 2: temp2 = WB · temp1  (naive) ──────────────────────────────
    float16_t temp2[DIM_B];
    for (int row = 0; row < DIM_B; row++) {
        float16_t acc = float16_t(0.0);
        for (int k = 0; k < DIM_A; k++) {
            acc += WB[row * DIM_A + k] * temp1[k];
        }
        temp2[row] = acc;
    }

    // ── Step 3: temp3 = WC · temp2  (naive, WC is 8×16 = 256 bytes, always L1) ─
    float16_t temp3[OUT_DIM];
    for (int row = 0; row < OUT_DIM; row++) {
        float16_t acc = float16_t(0.0);
        for (int k = 0; k < DIM_B; k++) {
            acc += WC[row * DIM_B + k] * temp2[k];
        }
        temp3[row] = acc;
    }

    // ── Write output ──────────────────────────────────────────────────────
    for (int i = 0; i < OUT_DIM; i++) {
        u_output[col * OUT_DIM + i] = temp3[i];
    }

    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
}
