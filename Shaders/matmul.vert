#version 450

// ─── Minimal "null" vertex shader ─────────────────────────────────────────────
//
// Vulkan always requires a vertex shader in a graphics pipeline. This is the
// closest thing to "null": no vertex buffers, no inputs. Positions are baked
// in as a compile-time constant array indexed by gl_VertexIndex.
//
// A single over-sized triangle covers the entire NDC cube and therefore covers
// every pixel in any viewport. For our 1×1 pixel framebuffer this guarantees
// exactly one fragment at gl_FragCoord = (0.5, 0.5).
//
// Draw call: vkCmdDraw(cmd, 3, 1, 0, 0)   ← 3 vertices, no vertex buffer

void main()
{
    const vec2 pos[3] = vec2[](
        vec2(-1.0, -1.0),   // bottom-left
        vec2( 3.0, -1.0),   // bottom-right (overshoots NDC on purpose)
        vec2(-1.0,  3.0)    // top-left     (overshoots NDC on purpose)
    );
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}
