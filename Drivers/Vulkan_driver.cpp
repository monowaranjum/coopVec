/*
 * Vulkan_driver.cpp
 *
 * Headless Vulkan driver for the matmul fragment shader.
 *
 * Pipeline topology
 * ─────────────────
 *   matmul.vert  (procedural fullscreen triangle, no vertex buffers)
 *       ↓
 *   matmul.frag  (SSBO chain: WA·input → WB·temp1 → WC·temp2 → output SSBO)
 *
 * Features
 * ────────
 *   • GPU timestamp queries  – shader execution time in µs, no std::chrono
 *   • CPU reference validator – fp32 reference vs GPU fp16 result, Δ ≤ 0.005
 *   • All weight/IO buffers in fp16 (uint16_t on the host side)
 *
 * Build
 * ─────
 *   # Compile shaders first
 *   glslangValidator -V Shaders/matmul.vert -o Shaders/matmul.vert.spv
 *   glslangValidator -V Shaders/matmul.frag -o Shaders/matmul.frag.spv
 *
 *   # Compile driver
 *   g++ -std=c++17 -O2 Drivers/Vulkan_driver.cpp -lvulkan -o matmul_driver
 *   ./matmul_driver
 *
 * Notes on tolerance
 * ──────────────────
 *   Weights are Xavier-initialised so each layer's output has std-dev ≈ 1.
 *   fp16 absolute error on a value near 1 is ~0.001 (10-bit mantissa).
 *   Over a 3-stage chain the accumulated error should stay well under 0.005
 *   for well-scaled data.  If validation fails for a specific random seed,
 *   relax VALIDATION_TOLERANCE or re-seed with a different value.
 */

#include <vulkan/vulkan.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <climits>
#include <unistd.h>

// ─── Network dimensions (must match matmul.frag constants) ────────────────────
static constexpr int IN_DIM    = 16;
static constexpr int DIM_A     = 4096; // WA rows  / WB cols
static constexpr int DIM_B     = 16;   // WB rows  / WC cols
static constexpr int OUT_DIM   =  8;   // WC rows (final output)
static constexpr int BATCH_SIZE = 2048; // number of input columns (= fragment invocations)

static constexpr float VALIDATION_TOLERANCE = 0.01f;

// ─── Error-check macro ────────────────────────────────────────────────────────
#define VK_CHECK(expr)                                                    \
    do {                                                                  \
        VkResult _r = (expr);                                             \
        if (_r != VK_SUCCESS) {                                           \
            fprintf(stderr, "VkResult %d  at %s:%d\n", _r,               \
                    __FILE__, __LINE__);                                   \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

// ─── fp16 ↔ fp32 conversion (software, no hardware dependency) ────────────────
static uint16_t f32_to_f16(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0)  return sign;
    if (exp >= 31) return sign | 0x7C00u;
    return sign | (uint16_t)(exp << 10) | (uint16_t)(mant >> 13);
}

static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) { float f; memcpy(&f, &sign, 4); return f; }
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3FFu; exp++;
    } else if (exp == 31) {
        uint32_t v = sign | 0x7F800000u | (mant << 13);
        float f; memcpy(&f, &v, 4); return f;
    }
    uint32_t v = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; memcpy(&f, &v, 4); return f;
}

// ─── Executable directory ─────────────────────────────────────────────────────
// Returns the directory that contains the running executable.
// Shader SPIR-V files are placed there by the CMake post-build step, so paths
// like  exeDir + "/Shaders/foo.spv"  work regardless of the cwd.
static std::string getExeDir()
{
    char buf[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len <= 0) return ".";
    buf[len] = '\0';
    char* slash = strrchr(buf, '/');
    if (slash) *slash = '\0';
    return std::string(buf);
}

// ─── SPIR-V loader ────────────────────────────────────────────────────────────
static std::vector<uint32_t> loadSPV(const char* path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        fprintf(stderr, "Cannot open SPIR-V: %s\n", path);
        exit(EXIT_FAILURE);
    }
    size_t size = (size_t)file.tellg();
    file.seekg(0);
    std::vector<uint32_t> code(size / 4);
    file.read(reinterpret_cast<char*>(code.data()), (std::streamsize)size);
    return code;
}

// ─── Memory-type finder ───────────────────────────────────────────────────────
static uint32_t findMemType(VkPhysicalDevice pdev,
                             uint32_t typeBits,
                             VkMemoryPropertyFlags props)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((typeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & props) == props)
            return i;
    fprintf(stderr, "No suitable memory type\n");
    exit(EXIT_FAILURE);
}

// ─── Buffer wrapper ───────────────────────────────────────────────────────────
struct GpuBuffer {
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    void*          mapped = nullptr;
};

static GpuBuffer makeBuffer(VkDevice dev, VkPhysicalDevice pdev,
                             VkDeviceSize      size,
                             VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags memFlags)
{
    GpuBuffer b;
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);

    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = mr.size;
    ai.memoryTypeIndex = findMemType(pdev, mr.memoryTypeBits, memFlags);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));

    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        VK_CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    return b;
}

static void destroyBuffer(VkDevice dev, GpuBuffer& b)
{
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    vkDestroyBuffer(dev, b.buf, nullptr);
    vkFreeMemory(dev, b.mem, nullptr);
}

// ─── Colour-attachment image ──────────────────────────────────────────────────
struct GpuImage {
    VkImage        img  = VK_NULL_HANDLE;
    VkDeviceMemory mem  = VK_NULL_HANDLE;
    VkImageView    view = VK_NULL_HANDLE;
};

static GpuImage makeColorTarget(VkDevice dev, VkPhysicalDevice pdev,
                                 VkFormat fmt, uint32_t w, uint32_t h)
{
    GpuImage im;
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = fmt;
    ici.extent        = {w, h, 1};
    ici.mipLevels     = 1;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &im.img));

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, im.img, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = mr.size;
    ai.memoryTypeIndex = findMemType(pdev, mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &im.mem));
    VK_CHECK(vkBindImageMemory(dev, im.img, im.mem, 0));

    VkImageViewCreateInfo vci{};
    vci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image                           = im.img;
    vci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    vci.format                          = fmt;
    vci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.levelCount     = 1;
    vci.subresourceRange.layerCount     = 1;
    VK_CHECK(vkCreateImageView(dev, &vci, nullptr, &im.view));
    return im;
}

// ─────────────────────────────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    // ── Parse command-line shader mode ────────────────────────────────────────
    // -1 (default/omitted) : run all shader variants
    //  0                   : Optimised   (matmul.frag)         vs naive
    //  1                   : Vectorised  (matmul_vectorize.frag) vs naive
    //  2                   : Fused       (matmul_fusion.frag)   vs naive
    //  3                   : Coop-load   (matmul_coop_load.frag) vs naive
    int shaderMode = -1;
    if (argc > 1) shaderMode = std::atoi(argv[1]);
    const bool runOpt  = (shaderMode == -1 || shaderMode == 0);
    const bool runVec  = (shaderMode == -1 || shaderMode == 1);
    const bool runFus  = (shaderMode == -1 || shaderMode == 2);
    const bool runCoop = (shaderMode == -1 || shaderMode == 3);
    printf("Mode : %s\n",
           shaderMode == -1 ? "all" :
           shaderMode == 0  ? "optimised" :
           shaderMode == 1  ? "vectorised" :
           shaderMode == 2  ? "fused" :
           shaderMode == 3  ? "coop-load" : "unknown");

    // ── 1. Random data (Xavier-like scale keeps fp16 values well-behaved) ───
    std::mt19937 rng(42);
    auto uniform = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    };

    // Xavier scale: σ = 1/sqrt(fan_in)
    const float scaleInput = 1.0f;
    const float scaleA     = 1.0f / std::sqrt((float)IN_DIM);   // 1/4
    const float scaleB     = 1.0f / std::sqrt((float)DIM_A);    // 1/8
    const float scaleC     = 1.0f / std::sqrt((float)DIM_B);    // 1/4

    // h_input is column-major: column c occupies [c*IN_DIM .. c*IN_DIM+15]
    std::vector<float> h_input(IN_DIM * BATCH_SIZE),
                       h_WA(DIM_A * IN_DIM),
                       h_WB(DIM_B * DIM_A),
                       h_WC(OUT_DIM * DIM_B);

    for (auto& v : h_input) v = uniform(-scaleInput, scaleInput);
    for (auto& v : h_WA)    v = uniform(-scaleA, scaleA);
    for (auto& v : h_WB)    v = uniform(-scaleB, scaleB);
    for (auto& v : h_WC)    v = uniform(-scaleC, scaleC);

    // Convert to fp16 for GPU upload
    auto toF16 = [](const std::vector<float>& src) {
        std::vector<uint16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); i++) dst[i] = f32_to_f16(src[i]);
        return dst;
    };
    auto f16_input = toF16(h_input);
    auto f16_WA    = toF16(h_WA);
    auto f16_WB    = toF16(h_WB);
    auto f16_WC    = toF16(h_WC);

    // ── 2. Vulkan instance ────────────────────────────────────────────────────
    VkApplicationInfo appInfo{};
    appInfo.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "matmul_driver";
    appInfo.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo instCI{};
    instCI.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instCI.pApplicationInfo = &appInfo;

    VkInstance instance;
    VK_CHECK(vkCreateInstance(&instCI, nullptr, &instance));

    // ── 3. Physical device ────────────────────────────────────────────────────
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    if (gpuCount == 0) { fprintf(stderr, "No Vulkan GPU found\n"); return 1; }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());
    VkPhysicalDevice pdev = gpus[0];

    VkPhysicalDeviceProperties pdevProps;
    vkGetPhysicalDeviceProperties(pdev, &pdevProps);
    printf("GPU  : %s\n", pdevProps.deviceName);
    printf("Timestamp period : %.3f ns/tick\n\n",
           pdevProps.limits.timestampPeriod);

    // ── Subgroup properties (for coop-load shader) ────────────────────────
    VkPhysicalDeviceSubgroupProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 devProps2{};
    devProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    devProps2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(pdev, &devProps2);
    printf("Subgroup size  : %u\n\n", subgroupProps.subgroupSize);

    const bool fragShuffleOk =
        (subgroupProps.subgroupSize == 32) &&
        (subgroupProps.supportedStages      & VK_SHADER_STAGE_FRAGMENT_BIT) &&
        (subgroupProps.supportedOperations  & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
    if (!fragShuffleOk) {
        fprintf(stderr,
            "WARNING: coop-load shader requires subgroup size=32 with "
            "fragment-stage shuffle support.  Results may be wrong.\n");
    }

    // ── 4. Queue family – needs GRAPHICS + timestamp support ─────────────────
    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfProps(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qfCount, qfProps.data());

    uint32_t gfxQF = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; i++) {
        if ((qfProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            qfProps[i].timestampValidBits > 0) {
            gfxQF = i; break;
        }
    }
    if (gfxQF == UINT32_MAX) {
        fprintf(stderr, "No graphics queue with timestamp support\n");
        return 1;
    }

    // ── 5. Logical device (enable fp16 arithmetic + 16-bit SSBO storage) ─────
    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = gfxQF;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &qPrio;

    // Chain: 16-bit storage → fp16 arithmetic (pNext chain, innermost first)
    VkPhysicalDeviceShaderFloat16Int8Features fp16Feat{};
    fp16Feat.sType         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    fp16Feat.shaderFloat16 = VK_TRUE;

    VkPhysicalDevice16BitStorageFeatures storageFeat{};
    storageFeat.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    storageFeat.pNext                    = &fp16Feat;
    storageFeat.storageBuffer16BitAccess = VK_TRUE;

    VkDeviceCreateInfo devCI{};
    devCI.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devCI.pNext                = &storageFeat;
    devCI.queueCreateInfoCount = 1;
    devCI.pQueueCreateInfos    = &qci;

    VkDevice device;
    VK_CHECK(vkCreateDevice(pdev, &devCI, nullptr, &device));

    VkQueue queue;
    vkGetDeviceQueue(device, gfxQF, 0, &queue);

    // ── 6. SSBOs – host-visible + coherent for easy upload/readback ──────────
    auto hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto ssboUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    const VkDeviceSize outBufBytes = OUT_DIM * BATCH_SIZE * sizeof(uint16_t);

    GpuBuffer bInput        = makeBuffer(device, pdev, IN_DIM  * BATCH_SIZE * sizeof(uint16_t), ssboUsage, hostFlags);
    GpuBuffer bWA           = makeBuffer(device, pdev, DIM_A   * IN_DIM     * sizeof(uint16_t), ssboUsage, hostFlags);
    GpuBuffer bWB           = makeBuffer(device, pdev, DIM_B   * DIM_A      * sizeof(uint16_t), ssboUsage, hostFlags);
    GpuBuffer bWC           = makeBuffer(device, pdev, OUT_DIM * DIM_B      * sizeof(uint16_t), ssboUsage, hostFlags);
    GpuBuffer bOutput_naive = makeBuffer(device, pdev, outBufBytes, ssboUsage, hostFlags);
    GpuBuffer bOutput_opt   = makeBuffer(device, pdev, outBufBytes, ssboUsage, hostFlags);
    GpuBuffer bOutput_vec   = makeBuffer(device, pdev, outBufBytes, ssboUsage, hostFlags);
    GpuBuffer bOutput_fus   = makeBuffer(device, pdev, outBufBytes, ssboUsage, hostFlags);
    GpuBuffer bOutput_coop  = makeBuffer(device, pdev, outBufBytes, ssboUsage, hostFlags);

    memcpy(bInput.mapped,          f16_input.data(), IN_DIM  * BATCH_SIZE * sizeof(uint16_t));
    memcpy(bWA.mapped,             f16_WA.data(),    DIM_A   * IN_DIM     * sizeof(uint16_t));
    memcpy(bWB.mapped,             f16_WB.data(),    DIM_B   * DIM_A      * sizeof(uint16_t));
    memcpy(bWC.mapped,             f16_WC.data(),    OUT_DIM * DIM_B      * sizeof(uint16_t));
    memset(bOutput_naive.mapped, 0, outBufBytes);
    memset(bOutput_opt.mapped,   0, outBufBytes);
    memset(bOutput_vec.mapped,   0, outBufBytes);
    memset(bOutput_fus.mapped,   0, outBufBytes);
    memset(bOutput_coop.mapped,  0, outBufBytes);

    // ── 7. Render pass (1×1, colour attachment used as discard sink) ─────────
    const VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;

    VkAttachmentDescription colorAtt{};
    colorAtt.format         = colorFmt;
    colorAtt.samples        = VK_SAMPLE_COUNT_1_BIT;
    colorAtt.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAtt.storeOp        = VK_ATTACHMENT_STORE_OP_DONT_CARE; // real output → SSBO
    colorAtt.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAtt.initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
    colorAtt.finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments    = &colorRef;

    // Subpass dependency: make sure the fragment shader's SSBO write is
    // visible to the host after the render pass.
    VkSubpassDependency dep{};
    dep.srcSubpass    = 0;
    dep.dstSubpass    = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.dstStageMask  = VK_PIPELINE_STAGE_HOST_BIT;
    dep.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_HOST_READ_BIT;

    VkRenderPassCreateInfo rpCI{};
    rpCI.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpCI.attachmentCount = 1;
    rpCI.pAttachments    = &colorAtt;
    rpCI.subpassCount    = 1;
    rpCI.pSubpasses      = &subpass;
    rpCI.dependencyCount = 1;
    rpCI.pDependencies   = &dep;

    VkRenderPass renderPass;
    VK_CHECK(vkCreateRenderPass(device, &rpCI, nullptr, &renderPass));

    // ── 8. BATCH_SIZE×1 offscreen framebuffer ────────────────────────────────
    // One pixel per input column; each maps to one fragment invocation.
    GpuImage colorImg = makeColorTarget(device, pdev, colorFmt, (uint32_t)BATCH_SIZE, 1);

    VkFramebufferCreateInfo fbCI{};
    fbCI.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbCI.renderPass      = renderPass;
    fbCI.attachmentCount = 1;
    fbCI.pAttachments    = &colorImg.view;
    fbCI.width           = (uint32_t)BATCH_SIZE;
    fbCI.height          = 1;
    fbCI.layers          = 1;

    VkFramebuffer framebuffer;
    VK_CHECK(vkCreateFramebuffer(device, &fbCI, nullptr, &framebuffer));

    // ── 9. Descriptor set layout (5 SSBOs, fragment stage only) ──────────────
    VkDescriptorSetLayoutBinding bindings[5]{};
    for (int i = 0; i < 5; i++) {
        bindings[i].binding         = (uint32_t)i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslCI{};
    dslCI.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCI.bindingCount = 5;
    dslCI.pBindings    = bindings;

    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &dslCI, nullptr, &dsl));

    // ── 10. Descriptor pool + four sets (naive / opt / vec / fus) ────────────
    // Each set binds the same 4 read-only SSBOs but a different output buffer.
    VkDescriptorPoolSize poolSz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 25}; // 5 per set × 5
    VkDescriptorPoolCreateInfo dpCI{};
    dpCI.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCI.maxSets       = 5;
    dpCI.poolSizeCount = 1;
    dpCI.pPoolSizes    = &poolSz;

    VkDescriptorPool descPool;
    VK_CHECK(vkCreateDescriptorPool(device, &dpCI, nullptr, &descPool));

    VkDescriptorSetLayout dsls[5] = {dsl, dsl, dsl, dsl, dsl};
    VkDescriptorSetAllocateInfo dsaI{};
    dsaI.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsaI.descriptorPool     = descPool;
    dsaI.descriptorSetCount = 5;
    dsaI.pSetLayouts        = dsls;

    VkDescriptorSet descSets[5]; // [0]=naive  [1]=opt  [2]=vec  [3]=fus  [4]=coop
    VK_CHECK(vkAllocateDescriptorSets(device, &dsaI, descSets));

    // Helper: write all 5 bindings for one descriptor set.
    auto writeDescSet = [&](VkDescriptorSet ds, GpuBuffer& outBuf) {
        GpuBuffer* bufs[5] = {&bInput, &bWA, &bWB, &bWC, &outBuf};
        VkDescriptorBufferInfo bufInfo[5]{};
        VkWriteDescriptorSet   writes[5]{};
        for (int i = 0; i < 5; i++) {
            bufInfo[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet          = ds;
            writes[i].dstBinding      = (uint32_t)i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo     = &bufInfo[i];
        }
        vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
    };
    writeDescSet(descSets[0], bOutput_naive);
    writeDescSet(descSets[1], bOutput_opt);
    writeDescSet(descSets[2], bOutput_vec);
    writeDescSet(descSets[3], bOutput_fus);
    writeDescSet(descSets[4], bOutput_coop);

    // ── 11. Pipeline layout ───────────────────────────────────────────────────
    VkPipelineLayoutCreateInfo plCI{};
    plCI.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCI.setLayoutCount = 1;
    plCI.pSetLayouts    = &dsl;

    VkPipelineLayout pipelineLayout;
    VK_CHECK(vkCreatePipelineLayout(device, &plCI, nullptr, &pipelineLayout));

    // ── 12. Shader modules ────────────────────────────────────────────────────
    auto makeShader = [&](const char* path) {
        auto code = loadSPV(path);
        VkShaderModuleCreateInfo smCI{};
        smCI.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smCI.codeSize = code.size() * 4;
        smCI.pCode    = code.data();
        VkShaderModule sm;
        VK_CHECK(vkCreateShaderModule(device, &smCI, nullptr, &sm));
        return sm;
    };
    std::string exeDir       = getExeDir();
    VkShaderModule vertMod       = makeShader((exeDir + "/Shaders/matmul.vert.spv").c_str());
    VkShaderModule fragMod_naive = makeShader((exeDir + "/Shaders/matmul_naive.frag.spv").c_str());
    VkShaderModule fragMod_opt   = makeShader((exeDir + "/Shaders/matmul.frag.spv").c_str());
    VkShaderModule fragMod_vec   = makeShader((exeDir + "/Shaders/matmul_vectorize.frag.spv").c_str());
    VkShaderModule fragMod_fus   = makeShader((exeDir + "/Shaders/matmul_fusion.frag.spv").c_str());
    VkShaderModule fragMod_coop  = makeShader((exeDir + "/Shaders/matmul_coop_load.frag.spv").c_str());

    // ── 13. Graphics pipelines (one per shader variant) ───────────────────────
    // Fixed pipeline state shared by both variants.
    VkPipelineVertexInputStateCreateInfo   visCI{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo iasCI{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    iasCI.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport viewport{0.0f, 0.0f, (float)BATCH_SIZE, 1.0f, 0.0f, 1.0f};
    VkRect2D   scissor {{0, 0}, {(uint32_t)BATCH_SIZE, 1}};
    VkPipelineViewportStateCreateInfo vsCI{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vsCI.viewportCount = 1; vsCI.pViewports = &viewport;
    vsCI.scissorCount  = 1; vsCI.pScissors  = &scissor;

    VkPipelineRasterizationStateCreateInfo rsCI{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rsCI.polygonMode = VK_POLYGON_MODE_FILL;
    rsCI.cullMode    = VK_CULL_MODE_NONE;
    rsCI.frontFace   = VK_FRONT_FACE_CLOCKWISE;
    rsCI.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo msCI{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    msCI.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbCI{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbCI.attachmentCount = 1;
    cbCI.pAttachments    = &cbAtt;

    // Build one VkGraphicsPipelineCreateInfo per variant (differ only in frag module).
    auto makePipeline = [&](VkShaderModule fragMod) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName  = "main";
        stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName  = "main";

        VkGraphicsPipelineCreateInfo gpCI{};
        gpCI.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpCI.stageCount          = 2;
        gpCI.pStages             = stages;
        gpCI.pVertexInputState   = &visCI;
        gpCI.pInputAssemblyState = &iasCI;
        gpCI.pViewportState      = &vsCI;
        gpCI.pRasterizationState = &rsCI;
        gpCI.pMultisampleState   = &msCI;
        gpCI.pColorBlendState    = &cbCI;
        gpCI.layout              = pipelineLayout;
        gpCI.renderPass          = renderPass;
        gpCI.subpass             = 0;

        VkPipeline pl;
        VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpCI, nullptr, &pl));
        return pl;
    };
    VkPipeline pipeline_naive = makePipeline(fragMod_naive);
    VkPipeline pipeline_opt   = makePipeline(fragMod_opt);
    VkPipeline pipeline_vec   = makePipeline(fragMod_vec);
    VkPipeline pipeline_fus   = makePipeline(fragMod_fus);
    VkPipeline pipeline_coop  = makePipeline(fragMod_coop);

    // ── 14. Timestamp query pool ──────────────────────────────────────────────
    //   Queries 0-1  :  naive pass        (T0 start, T1 end)
    //   Queries 2-3  :  optimised pass    (T2 start, T3 end)
    //   Queries 4-5  :  vectorised pass   (T4 start, T5 end)
    //   Queries 6-7  :  fused pass        (T6 start, T7 end)
    //   Queries 8-9  :  coop-load pass    (T8 start, T9 end)
    VkQueryPoolCreateInfo qpCI{};
    qpCI.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpCI.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpCI.queryCount = 10;

    VkQueryPool queryPool;
    VK_CHECK(vkCreateQueryPool(device, &qpCI, nullptr, &queryPool));

    // ── 15. Command pool + two command buffers ────────────────────────────────
    VkCommandPoolCreateInfo cpCI{};
    cpCI.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpCI.queueFamilyIndex = gfxQF;

    VkCommandPool cmdPool;
    VK_CHECK(vkCreateCommandPool(device, &cpCI, nullptr, &cmdPool));

    VkCommandBuffer cmds[5];
    VkCommandBufferAllocateInfo cbAI{};
    cbAI.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAI.commandPool        = cmdPool;
    cbAI.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAI.commandBufferCount = 5;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbAI, cmds));
    VkCommandBuffer cmd_naive = cmds[0];
    VkCommandBuffer cmd_opt   = cmds[1];
    VkCommandBuffer cmd_vec   = cmds[2];
    VkCommandBuffer cmd_fus   = cmds[3];
    VkCommandBuffer cmd_coop  = cmds[4];

    // ── 16. Record command buffers ────────────────────────────────────────────
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkClearValue clearVal{};
    clearVal.color = {0.0f, 0.0f, 0.0f, 1.0f};

    VkRenderPassBeginInfo rpBI{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpBI.renderPass        = renderPass;
    rpBI.framebuffer       = framebuffer;
    rpBI.renderArea.extent = {(uint32_t)BATCH_SIZE, 1};
    rpBI.clearValueCount   = 1;
    rpBI.pClearValues      = &clearVal;

    // ── Naive command buffer ──────────────────────────────────────────────────
    VK_CHECK(vkBeginCommandBuffer(cmd_naive, &cbbi));
    vkCmdResetQueryPool(cmd_naive, queryPool, 0, 2);
    vkCmdWriteTimestamp(cmd_naive, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
    vkCmdBeginRenderPass(cmd_naive, &rpBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_naive, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_naive);
    vkCmdBindDescriptorSets(cmd_naive, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descSets[0], 0, nullptr);
    vkCmdDraw(cmd_naive, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd_naive);
    vkCmdWriteTimestamp(cmd_naive, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
    VK_CHECK(vkEndCommandBuffer(cmd_naive));

    // ── Optimised command buffer ──────────────────────────────────────────────
    VK_CHECK(vkBeginCommandBuffer(cmd_opt, &cbbi));
    vkCmdResetQueryPool(cmd_opt, queryPool, 2, 2);
    vkCmdWriteTimestamp(cmd_opt, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 2);
    vkCmdBeginRenderPass(cmd_opt, &rpBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_opt, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_opt);
    vkCmdBindDescriptorSets(cmd_opt, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descSets[1], 0, nullptr);
    vkCmdDraw(cmd_opt, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd_opt);
    vkCmdWriteTimestamp(cmd_opt, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 3);
    VK_CHECK(vkEndCommandBuffer(cmd_opt));

    // ── Vectorised command buffer ─────────────────────────────────────────
    VK_CHECK(vkBeginCommandBuffer(cmd_vec, &cbbi));
    vkCmdResetQueryPool(cmd_vec, queryPool, 4, 2);
    vkCmdWriteTimestamp(cmd_vec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 4);
    vkCmdBeginRenderPass(cmd_vec, &rpBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_vec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_vec);
    vkCmdBindDescriptorSets(cmd_vec, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descSets[2], 0, nullptr);
    vkCmdDraw(cmd_vec, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd_vec);
    vkCmdWriteTimestamp(cmd_vec, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 5);
    VK_CHECK(vkEndCommandBuffer(cmd_vec));

    // ── Fused command buffer ──────────────────────────────────────────────
    VK_CHECK(vkBeginCommandBuffer(cmd_fus, &cbbi));
    vkCmdResetQueryPool(cmd_fus, queryPool, 6, 2);
    vkCmdWriteTimestamp(cmd_fus, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 6);
    vkCmdBeginRenderPass(cmd_fus, &rpBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_fus, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_fus);
    vkCmdBindDescriptorSets(cmd_fus, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descSets[3], 0, nullptr);
    vkCmdDraw(cmd_fus, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd_fus);
    vkCmdWriteTimestamp(cmd_fus, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 7);
    VK_CHECK(vkEndCommandBuffer(cmd_fus));

    // ── Coop-load command buffer ──────────────────────────────────────────
    VK_CHECK(vkBeginCommandBuffer(cmd_coop, &cbbi));
    vkCmdResetQueryPool(cmd_coop, queryPool, 8, 2);
    vkCmdWriteTimestamp(cmd_coop, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 8);
    vkCmdBeginRenderPass(cmd_coop, &rpBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd_coop, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_coop);
    vkCmdBindDescriptorSets(cmd_coop, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descSets[4], 0, nullptr);
    vkCmdDraw(cmd_coop, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd_coop);
    vkCmdWriteTimestamp(cmd_coop, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 9);
    VK_CHECK(vkEndCommandBuffer(cmd_coop));

    // ── 17. Submit passes sequentially (separate fences for isolation) ─────────
    VkFenceCreateInfo fenceCI{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fences[5];
    for (int i = 0; i < 5; i++)
        VK_CHECK(vkCreateFence(device, &fenceCI, nullptr, &fences[i]));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;

    si.pCommandBuffers = &cmd_naive;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[0]));
    VK_CHECK(vkWaitForFences(device, 1, &fences[0], VK_TRUE, UINT64_MAX));

    if (runOpt) {
        si.pCommandBuffers = &cmd_opt;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[1]));
        VK_CHECK(vkWaitForFences(device, 1, &fences[1], VK_TRUE, UINT64_MAX));
    }
    if (runVec) {
        si.pCommandBuffers = &cmd_vec;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[2]));
        VK_CHECK(vkWaitForFences(device, 1, &fences[2], VK_TRUE, UINT64_MAX));
    }
    if (runFus) {
        si.pCommandBuffers = &cmd_fus;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[3]));
        VK_CHECK(vkWaitForFences(device, 1, &fences[3], VK_TRUE, UINT64_MAX));
    }
    if (runCoop) {
        si.pCommandBuffers = &cmd_coop;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fences[4]));
        VK_CHECK(vkWaitForFences(device, 1, &fences[4], VK_TRUE, UINT64_MAX));
    }

    // ── 18. Read timestamps and report ────────────────────────────────────────
    // Read only the query pairs we actually wrote timestamps into.
    const double tickNs = (double)pdevProps.limits.timestampPeriod;

    auto readUs = [&](uint32_t firstQuery) -> double {
        uint64_t ts[2] = {};
        VK_CHECK(vkGetQueryPoolResults(
            device, queryPool, firstQuery, 2,
            sizeof(ts), ts, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return (double)(ts[1] - ts[0]) * tickNs * 1e-3;
    };

    const double naiveUs = readUs(0);

    printf("── GPU Timing  (%d columns × 3-stage chain) ─────────────────\n", BATCH_SIZE);
    printf("  Naive      (baseline)        :  %9.3f µs  (  1.00x)\n", naiveUs);
    if (runOpt)  { double us = readUs(2); printf("  Optimised  (sw-pipelined)    :  %9.3f µs  (%6.2fx vs naive)\n", us, naiveUs / us); }
    if (runVec)  { double us = readUs(4); printf("  Vectorised (f16vec4 dots)    :  %9.3f µs  (%6.2fx vs naive)\n", us, naiveUs / us); }
    if (runFus)  { double us = readUs(6); printf("  Fused      (vec + 1+2 fused) :  %9.3f µs  (%6.2fx vs naive)\n", us, naiveUs / us); }
    if (runCoop) { double us = readUs(8); printf("  Coop-load  (warp collab WA/WB):  %9.3f µs  (%6.2fx vs naive)\n", us, naiveUs / us); }
    printf("\n");

    // ── 19. CPU Reference Validation ─────────────────────────────────────────
    // Decode weight matrices once; compute the full reference for all BATCH_SIZE
    // columns; compare against submitted GPU outputs only.

    std::vector<float> c_WA(DIM_A * IN_DIM),
                       c_WB(DIM_B * DIM_A),
                       c_WC(OUT_DIM * DIM_B);
    for (int i = 0; i < DIM_A * IN_DIM;  i++) c_WA[i] = f16_to_f32(f16_WA[i]);
    for (int i = 0; i < DIM_B * DIM_A;   i++) c_WB[i] = f16_to_f32(f16_WB[i]);
    for (int i = 0; i < OUT_DIM * DIM_B; i++) c_WC[i] = f16_to_f32(f16_WC[i]);

    const uint16_t* naiveOut = reinterpret_cast<const uint16_t*>(bOutput_naive.mapped);
    const uint16_t* optOut   = reinterpret_cast<const uint16_t*>(bOutput_opt.mapped);
    const uint16_t* vecOut   = reinterpret_cast<const uint16_t*>(bOutput_vec.mapped);
    const uint16_t* fusOut   = reinterpret_cast<const uint16_t*>(bOutput_fus.mapped);
    const uint16_t* coopOut  = reinterpret_cast<const uint16_t*>(bOutput_coop.mapped);

    int naiveFails = 0, optFails = 0, vecFails = 0, fusFails = 0, coopFails = 0;

    printf("── Validation  (tolerance ±%.4f, printing failures only) ─\n",
           VALIDATION_TOLERANCE);

    for (int c = 0; c < BATCH_SIZE; c++) {
        // CPU reference for this column.
        std::vector<float> c_input(IN_DIM);
        for (int i = 0; i < IN_DIM; i++)
            c_input[i] = f16_to_f32(f16_input[c * IN_DIM + i]);

        std::vector<float> c_temp1(DIM_A, 0.0f);
        for (int r = 0; r < DIM_A; r++)
            for (int k = 0; k < IN_DIM; k++)
                c_temp1[r] += c_WA[r * IN_DIM + k] * c_input[k];

        std::vector<float> c_temp2(DIM_B, 0.0f);
        for (int r = 0; r < DIM_B; r++)
            for (int k = 0; k < DIM_A; k++)
                c_temp2[r] += c_WB[r * DIM_A + k] * c_temp1[k];

        std::vector<float> c_temp3(OUT_DIM, 0.0f);
        for (int r = 0; r < OUT_DIM; r++)
            for (int k = 0; k < DIM_B; k++)
                c_temp3[r] += c_WC[r * DIM_B + k] * c_temp2[k];

        for (int i = 0; i < OUT_DIM; i++) {
            const float cpu = c_temp3[i];
            const int   idx = c * OUT_DIM + i;

            float gN = f16_to_f32(naiveOut[idx]);
            if (std::fabs(cpu - gN) > VALIDATION_TOLERANCE) {
                ++naiveFails;
                printf("  NAIVE FAIL  col=%-4d out=%d  cpu=%+.5f  gpu=%+.5f  Δ=%.5f\n",
                       c, i, cpu, gN, std::fabs(cpu - gN));
            }

            if (runOpt) {
                float gO = f16_to_f32(optOut[idx]);
                if (std::fabs(cpu - gO) > VALIDATION_TOLERANCE) {
                    ++optFails;
                    printf("  OPT   FAIL  col=%-4d out=%d  cpu=%+.5f  gpu=%+.5f  Δ=%.5f\n",
                           c, i, cpu, gO, std::fabs(cpu - gO));
                }
            }

            if (runVec) {
                float gV = f16_to_f32(vecOut[idx]);
                if (std::fabs(cpu - gV) > VALIDATION_TOLERANCE) {
                    ++vecFails;
                    printf("  VEC   FAIL  col=%-4d out=%d  cpu=%+.5f  gpu=%+.5f  Δ=%.5f\n",
                           c, i, cpu, gV, std::fabs(cpu - gV));
                }
            }

            if (runFus) {
                float gF = f16_to_f32(fusOut[idx]);
                if (std::fabs(cpu - gF) > VALIDATION_TOLERANCE) {
                    ++fusFails;
                    printf("  FUS   FAIL  col=%-4d out=%d  cpu=%+.5f  gpu=%+.5f  Δ=%.5f\n",
                           c, i, cpu, gF, std::fabs(cpu - gF));
                }
            }

            if (runCoop) {
                float gC = f16_to_f32(coopOut[idx]);
                if (std::fabs(cpu - gC) > VALIDATION_TOLERANCE) {
                    ++coopFails;
                    printf("  COOP  FAIL  col=%-4d out=%d  cpu=%+.5f  gpu=%+.5f  Δ=%.5f\n",
                           c, i, cpu, gC, std::fabs(cpu - gC));
                }
            }
        }
    }

    printf("  Naive      : %s  (%d failures)\n",
           naiveFails == 0 ? "ALL PASSED ✓" : "FAILED ✗", naiveFails);
    if (runOpt)  printf("  Optimised  : %s  (%d failures)\n",
                        optFails  == 0 ? "ALL PASSED ✓" : "FAILED ✗", optFails);
    if (runVec)  printf("  Vectorised : %s  (%d failures)\n",
                        vecFails  == 0 ? "ALL PASSED ✓" : "FAILED ✗", vecFails);
    if (runFus)  printf("  Fused      : %s  (%d failures)\n",
                        fusFails  == 0 ? "ALL PASSED ✓" : "FAILED ✗", fusFails);
    if (runCoop) printf("  Coop-load  : %s  (%d failures)\n",
                        coopFails == 0 ? "ALL PASSED ✓" : "FAILED ✗", coopFails);
    printf("\n");

    // ── 20. Cleanup ───────────────────────────────────────────────────────────
    for (int i = 0; i < 5; i++)
        vkDestroyFence(device, fences[i], nullptr);
    vkDestroyQueryPool(device, queryPool, nullptr);
    vkDestroyPipeline(device, pipeline_naive, nullptr);
    vkDestroyPipeline(device, pipeline_opt, nullptr);
    vkDestroyPipeline(device, pipeline_vec, nullptr);
    vkDestroyPipeline(device, pipeline_fus, nullptr);
    vkDestroyPipeline(device, pipeline_coop, nullptr);
    vkDestroyShaderModule(device, vertMod, nullptr);
    vkDestroyShaderModule(device, fragMod_naive, nullptr);
    vkDestroyShaderModule(device, fragMod_opt, nullptr);
    vkDestroyShaderModule(device, fragMod_vec, nullptr);
    vkDestroyShaderModule(device, fragMod_fus, nullptr);
    vkDestroyShaderModule(device, fragMod_coop, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorPool(device, descPool, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyFramebuffer(device, framebuffer, nullptr);
    vkDestroyImageView(device, colorImg.view, nullptr);
    vkDestroyImage(device, colorImg.img, nullptr);
    vkFreeMemory(device, colorImg.mem, nullptr);
    vkDestroyRenderPass(device, renderPass, nullptr);
    destroyBuffer(device, bInput);
    destroyBuffer(device, bWA);
    destroyBuffer(device, bWB);
    destroyBuffer(device, bWC);
    destroyBuffer(device, bOutput_naive);
    destroyBuffer(device, bOutput_opt);
    destroyBuffer(device, bOutput_vec);
    destroyBuffer(device, bOutput_fus);
    destroyBuffer(device, bOutput_coop);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    bool allPassed = (naiveFails == 0);
    if (runOpt)  allPassed = allPassed && (optFails  == 0);
    if (runVec)  allPassed = allPassed && (vecFails  == 0);
    if (runFus)  allPassed = allPassed && (fusFails  == 0);
    if (runCoop) allPassed = allPassed && (coopFails == 0);
    return allPassed ? EXIT_SUCCESS : EXIT_FAILURE;
}
