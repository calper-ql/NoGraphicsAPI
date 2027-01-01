#ifndef NO_GRAPHICS_API_IMPL_H
#define NO_GRAPHICS_API_IMPL_H

#include "Config.h"

#include <cstdint>
#include <span>

#define GPU_DEFAULT_ALIGNMENT 16

#define GPU_DEFINE_HANDLE(object) \
    struct object##_T;            \
    using object = object##_T*;

// NOTE: these are named structs rather than aliases of anonymous structs
// (e.g. `using uint3 = struct { ... };`). GCC does not extend the
// "typedef name for linkage purposes" rule ([dcl.typedef]/9) to alias
// declarations, so anonymous structs named only via `using` have no linkage
// there, which makes API functions taking them by value fail to link. Named
// structs have linkage on every compiler while preserving the same layout.
struct int2
{
    int x, y;
};
struct int3
{
    int x, y, z;
};
struct int4
{
    int x, y, z, w;
};
using uint = uint32_t;
struct uint2
{
    uint x, y;
};
struct uint3
{
    uint x, y, z;
};
struct uint4
{
    uint x, y, z, w;
};
struct float2
{
    float x, y;
};
struct float3
{
    float x, y, z;
};
struct float4
{
    float x, y, z, w;
};
struct float3x4
{
    float4 row0, row1, row2;
};
struct float4x4
{
    float4 row0, row1, row2, row3;
};

// Use standard library span
template <typename T>
using Span = std::span<T>;

// Explicit template for ByteSpan
using ByteSpan = Span<uint8_t>;

// Opaque handles
GPU_DEFINE_HANDLE(GpuDevice)
GPU_DEFINE_HANDLE(GpuPipeline)
GPU_DEFINE_HANDLE(GpuPipeline)
GPU_DEFINE_HANDLE(GpuTexture)
GPU_DEFINE_HANDLE(GpuDepthStencilState)
GPU_DEFINE_HANDLE(GpuBlendState)
GPU_DEFINE_HANDLE(GpuQueue)
GPU_DEFINE_HANDLE(GpuCommandBuffer)
GPU_DEFINE_HANDLE(GpuSemaphore)
#ifdef GPU_SURFACE_EXTENSION
GPU_DEFINE_HANDLE(GpuSurface)
GPU_DEFINE_HANDLE(GpuSurface)
GPU_DEFINE_HANDLE(GpuSwapchain)
#endif
#ifdef GPU_RAY_TRACING_EXTENSION
GPU_DEFINE_HANDLE(GpuAccelerationStructure)
#endif

// Enums
enum RESULT
{
    RESULT_SUCCESS,
    RESULT_FAILURE
};
enum MEMORY
{
    MEMORY_DEFAULT,
    MEMORY_GPU,
    MEMORY_READBACK,
    MEMORY_DESCRIPTOR
};
// The triangles that are not drawn, by the way they go on screen.
enum CULL
{
    CULL_CCW, // counter-clockwise ones
    CULL_CW,  // clockwise ones
    CULL_ALL,
    CULL_NONE
};
enum DEPTH_FLAGS
{
    DEPTH_UNDEFINED = 0x0,
    DEPTH_READ = 0x1, // draw only where depthTest passes
    DEPTH_WRITE = 0x2 // alone: draw everywhere
};
constexpr DEPTH_FLAGS operator|(DEPTH_FLAGS a, DEPTH_FLAGS b)
{
    return static_cast<DEPTH_FLAGS>(static_cast<int>(a) | static_cast<int>(b));
}
enum OP
{
    OP_NEVER,
    OP_LESS,
    OP_EQUAL,
    OP_LESS_EQUAL,
    OP_GREATER,
    OP_NOT_EQUAL,
    OP_GREATER_EQUAL,
    OP_ALWAYS,
    // What to do with the stencil:
    OP_KEEP,
    OP_ZERO,
    OP_REPLACE,   // with Stencil::reference
    OP_INCREMENT, // 255 goes to 0
    OP_DECREMENT, // 0 goes to 255
    OP_INCREMENT_CLAMP,
    OP_DECREMENT_CLAMP,
    OP_INVERT
};
enum BLEND
{
    BLEND_ADD,
    BLEND_SUBTRACT,
    BLEND_REV_SUBTRACT,
    BLEND_MIN,
    BLEND_MAX
};
enum FACTOR
{
    FACTOR_ZERO,
    FACTOR_ONE,
    FACTOR_SRC_COLOR,
    FACTOR_DST_COLOR,
    FACTOR_SRC_ALPHA,
    // One-minus / destination-alpha variants appended after the original set so
    // existing values keep their ordinals. Needed for ordinary alpha
    // compositing (e.g. text/UI: SRC_ALPHA, ONE_MINUS_SRC_ALPHA).
    FACTOR_ONE_MINUS_SRC_COLOR,
    FACTOR_ONE_MINUS_DST_COLOR,
    FACTOR_ONE_MINUS_SRC_ALPHA,
    FACTOR_DST_ALPHA,
    FACTOR_ONE_MINUS_DST_ALPHA
};
enum TOPOLOGY
{
    TOPOLOGY_TRIANGLE_LIST,
    TOPOLOGY_TRIANGLE_STRIP,
    TOPOLOGY_TRIANGLE_FAN
};
enum TEXTURE
{
    TEXTURE_1D,
    TEXTURE_2D,
    TEXTURE_3D,
    TEXTURE_CUBE,
    TEXTURE_2D_ARRAY,
    TEXTURE_CUBE_ARRAY,
    TEXTURE_1D_ARRAY,
    TEXTURE_NONE // in a GpuViewDesc: the texture's own type
};
enum FORMAT
{
    FORMAT_NONE,
    FORMAT_RGBA8_UNORM,
    FORMAT_BGRA8_SRGB,
    FORMAT_D32_FLOAT,
    FORMAT_RG11B10_FLOAT,
    FORMAT_RGB10_A2_UNORM,
    FORMAT_RGB32_FLOAT,
    FORMAT_RG32_FLOAT,
    FORMAT_RGBA32_FLOAT,
    FORMAT_RGBA16_FLOAT,
    // Single-channel 8-bit unorm: coverage masks (font atlases, rasterized
    // SVG icons). Appended so existing ordinals stay stable.
    FORMAT_R8_UNORM,
    // What swapchains usually are (see gpuSwapchainDesc).
    FORMAT_BGRA8_UNORM,
    FORMAT_RG8_UNORM,
    FORMAT_RGBA8_SRGB,
    // Integers: shaders read and write them through Tex2DUint, Tex2DInt, ... (Texture.h).
    FORMAT_R8_UINT,
    FORMAT_RGBA8_UINT,
    FORMAT_R16_UNORM,
    FORMAT_R16_FLOAT,
    FORMAT_RG16_FLOAT,
    FORMAT_R16_UINT,
    FORMAT_RG16_UINT,
    FORMAT_RGBA16_UINT,
    FORMAT_R32_FLOAT,
    FORMAT_R32_UINT,
    FORMAT_R32_SINT,
    FORMAT_RG32_UINT,
    FORMAT_RGBA32_UINT,
    FORMAT_D16_UNORM,
    // Block-compressed, 4 x 4 texels a block: sampled and copied to and from, never drawn to,
    // blitted to or written by shaders.
    FORMAT_BC1_UNORM, // RGB and one bit of alpha
    FORMAT_BC1_SRGB,
    FORMAT_BC3_UNORM, // RGBA
    FORMAT_BC3_SRGB,
    FORMAT_BC4_UNORM,   // R
    FORMAT_BC5_UNORM,   // RG: normal maps
    FORMAT_BC6H_UFLOAT, // HDR RGB
    FORMAT_BC7_UNORM,   // RGBA, better than BC3
    FORMAT_BC7_SRGB,
    // Depth with 8 bits of stencil. Shaders, copies and blits see only the depth.
    FORMAT_D32_FLOAT_S8_UINT /*, ...*/
};
enum FILTER
{
    FILTER_NEAREST,
    FILTER_LINEAR
};
enum USAGE_FLAGS
{
    USAGE_SAMPLED = 1 << 0,
    USAGE_STORAGE = 1 << 1,
    USAGE_COLOR_ATTACHMENT = 1 << 2,
    USAGE_DEPTH_STENCIL_ATTACHMENT = 1 << 3,
    USAGE_TRANSFER_DST = 1 << 4,
    USAGE_TRANSFER_SRC = 1 << 5 /*, ...*/
};
constexpr USAGE_FLAGS operator|(USAGE_FLAGS a, USAGE_FLAGS b)
{
    return static_cast<USAGE_FLAGS>(static_cast<int>(a) | static_cast<int>(b));
}
enum STAGE
{
    STAGE_TRANSFER,
    STAGE_COMPUTE,
    STAGE_RASTER_COLOR_OUT,
    STAGE_PIXEL_SHADER,
    STAGE_VERTEX_SHADER,
    STAGE_ACCELERATION_STRUCTURE_BUILD,
    STAGE_TASK_SHADER,
    STAGE_MESH_SHADER /*, ...*/
};
enum HAZARD_FLAGS
{
    HAZARD_NONE = 0x0,
    HAZARD_DRAW_ARGUMENTS = 0x1,
    HAZARD_DESCRIPTORS = 0x2,
    HAZARD_DEPTH_STENCIL = 0x4,
    HAZARD_ACCELERATION_STRUCTURE = 0x8 /*, ...*/
};
constexpr HAZARD_FLAGS operator|(HAZARD_FLAGS a, HAZARD_FLAGS b)
{
    return static_cast<HAZARD_FLAGS>(static_cast<int>(a) | static_cast<int>(b));
}
enum SIGNAL
{
    SIGNAL_ATOMIC_SET,
    SIGNAL_ATOMIC_MAX,
    SIGNAL_ATOMIC_OR /*, ...*/
};
enum LOAD_OP
{
    LOAD_OP_CLEAR,
    LOAD_OP_LOAD,
    LOAD_OP_DONT_CARE // the pass draws over all of it anyway
};
enum STORE_OP
{
    STORE_OP_STORE,
    STORE_OP_DONT_CARE // nothing reads it after the pass
};
enum INDEX_TYPE
{
    INDEX_TYPE_UINT16,
    INDEX_TYPE_UINT32
};
#ifdef GPU_SURFACE_EXTENSION
enum PRESENT_MODE
{
    PRESENT_MODE_MAILBOX,  // no tearing, a waiting frame replaced by a newer one; FIFO where unsupported
    PRESENT_MODE_FIFO,     // vsync: every frame shown, in order
    PRESENT_MODE_IMMEDIATE // shown at once, may tear; MAILBOX, then FIFO, where unsupported
};
#endif // GPU_SURFACE_EXTENSION
#ifdef GPU_RAY_TRACING_EXTENSION
enum GEOMETRY_TYPE
{
    GEOMETRY_TYPE_TRIANGLES,
    GEOMETRY_TYPE_AABBS
};
enum MODE
{
    MODE_BUILD,
    MODE_UPDATE
};
enum TYPE
{
    TYPE_BOTTOM_LEVEL,
    TYPE_TOP_LEVEL
};
#endif // GPU_RAY_TRACING_EXTENSION

// View descriptor constants
constexpr uint8_t ALL_MIPS = 0xFF;
constexpr uint16_t ALL_LAYERS = 0xFFFF;

// Structs
struct Stencil
{
    OP test = OP_ALWAYS;
    OP failOp = OP_KEEP;
    OP passOp = OP_KEEP;
    OP depthFailOp = OP_KEEP;
    uint8_t reference = 0;
};

struct GpuDepthStencilDesc
{
    DEPTH_FLAGS depthMode = DEPTH_UNDEFINED;
    OP depthTest = OP_ALWAYS;
    float depthBias = 0.0f;
    float depthBiasSlopeFactor = 0.0f;
    float depthBiasClamp = 0.0f;
    bool stencilTest = false; // without it, the stencil is neither tested nor written
    uint8_t stencilReadMask = 0xff;
    uint8_t stencilWriteMask = 0xff;
    Stencil stencilFront;
    Stencil stencilBack;
};

struct GpuBlendDesc
{
    BLEND colorOp = BLEND_ADD;
    FACTOR srcColorFactor = FACTOR_ONE;
    FACTOR dstColorFactor = FACTOR_ZERO;
    BLEND alphaOp = BLEND_ADD;
    FACTOR srcAlphaFactor = FACTOR_ONE;
    FACTOR dstAlphaFactor = FACTOR_ZERO;
    uint8_t colorWriteMask = 0xf;
};

struct ColorTarget
{
    FORMAT format = FORMAT_NONE;
    uint8_t writeMask = 0xf;
};

struct GpuRasterDesc
{
    TOPOLOGY topology = TOPOLOGY_TRIANGLE_LIST;
    CULL cull = CULL_NONE;
    bool alphaToCoverage = false;
    bool supportDualSourceBlending = false;
    uint8_t sampleCount = 1;
    FORMAT depthFormat = FORMAT_NONE; // the depth target's, stencil and all
    Span<ColorTarget> colorTargets = {};
    GpuBlendDesc* blendState = nullptr; // how it always blends; without one, gpuSetBlendState decides
};

struct GpuTextureDesc
{
    TEXTURE type = TEXTURE_2D;
    uint3 dimensions;        // 1D: { w }   3D: { w, h, d }   the others: { w, h }
    uint32_t mipCount = 1;   // ALL_MIPS: down to 1 x 1 x 1
    uint32_t layerCount = 1; // an array's length, 6 for each cube of a TEXTURE_CUBE_ARRAY; the others: leave it
    uint32_t sampleCount = 1;
    FORMAT format = FORMAT_NONE;
    USAGE_FLAGS usage = USAGE_SAMPLED;
};

// What of a texture a shader sees. The default is all of it, as it is.
struct GpuViewDesc
{
    FORMAT format = FORMAT_NONE; // FORMAT_NONE: the texture's own. Or its _SRGB or _UNORM twin.
    uint8_t baseMip = 0;
    uint8_t mipCount = ALL_MIPS;
    uint16_t baseLayer = 0;
    uint16_t layerCount = ALL_LAYERS; // ALL_LAYERS: the rest; or as many as `type` has, 1 or a cube's 6
    TEXTURE type = TEXTURE_NONE;      // TEXTURE_NONE: the texture's own. Or, say, TEXTURE_2D for a cube's face.
};

// Part of one mip of a texture. The default is all of mip 0, in every layer.
struct GpuTextureRegion
{
    uint8_t mip = 0;
    uint16_t baseLayer = 0;
    uint16_t layerCount = ALL_LAYERS;
    uint3 offset = { 0, 0, 0 }; // in texels
    uint3 size = { 0, 0, 0 };   // in texels; 0 along an axis: the rest of the mip
};

// How a texture's texels lie in memory: row after row, then depth slice after slice, then layer after
// layer. The default is tightly packed.
struct GpuTextureLayout
{
    uint32_t rowPitch = 0;   // bytes from a row to the next (a row of blocks, if compressed); 0: packed
    uint32_t slicePitch = 0; // bytes from a slice or layer to the next, a multiple of the rows'; 0: packed
};

// One mip of one layer: of an array, a face of a cube, or a slice of a 3D texture.
struct GpuTextureSlice
{
    GpuTexture texture = nullptr;
    uint8_t mip = 0;
    uint16_t layer = 0;
};

struct GpuColorAttachment
{
    GpuTexture texture = nullptr; // with USAGE_COLOR_ATTACHMENT
    uint8_t mip = 0;
    uint16_t layer = 0; // or a cube's face, or a 3D texture's slice
    LOAD_OP loadOp = LOAD_OP_CLEAR;
    STORE_OP storeOp = STORE_OP_STORE;
    float4 clearColor = { 0, 0, 0, 1 }; // rounded for integer formats
    // Where the average of a multisampled texture's samples goes at the end of the pass (for an
    // integer format, one of them). The samples are kept too, unless storeOp says otherwise.
    GpuTextureSlice resolve = {};
};

struct GpuDepthAttachment
{
    GpuTexture texture = nullptr; // with USAGE_DEPTH_STENCIL_ATTACHMENT
    uint8_t mip = 0;
    uint16_t layer = 0;
    LOAD_OP loadOp = LOAD_OP_CLEAR; // the stencil's too, as is storeOp
    STORE_OP storeOp = STORE_OP_STORE;
    // 1 is far. For a reversed depth, tested with OP_GREATER, clear to 0: a float then keeps its
    // precision however far off a thing is.
    float clearDepth = 1.0f;
    uint8_t clearStencil = 0;
};

// What to draw to: all of the same size, counting the mip.
struct GpuRenderPassDesc
{
    GpuColorAttachment color[8] = {}; // the ones without a texture are unused
    GpuDepthAttachment depth = {};
};

// Where in the target clip space goes. In pixels, from the top left.
struct GpuViewport
{
    float2 offset = { 0, 0 };
    float2 size = { 0, 0 }; // 0 along an axis: the rest of the target
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

// The part of the target that can be drawn to. In pixels, from the top left; what lies outside the
// target doesn't matter. An empty one draws nothing.
struct GpuScissor
{
    uint2 offset = { 0, 0 };
    uint2 size = { UINT32_MAX, UINT32_MAX };
};

struct GpuIndirectDrawArgs
{
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t firstIndex;
    int32_t vertexOffset;
    uint32_t firstInstance;
};

enum QUEUE
{
    QUEUE_GRAPHICS, // everything
    QUEUE_COMPUTE,  // compute shaders, acceleration structures and copies
    QUEUE_TRANSFER  // copies
};
struct GpuDeviceDesc
{
    char name[256];
    uint32_t vendorID;
    uint64_t dedicatedMemory;
    bool discrete;
    bool cooperativeMatrix; // optional: shaders using cooperative matrices (CoopMat) need it
    float timestampPeriod;  // nanoseconds per step of gpuWriteTimestamp
};

struct GpuDeviceOptions
{
    // How many entries of a texture heap shaders can reach. Where descriptors aren't 32 bytes it is also
    // how many different views can exist at once, and costs memory. Capped at what the device can do.
    uint32_t textureHeapSize = 65536;
};

struct GpuTextureSizeAlign
{
    size_t size;
    size_t align;
};
struct GpuTextureDescriptor
{
    uint64_t data[4];
};

#ifdef GPU_RAY_TRACING_EXTENSION
struct GpuAccelerationStructureSizes
{
    size_t size;
    size_t updateScratchSize;
    size_t buildScratchSize;
};

struct GpuAccelerationStructureTrianglesDesc
{
    void* vertexDataGpu = nullptr;
    uint32_t vertexCount = 0;
    size_t vertexStride = 0;
    FORMAT vertexFormat = FORMAT_NONE;
    void* indexDataGpu = nullptr;
    INDEX_TYPE indexType = INDEX_TYPE_UINT32;
    void* transformDataGpu = nullptr; // optional
};

struct GpuAccelerationStructureAabbsDesc
{
    void* aabbDataGpu = nullptr;
    uint64_t stride = 0;
};

struct GpuAccelerationStructureInstanceDesc
{
    float3x4 transform = {};
    uint32_t instanceID : 24;
    uint32_t instanceMask : 8;
    uint32_t hitGroupIndex : 24;
    uint32_t flags : 8;
    void* blasAddress;
};

struct GpuAccelerationStructureBlasDesc
{
    GEOMETRY_TYPE type = GEOMETRY_TYPE_TRIANGLES;
    Span<GpuAccelerationStructureTrianglesDesc> triangles = {};
    Span<GpuAccelerationStructureAabbsDesc> aabbs = {};
};

struct GpuAccelerationStructureTlasDesc
{
    bool arrayOfPointers = false;
    void* instancesGpu = nullptr;
};

struct GpuAccelerationStructureBuildRange
{
    uint32_t primitiveCount = 0;
    uint32_t primitiveOffset = 0;
    uint32_t firstVertex = 0;
    int32_t transformOffset = 0;
};

struct GpuAccelerationStructureDesc
{
    TYPE type = TYPE_BOTTOM_LEVEL;
    GpuAccelerationStructureBlasDesc blasDesc = {};
    GpuAccelerationStructureTlasDesc tlasDesc = {};
    Span<GpuAccelerationStructureBuildRange> buildRanges = {};
};

#endif // GPU_RAY_TRACING_EXTENSION

#ifdef GPU_EXPOSE_INTERNAL
void* gpuVulkanInstance();
#ifdef GPU_SURFACE_EXTENSION
// width/height: the window's framebuffer size in pixels, for surfaces that don't
// know it themselves (on Wayland); ignored otherwise. 0 (the default) if unknown:
// the swapchain then has a default size.
GpuSurface gpuCreateSurface(void* vulkanSurface, uint32_t width = 0, uint32_t height = 0);
// When the window's size changes, or in every frame: the next gpuSwapchainImage has
// the new one. From any thread. (platform's pollEvents does this for its windows.)
void gpuSetSurfaceSize(GpuSurface surface, uint32_t width, uint32_t height);
void* gpuVulkanSurface(GpuSurface surface);
void gpuDestroySurface(GpuSurface surface);
#endif // GPU_SURFACE_EXTENSION
#endif // GPU_EXPOSE_INTERNAL

// Messages
//
// What fails returns nullptr or RESULT_FAILURE, and a message says why. The hook is given every message
// instead of stderr, from whichever thread it comes. It must not call the library. Null: stderr again.
typedef void (*GpuMessageHook)(const char* message);
void gpuSetMessageHook(GpuMessageHook hook);

// Instance
RESULT gpuCreateInstance();
void gpuDestroyInstance();

// Device enumeration
uint32_t gpuDeviceCount();
GpuDeviceDesc gpuDeviceDesc(uint32_t index);

// Device
GpuDevice gpuCreateDevice(uint32_t deviceIndex, GpuDeviceOptions options = {});
void gpuDestroyDevice(GpuDevice device);

// Memory
//
// The name is for messages, as about what was never freed, and for debuggers, which show it for the
// textures there. It is copied.
void* gpuMalloc(GpuDevice device, size_t bytes, MEMORY memory = MEMORY_DEFAULT, const char* name = nullptr);
void* gpuMalloc(GpuDevice device, size_t bytes, size_t align, MEMORY memory = MEMORY_DEFAULT, const char* name = nullptr);
void gpuFree(GpuDevice device, void* ptr);
void* gpuHostToDevicePointer(GpuDevice device, void* ptr);

// MEMORY_DEFAULT, MEMORY_GPU and MEMORY_READBACK each have a pool of a few large blocks. An allocation
// is a range of one, at a multiple of 256 bytes or more. A pool with no room makes another block, which
// takes the driver some time: gpuReserveMemory makes them up front, `bytes` in all, which stay. Other
// blocks go back to the driver when all in them is freed, but for a spare one. MEMORY_DESCRIPTOR has
// no pool. Freed memory isn't cleared, and is handed out again with what was in it.
struct GpuMemoryStats
{
    uint64_t reserved = 0;    // bytes in the pool's blocks
    uint64_t used = 0;        // bytes handed out, not counting the library's own few
    uint64_t peak = 0;        // the most handed out at once
    uint64_t allocations = 0; // ranges handed out
    uint64_t blocks = 0;
    uint64_t grown = 0;       // blocks made because the pool had no room
    uint64_t largestFree = 0; // the longest free range in any block
    uint64_t freeRanges = 0;
    // Bytes that the driver can still give this program, for more blocks. A guide, not a promise: other
    // programs take from them too, and so do the other MEMORYs that are in the same place, as
    // MEMORY_DEFAULT and MEMORY_GPU usually are.
    uint64_t available = 0;
};
void gpuReserveMemory(GpuDevice device, MEMORY memory, uint64_t bytes);
GpuMemoryStats gpuMemoryStats(GpuDevice device, MEMORY memory);

// Textures
//
// 1D, 2D, 3D, cubes and arrays all go through the same calls. gpuCreateTexture returns nullptr if the
// device can't create the texture; gpuTextureSupported tells beforehand.
bool gpuTextureSupported(GpuDevice device, GpuTextureDesc desc);
GpuTextureSizeAlign gpuTextureSizeAlign(GpuDevice device, GpuTextureDesc desc);
GpuTexture gpuCreateTexture(GpuDevice device, GpuTextureDesc desc, void* ptrGpu);
void gpuDestroyTexture(GpuTexture texture);

// What a heap entry holds. gpuSetHeapTexture (Texture.h) writes one, and returns its index typed.
// The RW one is of a single mip, baseMip. Cubes are written as 2D arrays, a layer for each face.
GpuTextureDescriptor gpuTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc);
GpuTextureDescriptor gpuRWTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc);

// A mip's size: half the one before along every axis, depth too, but never below 1.
uint3 gpuMipDimensions(uint3 dimensions, uint32_t mip);
uint32_t gpuMipCount(uint3 dimensions);
// How many bytes a region takes in memory, tightly packed.
size_t gpuTextureDataSize(GpuTextureDesc desc, GpuTextureRegion region = {});

// Pipelines
GpuPipeline gpuCreateComputePipeline(GpuDevice device, ByteSpan computeIR, const char* entry = "main", uint32_t requiredSubgroupSize = 0);
// One that only draws depth or stencil needs no pixel shader: give {}.
GpuPipeline gpuCreateGraphicsPipeline(GpuDevice device, ByteSpan vertexIR, ByteSpan pixelIR, GpuRasterDesc desc);
GpuPipeline gpuCreateGraphicsMeshletPipeline(GpuDevice device, ByteSpan meshletIR, ByteSpan pixelIR, GpuRasterDesc desc);
void gpuFreePipeline(GpuPipeline pipeline);

// State objects
GpuDepthStencilState gpuCreateDepthStencilState(GpuDepthStencilDesc desc);
GpuBlendState gpuCreateBlendState(GpuBlendDesc desc);
void gpuFreeDepthStencilState(GpuDepthStencilState state);
void gpuFreeBlendState(GpuBlendState state);

// Queue
//
// Threading contract: resource creation/destruction (malloc/free, textures,
// view descriptors, pipelines, semaphores, acceleration structures) and
// queue operations (submit, wait, present) are callable from any thread
// concurrently. Command recording is parallel across command buffers — each
// GpuCommandBuffer belongs to one thread at a time and recording into it
// takes no locks. Externally synchronized (one thread at a time): each
// individual command buffer, each swapchain, and instance/device
// creation/destruction. See docs/multithreading.md.

// The next best queue if the device has none of that kind.
GpuQueue gpuCreateQueue(GpuDevice device, QUEUE kind = QUEUE_GRAPHICS);
void gpuDestroyQueue(GpuQueue queue);
// Null if the driver is out of memory or the device is lost.
GpuCommandBuffer gpuStartCommandRecording(GpuQueue queue);
// RESULT_FAILURE if the driver is out of memory or the device is lost. The command
// buffers are gone all the same, and the semaphore won't get to `value`.
RESULT gpuSubmit(GpuQueue queue, Span<GpuCommandBuffer> commandBuffers, GpuSemaphore semaphore, uint64_t value);

// Semaphores
GpuSemaphore gpuCreateSemaphore(GpuDevice device, uint64_t initValue);
// RESULT_FAILURE if the timeout expires (or the device is lost) first.
RESULT gpuWaitSemaphore(GpuSemaphore sema, uint64_t value, uint64_t timeout = UINT64_MAX);
// The same for a queue: what is submitted to it from now on starts when the semaphore is that high,
// and sees everything written until then. RESULT_FAILURE if nothing submitted so far gets it there.
RESULT gpuWaitSemaphore(GpuQueue queue, GpuSemaphore sema, uint64_t value);

void gpuDestroySemaphore(GpuSemaphore sema);

// For a CPU profiler: `begin` and `end` are called around what can take a while (memory, textures,
// pipelines, acceleration structures, submitting, waiting and the swapchain), with a name that lives
// as long as the program. Null: nothing is called.
typedef void (*GpuProfileHook)(const char* name);
void gpuSetProfileHooks(GpuProfileHook begin, GpuProfileHook end);

// Commands
void gpuMemCpy(GpuCommandBuffer cb, void* destGpu, void* srcGpu, uint64_t size);
void gpuCopyToTexture(GpuCommandBuffer cb, void* srcGpu, GpuTexture texture, GpuTextureRegion region = {}, GpuTextureLayout layout = {});
void gpuCopyFromTexture(GpuCommandBuffer cb, void* destGpu, GpuTexture texture, GpuTextureRegion region = {}, GpuTextureLayout layout = {});
// Scales srcRegion to destRegion, in depth too for 3D. FILTER_LINEAR is nearest for formats that can't
// be filtered: integers and depth.
void gpuBlitTexture(GpuCommandBuffer cb, GpuTexture destTexture, GpuTexture srcTexture, GpuTextureRegion destRegion = {}, GpuTextureRegion srcRegion = {}, FILTER filter = FILTER_NEAREST);

void gpuSetActiveTextureHeapPtr(GpuCommandBuffer cb, void* ptrGpu);

void gpuBarrier(GpuCommandBuffer cb, STAGE before, STAGE after, HAZARD_FLAGS hazards = HAZARD_NONE);
// A gpuBarrier in two halves: the wait is for what was recorded before the signal, and not for what came
// in between. ptrGpu only tells signals apart: Vulkan can't wait for memory, so nothing is written there.
// A signal from another command buffer, submitted earlier to the same queue, is waited for as by gpuBarrier.
void gpuSignalAfter(GpuCommandBuffer cb, STAGE before, void* ptrGpu, uint64_t value, SIGNAL signal);
void gpuWaitBefore(GpuCommandBuffer cb, STAGE after, void* ptrGpu, uint64_t value, OP op, HAZARD_FLAGS hazards = HAZARD_NONE, uint64_t mask = ~0);

// Writes the time to *ptrGpu, a uint64_t, when everything before it has finished. It is there once the
// command buffer is done. Outside render passes, and not on a transfer queue.
void gpuWriteTimestamp(GpuCommandBuffer cb, void* ptrGpu);

// Names for parts of a frame, which can have others inside. If the GPU crashes, the message says which
// part it was in, on devices with VK_AMD_buffer_marker. For debuggers, as RenderDoc, set the
// NGAPI_MARKERS environment variable. gpuInsertMarker is only for them.
void gpuBeginMarker(GpuCommandBuffer cb, const char* name, float3 color = { 1.f, 1.f, 1.f });
void gpuEndMarker(GpuCommandBuffer cb);
void gpuInsertMarker(GpuCommandBuffer cb, const char* name, float3 color = { 1.f, 1.f, 1.f });

void gpuSetPipeline(GpuCommandBuffer cb, GpuPipeline pipeline);
// A command buffer starts without depth test, stencil or blending. Null goes back to that.
void gpuSetDepthStencilState(GpuCommandBuffer cb, GpuDepthStencilState state);
// For every colour target of pipelines created without a blendState, but those of an integer format,
// which can't blend. Needs VK_EXT_extended_dynamic_state3; without it they always draw opaque.
void gpuSetBlendState(GpuCommandBuffer cb, GpuBlendState state);

void gpuDispatch(GpuCommandBuffer cb, void* dataGpu, uint3 gridDimensions);
void gpuDispatchIndirect(GpuCommandBuffer cb, void* dataGpu, void* gridDimensionsGpu);

void gpuBeginRenderPass(GpuCommandBuffer cb, GpuRenderPassDesc desc);
void gpuEndRenderPass(GpuCommandBuffer cb);
// Inside a render pass, which starts with both as the whole target: {}.
void gpuSetViewport(GpuCommandBuffer cb, GpuViewport viewport);
void gpuSetScissor(GpuCommandBuffer cb, GpuScissor scissor);

void gpuDrawIndexedInstanced(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, uint32_t indexCount, uint32_t instanceCount, INDEX_TYPE indexType = INDEX_TYPE_UINT32);
void gpuDrawIndexedInstancedIndirect(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, void* argsGpu, INDEX_TYPE indexType = INDEX_TYPE_UINT32);
// As many draws as *drawCountGpu says (null: maxDrawCount), but never more than maxDrawCount.
void gpuDrawIndexedInstancedIndirectMulti(GpuCommandBuffer cb, void* dataVxGpu, uint32_t vxStride, void* dataPxGpu, uint32_t pxStride, void* indicesGpu, void* argsGpu, void* drawCountGpu, uint32_t maxDrawCount, INDEX_TYPE indexType = INDEX_TYPE_UINT32);

void gpuDrawMeshlets(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, uint3 dim);
void gpuDrawMeshletsIndirect(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, void* dimGpu);

#ifdef GPU_SURFACE_EXTENSION
Span<FORMAT> gpuSurfaceFormats(GpuDevice device, GpuSurface surface);

// images: the fewest images the swapchain should have, clamped to what the surface supports (it may
// have more); 0 for one more than the surface's minimum.
// Null if it can't be made.
GpuSwapchain gpuCreateSwapchain(GpuDevice device, GpuSurface surface, uint32_t images, PRESENT_MODE presentMode = PRESENT_MODE_MAILBOX);
void gpuDestroySwapchain(GpuSwapchain swapchain);

GpuTextureDesc gpuSwapchainDesc(GpuSwapchain swapchain);
// The next image to draw to, until gpuPresent, on the graphics queue. Null if there is none now, as while
// the window is minimized: leave out drawing to it, and ask again in the next frame. It may still be on
// screen: the next gpuSubmit there, from whichever thread, makes the GPU wait until it isn't.
GpuTexture gpuSwapchainImage(GpuSwapchain swapchain);

// Does nothing if there was no image.
void gpuPresent(GpuSwapchain swapchain, GpuSemaphore sema, uint64_t value);
#endif // GPU_SURFACE_EXTENSION

#ifdef GPU_RAY_TRACING_EXTENSION
GpuAccelerationStructureSizes gpuAccelerationStructureSizes(GpuDevice device, GpuAccelerationStructureDesc desc);
GpuAccelerationStructure gpuCreateAccelerationStructure(GpuDevice device, GpuAccelerationStructureDesc desc, void* ptrGpu, uint64_t size);
// The structures are built side by side, each in scratch memory of its own: scratchGpu needs the sum
// of their buildScratchSize (updateScratchSize for MODE_UPDATE).
void gpuBuildAccelerationStructures(GpuCommandBuffer cb, Span<GpuAccelerationStructure> as, void* scratchGpu, MODE mode);
void gpuDestroyAccelerationStructure(GpuAccelerationStructure as);

#endif // GPU_RAY_TRACING_EXTENSION

#endif // NO_GRAPHICS_API_IMPL_H