// The library made of Metal 4, for macOS 26 and Apple's GPUs. The calls and what they say are those of
// NoGraphicsAPI_Impl.cpp, which is made of Vulkan; so are the parts that have nothing to do with either.
//
// What differs:
// - Shaders are text in Metal's language, made by slangc (cmake/CompileShaders.cmake). Each takes two
//   pointers: buffer 0 is the heaps (NgapiHeaps in Texture.h), buffer 1 what push constants are to Vulkan.
// - Encoders. Copies, dispatches and builds go to one compute encoder for as long as nothing else is asked
//   for; each render pass is an encoder.
// - Blits are draws of the library's own, as Metal can't scale or convert.
// - Textures have no layouts, and all memory is there for every queue, so there is nothing to set up.

#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#define GPU_EXPOSE_INTERNAL
#include "NoGraphicsAPI.h"

#include "RangeAllocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if !__has_feature(objc_arc)
#error "NoGraphicsAPI_Metal.mm needs -fobjc-arc"
#endif

// The app's profiling hooks (gpuSetProfileHooks): a scope round the calls that can take a while.
static GpuProfileHook g_profileBegin = nullptr;
static GpuProfileHook g_profileEnd   = nullptr;
void gpuSetProfileHooks(GpuProfileHook begin, GpuProfileHook end)
{
    g_profileBegin = begin;
    g_profileEnd   = end;
}
namespace {
struct GpuProfileScope
{
    const char* name;
    explicit GpuProfileScope(const char* n) : name(n)
    {
        if (g_profileBegin) g_profileBegin(name);
    }
    ~GpuProfileScope()
    {
        if (g_profileEnd) g_profileEnd(name);
    }
};
}
#define NGAPI_PROFILE(name) GpuProfileScope ngapi_profile_scope_(name)

// What a view of a texture shows: a GpuViewDesc with its defaults filled in.
struct TextureViewKey
{
    TEXTURE type = TEXTURE_NONE;
    FORMAT format = FORMAT_NONE;
    uint32_t baseMip = 0;
    uint32_t mipCount = 0;
    uint32_t baseLayer = 0;
    uint32_t layerCount = 0;
    bool operator==(const TextureViewKey&) const = default;
};
struct TextureView
{
    TextureViewKey key;
    id<MTLTexture> view = nil;
};
struct MetalDevice;
struct GpuDevice_T
{
    MetalDevice* metalDevice = nullptr;
};
struct GpuTexture_T
{
    GpuTextureDesc desc = {};
    id<MTLTexture> texture = nil;
    GpuDevice device = nullptr;
    bool swapchain = false; // one of a swapchain's images, which only the graphics queue can use
    // The views shaders were given descriptors of, and those the library reads. They live as long as
    // the texture, as a heap may refer to them; asking again finds the same one.
    std::mutex viewsMutex;
    std::vector<TextureView> views;
};
struct GpuPipeline_T
{
    GpuDevice device = nullptr;
    id<MTLComputePipelineState> compute = nil;
    id<MTLRenderPipelineState> graphics = nil;
    MTLSize threads = { 1, 1, 1 }; // in a group, of a compute or mesh shader
    bool meshlets = false;
    MTLPrimitiveType primitive = MTLPrimitiveTypeTriangle;
    MTLCullMode cull = MTLCullModeNone;
    bool cullAll = false;
    uint32_t sampleCount = 1;
    // Where gpuSetBlendState decides how it blends, `graphics` can't draw yet: Metal then makes one
    // that can from it, quickly, for each way to blend. (Otherwise blendTargets is empty.)
    std::vector<ColorTarget> blendTargets;
    MTL4PipelineDescriptor* descriptor = nil;
    std::mutex blendedMutex;
    std::map<uint64_t, id<MTLRenderPipelineState>> blended;
};
struct GpuDepthStencilState_T
{
    GpuDepthStencilDesc desc;
};
struct GpuBlendState_T
{
    GpuBlendDesc desc;
};
// A buffer over the whole of a heap of its own: a pool's block, or a texture heap. A pointer into it is at
// offset (pointer - address) in both, and textures go into the heap where the buffer has their memory.
struct MemoryPool;
struct Allocation
{
    id<MTLBuffer> buffer = nil;
    id<MTLHeap> heap = nil;
    uint64_t size = 0;
    uint64_t address = 0;
    void* ptr = nullptr;
    bool descriptors = false;
    MemoryPool* pool = nullptr; // whose block it is, if it is one: what's in it is handed out by range
};
struct NamedBytes
{
    uint64_t bytes = 0;
    std::string name; // gpuMalloc's, if it was given one
};
struct NamedMemory
{
    const char* memory = ""; // its MEMORY
    NamedBytes range;
};
// gpuMalloc's pools: a few large blocks of each kind of memory, made up front (gpuReserveMemory) or when the
// pool runs out. An allocation is a range of one. A block that nothing is left in goes back to the system
// (poolFree), so only what holds the pool's mutex may point to one.
struct MemoryBlock
{
    Allocation alloc;
    RangeAllocator ranges;               // of GPU addresses, so that it is those it aligns
    std::map<uint64_t, NamedBytes> live; // by address
};
struct MemoryPool
{
    std::mutex mutex;
    std::vector<std::unique_ptr<MemoryBlock>> blocks;
    MTLStorageMode storage = MTLStorageModeShared;
    uint64_t blockSize = 0;
    uint64_t keep = 0; // gpuReserveMemory's bytes, which stay
    const char* name = "";
    GpuMemoryStats stats = {};

    auto blockAt(uint64_t start)
    {
        return std::find_if(blocks.begin(), blocks.end(), [&](const auto& block)
                            { return block->alloc.address == start; });
    }
};

// What a command buffer needs, used again once the GPU is done with it.
static constexpr uint32_t timestampsPerHeap = 64;
struct CommandPool
{
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> commandBuffer = nil;
    id<MTL4ArgumentTable> arguments = nil;
    // Memory for what the library tells shaders, handed out from the front.
    struct Chunk
    {
        uint8_t* ptr = nullptr;
        uint64_t address = 0;
        size_t size = 0;
    };
    std::vector<Chunk> chunks;
    size_t chunk = 0; // the one that is being filled
    size_t used = 0;  // of it
    std::vector<id<MTL4CounterHeap>> timestamps;          // gpuWriteTimestamp's, with timestampsPerHeap in each
    std::vector<std::shared_ptr<const NamedBytes>> heaps; // the texture heaps it uses: see isHeapInUse
};

struct GpuSemaphore_T
{
    id<MTLSharedEvent> event = nil;
    GpuDevice device = nullptr;
    uint64_t submitted = 0; // what everything submitted so far gets it to; guarded by submitMutex
};
struct DeviceQueue
{
    id<MTL4CommandQueue> queue = nil;
    std::vector<CommandPool> freePools; // guarded by poolFreeListMutex

    // The rest is guarded by submitMutex. `progress` goes up by one with each submission, to know when what it
    // used is free again.
    id<MTLSharedEvent> progress = nil;
    uint64_t submitted = 0;
    struct InUse
    {
        uint64_t until; // progress
        CommandPool pool;
    };
    std::deque<InUse> inUse;
    struct Wait
    {
        id<MTLSharedEvent> event;
        uint64_t value;
    };
    std::vector<Wait> waits; // gpuWaitSemaphore's, for the next submission
};
struct GpuQueue_T
{
    DeviceQueue* queue;
    GpuDevice device;
    QUEUE kind;
};

// Metal's stages. Those that an encoder has are the only ones it can wait for within itself.
static constexpr MTLStages computeStages = MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;
static constexpr MTLStages shaderStages = MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment | MTLStageDispatch;
static constexpr MTLStages everyStage = shaderStages | MTLStageTile | computeStages;
static constexpr MTLStages stageList[] = { MTLStageVertex, MTLStageObject, MTLStageMesh, MTLStageTile, MTLStageFragment,
                                           MTLStageDispatch, MTLStageBlit, MTLStageAccelerationStructure };

struct GpuCommandBuffer_T
{
    id<MTL4CommandBuffer> commandBuffer = nil;
    GpuDevice device = nullptr;
    DeviceQueue* queue = nullptr;
    QUEUE kind = QUEUE_GRAPHICS;
    CommandPool pool;

    // The open encoder, if any. A render pass's stays open after it until something else is recorded, as only an
    // open one can have a barrier.
    id<MTL4ComputeCommandEncoder> compute = nil;
    id<MTL4RenderCommandEncoder> render = nil;
    uint2 targetSize = { 0, 0 }; // the render pass's; zero outside one
    bool hasDepth = false;       // the render pass's target
    bool hasStencil = false;
    struct Resolve
    {
        GpuTextureSlice from;
        GpuTextureSlice to;
    };
    std::vector<Resolve> resolves; // for after the render pass: those that Metal can't do in it

    GpuPipeline computePipeline = nullptr;
    GpuPipeline graphicsPipeline = nullptr;
    std::optional<GpuBlendDesc> blend; // gpuSetBlendState's
    GpuDepthStencilDesc depthStencil;
    bool stateChanged = true; // since the last draw in the encoder
    uint64_t heaps = 0;       // the address of an NgapiHeaps

    // By stageList: what such work would wait for, where there was none since the barrier. What waits for that stage
    // has to wait for those instead.
    std::array<MTLStages, std::size(stageList)> passedOn = {};
    struct Signal
    {
        MTLStages before;
        void* ptrGpu;
        uint64_t value;
        SIGNAL signal;
    };
    std::vector<Signal> signals;
    std::vector<void*> timestamps; // where gpuWriteTimestamp's go
    std::vector<NSString*> markers; // those that are open
};
#ifdef GPU_SURFACE_EXTENSION
struct GpuSurface_T
{
    CAMetalLayer* layer = nil;
    std::vector<FORMAT> formats;
    // The window's size in pixels. 0: unknown.
    std::atomic<uint64_t> size = 0; // width | height << 32
};
struct GpuSwapchain_T
{
    GpuDevice device = nullptr;
    GpuSurface surface = nullptr;
    GpuTextureDesc desc = {};
    id<CAMetalDrawable> drawable = nil; // the one gpuSwapchainImage returned, until gpuPresent
    // One for each texture the layer has shown so far at this size. It has up to three, and uses them in turn.
    std::vector<GpuTexture> images;
    bool saidWhy = false; // there is no image; again after the next one
};
#endif // GPU_SURFACE_EXTENSION
#ifdef GPU_RAY_TRACING_EXTENSION
struct GpuAccelerationStructure_T
{
    GpuDevice device = nullptr;
    id<MTLAccelerationStructure> structure = nil;
    MTL4AccelerationStructureDescriptor* descriptor = nil;
    uint64_t address = 0; // where the app has it
    GpuAccelerationStructureSizes sizes = {};
    // A top level's instances
    uint64_t instances = 0;
    uint32_t instanceCount = 0;
    bool arrayOfPointers = false;
};
#endif // GPU_RAY_TRACING_EXTENSION

static std::atomic<GpuMessageHook> g_messageHook = nullptr;

void gpuSetMessageHook(GpuMessageHook hook)
{
    g_messageHook = hook;
}

// Something the caller got wrong, that the device can't do, or that failed.
static void report(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    va_list again;
    va_copy(again, args);
    std::string message(std::max(std::vsnprintf(nullptr, 0, format, args), 0), '\0');
    std::vsnprintf(message.data(), message.size() + 1, format, again);
    va_end(again);
    va_end(args);

    if (const GpuMessageHook hook = g_messageHook)
    {
        hook(message.c_str());
    }
    else
    {
        std::fprintf(stderr, "NoGraphicsAPI: %s\n", message.c_str());
    }
}

// Whether an environment variable turns something on: it is set, and not to 0 or to nothing.
static bool isOn(const char* variable)
{
    const char* value = std::getenv(variable);
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// Memory's name in a message: gpuMalloc's, or none.
static std::string forName(const char* name)
{
    return name != nullptr && name[0] != '\0' ? " for \"" + std::string(name) + "\"" : "";
}

// The name of what the library allocates for itself.
static constexpr const char* librarysOwn = "NoGraphicsAPI";
static bool isLibrarys(const std::string& name)
{
    return name == librarysOwn;
}

struct FormatInfo
{
    FORMAT format;
    const char* name;
    MTLPixelFormat pixelFormat; // Invalid: Metal has no textures of it
    uint32_t blockBytes;       // a texel's bytes or, compressed, a block's
    uint32_t blockSize = 1;    // a block's width and height in texels
    FORMAT twin = FORMAT_NONE; // the same, but for being UNORM or sRGB
};

// By FORMAT.
static constexpr FormatInfo formatInfos[] = {
    { FORMAT_NONE, "NONE", MTLPixelFormatInvalid, 0 },
    { FORMAT_RGBA8_UNORM, "RGBA8_UNORM", MTLPixelFormatRGBA8Unorm, 4, 1, FORMAT_RGBA8_SRGB },
    { FORMAT_BGRA8_SRGB, "BGRA8_SRGB", MTLPixelFormatBGRA8Unorm_sRGB, 4, 1, FORMAT_BGRA8_UNORM },
    { FORMAT_D32_FLOAT, "D32_FLOAT", MTLPixelFormatDepth32Float, 4 },
    { FORMAT_RG11B10_FLOAT, "RG11B10_FLOAT", MTLPixelFormatRG11B10Float, 4 },
    { FORMAT_RGB10_A2_UNORM, "RGB10_A2_UNORM", MTLPixelFormatRGB10A2Unorm, 4 },
    { FORMAT_RGB32_FLOAT, "RGB32_FLOAT", MTLPixelFormatInvalid, 12 },
    { FORMAT_RG32_FLOAT, "RG32_FLOAT", MTLPixelFormatRG32Float, 8 },
    { FORMAT_RGBA32_FLOAT, "RGBA32_FLOAT", MTLPixelFormatRGBA32Float, 16 },
    { FORMAT_RGBA16_FLOAT, "RGBA16_FLOAT", MTLPixelFormatRGBA16Float, 8 },
    { FORMAT_R8_UNORM, "R8_UNORM", MTLPixelFormatR8Unorm, 1 },
    { FORMAT_BGRA8_UNORM, "BGRA8_UNORM", MTLPixelFormatBGRA8Unorm, 4, 1, FORMAT_BGRA8_SRGB },
    { FORMAT_RG8_UNORM, "RG8_UNORM", MTLPixelFormatRG8Unorm, 2 },
    { FORMAT_RGBA8_SRGB, "RGBA8_SRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4, 1, FORMAT_RGBA8_UNORM },
    { FORMAT_R8_UINT, "R8_UINT", MTLPixelFormatR8Uint, 1 },
    { FORMAT_RGBA8_UINT, "RGBA8_UINT", MTLPixelFormatRGBA8Uint, 4 },
    { FORMAT_R16_UNORM, "R16_UNORM", MTLPixelFormatR16Unorm, 2 },
    { FORMAT_R16_FLOAT, "R16_FLOAT", MTLPixelFormatR16Float, 2 },
    { FORMAT_RG16_FLOAT, "RG16_FLOAT", MTLPixelFormatRG16Float, 4 },
    { FORMAT_R16_UINT, "R16_UINT", MTLPixelFormatR16Uint, 2 },
    { FORMAT_RG16_UINT, "RG16_UINT", MTLPixelFormatRG16Uint, 4 },
    { FORMAT_RGBA16_UINT, "RGBA16_UINT", MTLPixelFormatRGBA16Uint, 8 },
    { FORMAT_R32_FLOAT, "R32_FLOAT", MTLPixelFormatR32Float, 4 },
    { FORMAT_R32_UINT, "R32_UINT", MTLPixelFormatR32Uint, 4 },
    { FORMAT_R32_SINT, "R32_SINT", MTLPixelFormatR32Sint, 4 },
    { FORMAT_RG32_UINT, "RG32_UINT", MTLPixelFormatRG32Uint, 8 },
    { FORMAT_RGBA32_UINT, "RGBA32_UINT", MTLPixelFormatRGBA32Uint, 16 },
    { FORMAT_D16_UNORM, "D16_UNORM", MTLPixelFormatDepth16Unorm, 2 },
    { FORMAT_BC1_UNORM, "BC1_UNORM", MTLPixelFormatBC1_RGBA, 8, 4, FORMAT_BC1_SRGB },
    { FORMAT_BC1_SRGB, "BC1_SRGB", MTLPixelFormatBC1_RGBA_sRGB, 8, 4, FORMAT_BC1_UNORM },
    { FORMAT_BC3_UNORM, "BC3_UNORM", MTLPixelFormatBC3_RGBA, 16, 4, FORMAT_BC3_SRGB },
    { FORMAT_BC3_SRGB, "BC3_SRGB", MTLPixelFormatBC3_RGBA_sRGB, 16, 4, FORMAT_BC3_UNORM },
    { FORMAT_BC4_UNORM, "BC4_UNORM", MTLPixelFormatBC4_RUnorm, 8, 4 },
    { FORMAT_BC5_UNORM, "BC5_UNORM", MTLPixelFormatBC5_RGUnorm, 16, 4 },
    { FORMAT_BC6H_UFLOAT, "BC6H_UFLOAT", MTLPixelFormatBC6H_RGBUfloat, 16, 4 },
    { FORMAT_BC7_UNORM, "BC7_UNORM", MTLPixelFormatBC7_RGBAUnorm, 16, 4, FORMAT_BC7_SRGB },
    { FORMAT_BC7_SRGB, "BC7_SRGB", MTLPixelFormatBC7_RGBAUnorm_sRGB, 16, 4, FORMAT_BC7_UNORM },
    { FORMAT_D32_FLOAT_S8_UINT, "D32_FLOAT_S8_UINT", MTLPixelFormatDepth32Float_Stencil8, 4 }, // the depth's bytes: copies take only that
};
static_assert(
    []
    {
        for (size_t i = 0; i < std::size(formatInfos); i++)
        {
            const FormatInfo& info = formatInfos[i];
            if (info.format != static_cast<FORMAT>(i) || (info.twin != FORMAT_NONE && formatInfos[info.twin].twin != info.format))
            {
                return false;
            }
        }
        return std::size(formatInfos) == FORMAT_D32_FLOAT_S8_UINT + 1;
    }(),
    "formatInfos has one row for each FORMAT, in its order, and twins name each other");

static const FormatInfo& formatInfo(FORMAT format)
{
    return formatInfos[static_cast<size_t>(format) < std::size(formatInfos) ? format : FORMAT_NONE];
}

static bool hasStencil(FORMAT format)
{
    return format == FORMAT_D32_FLOAT_S8_UINT;
}

static bool isSignedInteger(FORMAT format)
{
    return format == FORMAT_R32_SINT;
}

static bool isUnsignedInteger(FORMAT format)
{
    switch (format)
    {
    case FORMAT_R8_UINT:
    case FORMAT_RGBA8_UINT:
    case FORMAT_R16_UINT:
    case FORMAT_RG16_UINT:
    case FORMAT_RGBA16_UINT:
    case FORMAT_R32_UINT:
    case FORMAT_RG32_UINT:
    case FORMAT_RGBA32_UINT:
        return true;
    default:
        return false;
    }
}

uint3 gpuMipDimensions(uint3 dimensions, uint32_t mip)
{
    const auto half = [mip](uint32_t size)
    {
        return mip < 32 ? std::max(size >> mip, 1u) : 1u;
    };
    return { half(dimensions.x), half(dimensions.y), half(dimensions.z) };
}

uint32_t gpuMipCount(uint3 dimensions)
{
    return std::bit_width(std::max({ dimensions.x, dimensions.y, dimensions.z, 1u }));
}

// By TEXTURE.
static const char* const textureTypeNames[] = { "1D", "2D", "3D", "cube", "2D array", "cube array", "1D array", "typeless" };

static bool isCube(TEXTURE type)
{
    return type == TEXTURE_CUBE || type == TEXTURE_CUBE_ARRAY;
}

static bool isArray(TEXTURE type)
{
    return type == TEXTURE_1D_ARRAY || type == TEXTURE_2D_ARRAY || type == TEXTURE_CUBE_ARRAY;
}

// The desc with what it may leave out filled in: axes the type doesn't have,
// ALL_MIPS, a cube's six layers.
static GpuTextureDesc completeTextureDesc(GpuTextureDesc desc)
{
    desc.dimensions = gpuMipDimensions(desc.dimensions, 0);
    desc.mipCount = desc.mipCount == ALL_MIPS ? gpuMipCount(desc.dimensions) : std::max(desc.mipCount, 1u);
    desc.layerCount = desc.type == TEXTURE_CUBE && desc.layerCount <= 1 ? 6 : std::max(desc.layerCount, 1u);
    desc.sampleCount = std::max(desc.sampleCount, 1u);
    return desc;
}

// The region of a (completed) texture with its defaults filled in; false when
// it isn't inside the texture.
static bool completeRegion(const GpuTextureDesc& desc, GpuTextureRegion* region)
{
    if (region->mip >= desc.mipCount || region->baseLayer >= desc.layerCount)
    {
        return false;
    }
    if (region->layerCount == ALL_LAYERS)
    {
        region->layerCount = static_cast<uint16_t>(desc.layerCount - region->baseLayer);
    }
    const uint3 mip = gpuMipDimensions(desc.dimensions, region->mip);
    const auto axis = [](uint32_t offset, uint32_t* size, uint32_t whole)
    {
        if (offset >= whole)
        {
            return false;
        }
        *size = *size == 0 ? whole - offset : *size;
        return *size <= whole - offset;
    };
    return region->layerCount > 0 && region->layerCount <= desc.layerCount - region->baseLayer &&
           axis(region->offset.x, &region->size.x, mip.x) &&
           axis(region->offset.y, &region->size.y, mip.y) &&
           axis(region->offset.z, &region->size.z, mip.z);
}

// How many blocks (texels, when not compressed) cover this many texels.
static uint32_t blockCount(uint32_t texels, const FormatInfo& format)
{
    return (texels + format.blockSize - 1) / format.blockSize;
}

size_t gpuTextureDataSize(GpuTextureDesc desc, GpuTextureRegion region)
{
    desc = completeTextureDesc(desc);
    if (!completeRegion(desc, &region))
    {
        return 0;
    }
    const FormatInfo& format = formatInfo(desc.format);
    return static_cast<size_t>(format.blockBytes) * blockCount(region.size.x, format) * blockCount(region.size.y, format) *
           region.size.z * region.layerCount;
}

static bool isDepth(FORMAT format)
{
    return format == FORMAT_D32_FLOAT || format == FORMAT_D16_UNORM || format == FORMAT_D32_FLOAT_S8_UINT;
}

static bool isInteger(FORMAT format)
{
    return isSignedInteger(format) || isUnsignedInteger(format);
}

static bool isCompressed(FORMAT format)
{
    return formatInfo(format).blockSize > 1;
}

static bool is1D(TEXTURE type)
{
    return type == TEXTURE_1D || type == TEXTURE_1D_ARRAY;
}

// 1D textures are 2D ones with a height of 1: Metal's own can't have mips or be drawn to. Shaders
// have them as such too (Texture.h).
static MTLTextureType textureType(TEXTURE type, uint32_t sampleCount)
{
    switch (type)
    {
    case TEXTURE_3D:
        return MTLTextureType3D;
    case TEXTURE_CUBE:
        return MTLTextureTypeCube;
    case TEXTURE_CUBE_ARRAY:
        return MTLTextureTypeCubeArray;
    case TEXTURE_1D_ARRAY:
    case TEXTURE_2D_ARRAY:
        return sampleCount > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
    default:
        return sampleCount > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    }
}

// What a format can be used for.
enum FORMAT_FEATURES
{
    FEATURE_READ = 1,
    FEATURE_FILTER = 2,
    FEATURE_WRITE = 4,
    FEATURE_DRAW = 8,
    FEATURE_BLEND = 16,
    FEATURE_DEPTH = 32
};

static id<MTLDevice> asDevice(const MetalDevice* metalDevice);

static uint32_t formatFeatures(const MetalDevice* metalDevice, FORMAT format)
{
    const FormatInfo& info = formatInfo(format);
    if (info.pixelFormat == MTLPixelFormatInvalid)
    {
        return 0;
    }
    if (isDepth(format))
    {
        return FEATURE_READ | FEATURE_DEPTH;
    }
    if (isCompressed(format))
    {
        return asDevice(metalDevice).supportsBCTextureCompression ? FEATURE_READ | FEATURE_FILTER : 0;
    }
    if (isInteger(format))
    {
        return FEATURE_READ | FEATURE_WRITE | FEATURE_DRAW;
    }
    const bool float32 = format == FORMAT_R32_FLOAT || format == FORMAT_RG32_FLOAT || format == FORMAT_RGBA32_FLOAT;
    return FEATURE_READ | FEATURE_WRITE | FEATURE_DRAW | FEATURE_BLEND |
           (!float32 || asDevice(metalDevice).supports32BitFloatFiltering ? FEATURE_FILTER : 0);
}

// Kept apart from the device, as the GPU's news can come after that is gone.
struct Loss
{
    std::atomic<bool> lost = false;
    std::mutex mutex;
    std::string why;
};

struct MetalDevice
{
    id<MTLDevice> device = nil;
    id<MTL4Compiler> compiler = nil;
    bool fullBarriers = false;

    std::shared_ptr<Loss> loss = std::make_shared<Loss>();
    std::atomic<bool> saidLost = false;

    // All blocks of memory, which every queue can use all of.
    std::mutex residencyMutex;
    id<MTLResidencySet> residency = nil;

    // For submitting, and what goes with it.
    std::mutex submitMutex;
    std::mutex poolFreeListMutex;
    DeviceQueue queues[3]; // by QUEUE

    std::shared_mutex allocationsMutex;
    std::map<uint64_t, Allocation> allocationsByAddress;
    std::map<uintptr_t, Allocation> allocationsByPtr;
    std::map<uint64_t, std::shared_ptr<const NamedBytes>> liveDescriptors; // by their buffer's address
    MemoryPool pools[3];                                                   // by MEMORY, without MEMORY_DESCRIPTOR

    // The samplers that shaders declare, by slot. The first is for a slot of 0.
    static constexpr uint32_t samplerCount = 1024;
    std::mutex samplerMutex;
    std::vector<id<MTLSamplerState>> samplers;
    std::map<uint64_t, uint32_t> samplerSlots; // by their packed state
    MTLResourceID* samplerHeap = nullptr;
    uint64_t samplerHeapAddress = 0;
    uint64_t noTextureHeap = 0; // the address of an NgapiHeaps with only the samplers

    std::mutex depthStencilMutex;
    std::map<uint64_t, id<MTLDepthStencilState>> depthStencilStates;

    // The last few shader files, as an app often makes a pipeline of each entry point in one.
    struct Library
    {
        std::string source;
        std::once_flag once;
        id<MTLLibrary> library = nil;
        std::string problem;
    };
    std::mutex librariesMutex;
    std::deque<std::shared_ptr<Library>> libraries;

    // The library's own shaders, and the pipelines of them.
    std::once_flag ownLibraryOnce;
    id<MTLLibrary> ownLibrary = nil;
    std::mutex ownPipelinesMutex;
    std::map<std::string, id<MTLRenderPipelineState>> ownDraws;
    id<MTLComputePipelineState> convertInstances = nil;

    MetalDevice()
    {
        MemoryPool& def = pools[MEMORY_DEFAULT];
        def.name = "MEMORY_DEFAULT";
        def.blockSize = 64ull << 20;
        MemoryPool& gpu = pools[MEMORY_GPU];
        gpu.name = "MEMORY_GPU";
        gpu.storage = MTLStorageModePrivate;
        gpu.blockSize = 256ull << 20;
        MemoryPool& readback = pools[MEMORY_READBACK];
        readback.name = "MEMORY_READBACK";
        readback.blockSize = 16ull << 20;
    }

    // The buffer a GPU address is in (the last one starting at or before it), or none.
    Allocation findAllocation(uint64_t address)
    {
        std::shared_lock lock(allocationsMutex);
        auto it = allocationsByAddress.upper_bound(address);
        if (it == allocationsByAddress.begin())
        {
            return {};
        }
        --it;
        return address < it->second.address + it->second.size ? it->second : Allocation{};
    }
    Allocation findAllocation(const void* ptrGpu)
    {
        return findAllocation(reinterpret_cast<uint64_t>(ptrGpu));
    }

    // The same by the CPU's address.
    Allocation findHostAllocation(const void* ptr)
    {
        std::shared_lock lock(allocationsMutex);
        const auto key = reinterpret_cast<uintptr_t>(ptr);
        auto it = allocationsByPtr.upper_bound(key);
        if (ptr == nullptr || it == allocationsByPtr.begin())
        {
            return {};
        }
        --it;
        return key < reinterpret_cast<uintptr_t>(it->second.ptr) + it->second.size ? it->second : Allocation{};
    }

    // How many bytes there are from a GPU address to the end of its buffer.
    uint64_t room(const void* ptrGpu)
    {
        std::shared_lock lock(allocationsMutex);
        const auto address = reinterpret_cast<uint64_t>(ptrGpu);
        auto it = allocationsByAddress.upper_bound(address);
        if (it == allocationsByAddress.begin())
        {
            return 0;
        }
        --it;
        const uint64_t end = it->second.address + it->second.size;
        return address < end ? end - address : 0;
    }

    // The same, to the end of what gpuMalloc handed out.
    uint64_t roomInRange(const void* ptrGpu)
    {
        const auto address = reinterpret_cast<uint64_t>(ptrGpu);
        const Allocation alloc = findAllocation(address);
        if (alloc.pool == nullptr)
        {
            return room(ptrGpu);
        }
        std::scoped_lock lock(alloc.pool->mutex);
        const auto block = alloc.pool->blockAt(alloc.address);
        if (block == alloc.pool->blocks.end())
        {
            return 0;
        }
        const auto& live = (*block)->live;
        auto after = live.upper_bound(address);
        if (after == live.begin())
        {
            return 0;
        }
        --after;
        const uint64_t end = after->first + after->second.bytes;
        return address < end ? end - address : 0;
    }

    void freeAllocation(const Allocation& alloc)
    {
        {
            std::unique_lock lock(allocationsMutex);
            liveDescriptors.erase(alloc.address);
            allocationsByAddress.erase(alloc.address);
            if (alloc.ptr != nullptr)
            {
                allocationsByPtr.erase(reinterpret_cast<uintptr_t>(alloc.ptr));
            }
        }
        std::lock_guard lock(residencyMutex);
        [residency removeAllocation:alloc.heap];
        [residency commit];
    }

    // What the system recommends to stay within. Past it, work can fail.
    uint64_t available() const
    {
        const uint64_t most = device.recommendedMaxWorkingSetSize;
        return most - std::min<uint64_t>(most, device.currentAllocatedSize);
    }

    // Memory of its own; none if there isn't that much. `shift` (when asked for) is how far past its start the first
    // byte at `alignment` is; the buffer is that much longer.
    Allocation createAllocation(uint64_t size, MTLStorageMode storage, uint64_t alignment, uint64_t* shift = nullptr, MemoryPool* pool = nullptr)
    {
        // Compared before they are added, which could wrap around.
        const uint64_t most = std::min<uint64_t>(device.maxBufferLength, available());
        if (size > most || alignment > most - size + 1)
        {
            return {};
        }
        @autoreleasepool
        {
            const uint64_t pages = (size + (alignment > 1 ? alignment - 1 : 0) + 0x3fff) & ~0x3fffull;
            Allocation alloc = { .size = pages, .descriptors = pool == nullptr, .pool = pool };
            MTLHeapDescriptor* descriptor = [MTLHeapDescriptor new];
            descriptor.type = MTLHeapTypePlacement;
            descriptor.storageMode = storage;
            descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            descriptor.size = pages;
            alloc.heap = [device newHeapWithDescriptor:descriptor];
            alloc.buffer = [alloc.heap newBufferWithLength:pages
                                                   options:(static_cast<MTLResourceOptions>(storage) << MTLResourceStorageModeShift) | MTLResourceHazardTrackingModeUntracked
                                                    offset:0];
            if (alloc.buffer == nil)
            {
                return {};
            }
            alloc.address = alloc.buffer.gpuAddress;
            alloc.ptr = storage == MTLStorageModeShared ? alloc.buffer.contents : nullptr;
            if (shift != nullptr)
            {
                *shift = alignment > 1 ? (alignment - (alloc.address % alignment)) % alignment : 0;
            }
            {
                std::lock_guard lock(residencyMutex);
                [residency addAllocation:alloc.heap];
                [residency commit];
            }
            std::unique_lock lock(allocationsMutex);
            allocationsByAddress[alloc.address] = alloc;
            if (alloc.ptr != nullptr)
            {
                allocationsByPtr[reinterpret_cast<uintptr_t>(alloc.ptr)] = alloc;
            }
            return alloc;
        }
    }

    // A range of `bytes` at `align` from a pool: its block, and its GPU address. A new block when none has
    // room (`grown`), as large as the request if that is larger than the pool's blocks.
    bool poolAllocate(MemoryPool& pool, uint64_t bytes, uint64_t align, const char* name, Allocation* out, uint64_t* address)
    {
        constexpr uint64_t grain = 256;
        const uint64_t most = device.maxBufferLength & ~((1ull << 20) - 1);
        if (bytes > most || align > most)
        {
            report("%s: no %llu MB aligned to %llu bytes%s: the device allows %llu MB at once", pool.name, static_cast<unsigned long long>(bytes >> 20),
                   static_cast<unsigned long long>(align), forName(name).c_str(), static_cast<unsigned long long>(most >> 20));
            return false;
        }
        align = std::max(align, grain);
        bytes = (std::max<uint64_t>(bytes, 1) + grain - 1) & ~(grain - 1);
        const uint64_t blockBytes = std::clamp<uint64_t>((bytes + align + (1ull << 20) - 1) & ~((1ull << 20) - 1), pool.blockSize, most);
        while (true)
        {
            {
                std::scoped_lock lock(pool.mutex);
                for (auto& block : pool.blocks)
                {
                    if (block->ranges.largestFree() < bytes)
                    {
                        continue;
                    }
                    const uint64_t at = block->ranges.allocate(bytes, align);
                    if (at != RangeAllocator::kNone)
                    {
                        return poolTake(pool, *block, at, bytes, name, out, address);
                    }
                }
                if (MemoryBlock* block = addBlock(pool, blockBytes); block != nullptr)
                {
                    pool.stats.grown++;
                    const uint64_t at = block->ranges.allocate(bytes, align);
                    return at != RangeAllocator::kNone && poolTake(pool, *block, at, bytes, name, out, address);
                }
            }
            if (!freeSpares())
            {
                std::scoped_lock lock(pool.mutex);
                reportNoMemory(pool, blockBytes, name);
                return false;
            }
        }
    }

    bool poolTake(MemoryPool& pool, MemoryBlock& block, uint64_t at, uint64_t bytes, const char* name, Allocation* out, uint64_t* address)
    {
        const std::string& named = (block.live[at] = { bytes, name != nullptr ? name : "" }).name;
        if (!isLibrarys(named))
        {
            pool.stats.used += bytes;
            pool.stats.peak = std::max(pool.stats.peak, pool.stats.used);
            pool.stats.allocations++;
        }
        *out = block.alloc;
        *address = at;
        return true;
    }

    // (The pool's mutex held.)
    static void reportNoMemory(const MemoryPool& pool, uint64_t bytes, const char* name = nullptr)
    {
        report("%s: there is no memory left for another %llu MB (%llu MB in %zu blocks)%s", pool.name,
               static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(pool.stats.reserved >> 20), pool.blocks.size(), forName(name).c_str());
    }

    // A block of `bytes` in the pool (its mutex held), or null if there is no memory for it.
    MemoryBlock* addBlock(MemoryPool& pool, uint64_t bytes)
    {
        NGAPI_PROFILE("gpu.pool_block");
        auto block = std::make_unique<MemoryBlock>();
        block->alloc = createAllocation(bytes, pool.storage, 1, nullptr, &pool);
        if (block->alloc.buffer == nil)
        {
            return nullptr;
        }
        bytes = block->alloc.size;
        block->ranges = RangeAllocator(block->alloc.address + bytes);
        block->ranges.allocate(block->alloc.address, 1); // what is before it isn't the block's
        pool.stats.reserved += bytes;
        pool.stats.blocks++;
        pool.blocks.push_back(std::move(block));
        return pool.blocks.back().get();
    }

    // Takes the blocks that nothing is left in out of the pool (its mutex held), except for what
    // gpuReserveMemory was asked for, and one spare of the usual size if `keepSpare`. Without that, an app
    // that allocates and frees a little where a block is just full would have the system make one each time.
    // The last ones made go first: a large one shouldn't stay in place of those that were reserved.
    static std::vector<std::unique_ptr<MemoryBlock>> takeUnused(MemoryPool& pool, bool keepSpare)
    {
        std::vector<std::unique_ptr<MemoryBlock>> unused;
        for (size_t i = pool.blocks.size(); i-- > 0;)
        {
            auto& block = pool.blocks[i];
            if (!block->live.empty() || pool.stats.reserved - block->alloc.size < pool.keep)
            {
                continue;
            }
            if (keepSpare && block->alloc.size == pool.blockSize)
            {
                keepSpare = false;
                continue;
            }
            pool.stats.reserved -= block->alloc.size;
            pool.stats.blocks--;
            unused.push_back(std::move(block));
        }
        std::erase(pool.blocks, nullptr);
        return unused;
    }

    // Gives blocks back to the system. Without the pool's mutex: it can take a while, and other threads would wait.
    void freeBlocks(std::vector<std::unique_ptr<MemoryBlock>> blocks)
    {
        for (auto& block : blocks)
        {
            NGAPI_PROFILE("gpu.free_pool_block");
            freeAllocation(block->alloc);
        }
    }

    // For when there is no memory left. False if no pool had a spare block.
    bool freeSpares()
    {
        bool any = false;
        for (MemoryPool& pool : pools)
        {
            std::unique_lock lock(pool.mutex);
            auto unused = takeUnused(pool, false);
            lock.unlock();
            any = any || !unused.empty();
            freeBlocks(std::move(unused));
        }
        return any;
    }

    // Gives a pooled range back: `alloc` the block it's in, `address` where it starts. False when no range
    // starts there. The system gets the block back if nothing is left in it.
    bool poolFree(const Allocation& alloc, uint64_t address)
    {
        MemoryPool& pool = *alloc.pool;
        std::vector<std::unique_ptr<MemoryBlock>> unused;
        {
            std::scoped_lock lock(pool.mutex);
            const auto found = pool.blockAt(alloc.address);
            if (found == pool.blocks.end())
            {
                return false;
            }
            MemoryBlock& block = **found;
            const auto it = block.live.find(address);
            if (it == block.live.end())
            {
                return false;
            }
            block.ranges.free(it->first, it->second.bytes);
            if (!isLibrarys(it->second.name))
            {
                pool.stats.used -= it->second.bytes;
                pool.stats.allocations--;
            }
            block.live.erase(it);
            if (block.live.empty())
            {
                unused = takeUnused(pool, true);
            }
        }
        freeBlocks(std::move(unused));
        return true;
    }

    // The name of what a GPU address is in.
    std::string nameAt(uint64_t address)
    {
        const Allocation alloc = findAllocation(address);
        if (alloc.pool == nullptr)
        {
            std::shared_lock lock(allocationsMutex);
            const auto found = liveDescriptors.find(alloc.address);
            return found != liveDescriptors.end() ? found->second->name : "";
        }
        std::scoped_lock lock(alloc.pool->mutex);
        const auto block = alloc.pool->blockAt(alloc.address);
        if (block == alloc.pool->blocks.end())
        {
            return "";
        }
        const auto& live = (*block)->live;
        auto after = live.upper_bound(address);
        if (after == live.begin())
        {
            return "";
        }
        --after;
        return address < after->first + after->second.bytes ? after->second.name : "";
    }

    // Says what the app didn't free, the largest first.
    void reportNeverFreed()
    {
        std::vector<NamedMemory> all;
        for (MemoryPool& pool : pools)
        {
            std::scoped_lock lock(pool.mutex);
            for (const auto& block : pool.blocks)
            {
                for (const auto& [address, range] : block->live)
                {
                    all.push_back({ pool.name, range });
                }
            }
        }
        {
            std::shared_lock lock(allocationsMutex);
            for (const auto& [address, range] : liveDescriptors)
            {
                all.push_back({ "MEMORY_DESCRIPTOR", *range });
            }
        }
        std::erase_if(all, [](const NamedMemory& memory)
                      { return isLibrarys(memory.range.name); });
        if (all.empty())
        {
            return;
        }
        std::stable_sort(all.begin(), all.end(), [](const NamedMemory& a, const NamedMemory& b)
                         { return a.range.bytes > b.range.bytes; });
        constexpr size_t MOST = 10;
        std::string list;
        for (size_t i = 0; i < std::min(all.size(), MOST); i++)
        {
            const NamedBytes& range = all[i].range;
            list += "\n  " + (range.name.empty() ? "without a name" : "\"" + range.name + "\"") + ", " + std::to_string(range.bytes) + " bytes of " + all[i].memory;
        }
        if (all.size() > MOST)
        {
            list += "\n  and " + std::to_string(all.size() - MOST) + " more";
        }
        report("never freed: %zu allocation%s%s", all.size(), all.size() == 1 ? "" : "s", list.c_str());
    }

    // Why a texture of this (completed) desc can't be created; empty if it can.
    std::string textureProblem(const GpuTextureDesc& desc) const
    {
        const uint3 size = desc.dimensions;
        if (desc.type < TEXTURE_1D || desc.type >= TEXTURE_NONE)
        {
            return "it has no type";
        }
        if (formatInfo(desc.format).format == FORMAT_NONE)
        {
            return "it has no format";
        }
        if (desc.usage == 0)
        {
            return "it has no usage";
        }
        if (is1D(desc.type) && (size.y != 1 || size.z != 1))
        {
            return "a 1D texture only has a width: dimensions = { w }";
        }
        if (desc.type != TEXTURE_3D && size.z != 1)
        {
            return "only a TEXTURE_3D has a depth; an array's length is its layerCount";
        }
        if (isCube(desc.type) && size.x != size.y)
        {
            return "a cube's faces are square";
        }
        if (desc.type == TEXTURE_3D && desc.layerCount != 1)
        {
            return "a 3D texture has no layers; its slices are dimensions.z";
        }
        if ((desc.type == TEXTURE_1D || desc.type == TEXTURE_2D) && desc.layerCount != 1)
        {
            return "a texture with layers is a TEXTURE_1D_ARRAY or TEXTURE_2D_ARRAY";
        }
        if ((desc.type == TEXTURE_CUBE && desc.layerCount != 6) || (desc.type == TEXTURE_CUBE_ARRAY && desc.layerCount % 6 != 0))
        {
            return "a cube has 6 layers, and a cube array 6 for each cube";
        }
        if (desc.mipCount > gpuMipCount(size))
        {
            return "it has more mips than its size allows; ALL_MIPS is as many as it does";
        }
        if (desc.sampleCount > 1 && desc.mipCount > 1)
        {
            return "a multisampled texture has one mip";
        }

        // sRGB ones can be written to as their _UNORM twin, and need nothing for it here.
        const uint32_t features = formatFeatures(this, desc.format);
        const bool several = desc.sampleCount > 1;
        if (features == 0 || ((desc.usage & USAGE_STORAGE) && (!(features & FEATURE_WRITE) || several)) ||
            ((desc.usage & USAGE_COLOR_ATTACHMENT) && !(features & FEATURE_DRAW)) ||
            ((desc.usage & USAGE_DEPTH_STENCIL_ATTACHMENT) && !(features & FEATURE_DEPTH)) ||
            (desc.type == TEXTURE_3D && (features & FEATURE_DEPTH)))
        {
            return "the device has no such texture in this format with this usage";
        }
        const uint32_t most = desc.type == TEXTURE_3D ? 2048 : 16384;
        if (size.x > most || size.y > most || size.z > most || desc.layerCount > 2048)
        {
            return "it is larger than the device allows";
        }
        const bool flat = desc.type == TEXTURE_2D || desc.type == TEXTURE_2D_ARRAY;
        if (several && (!flat || isCompressed(desc.format) || !std::has_single_bit(desc.sampleCount) || ![device supportsTextureSampleCount:desc.sampleCount]))
        {
            return "the device doesn't have this sampleCount for it";
        }
        return {};
    }

    MTLTextureDescriptor* textureDescriptor(const GpuTextureDesc& desc, MTLStorageMode storage) const
    {
        MTLTextureDescriptor* descriptor = [MTLTextureDescriptor new];
        descriptor.textureType = textureType(desc.type, desc.sampleCount);
        descriptor.pixelFormat = formatInfo(desc.format).pixelFormat;
        descriptor.width = desc.dimensions.x;
        descriptor.height = desc.dimensions.y;
        descriptor.depth = desc.dimensions.z;
        descriptor.mipmapLevelCount = desc.mipCount;
        descriptor.sampleCount = desc.sampleCount;
        descriptor.arrayLength = desc.type == TEXTURE_CUBE_ARRAY ? desc.layerCount / 6 : isArray(desc.type) ? desc.layerCount : 1;
        descriptor.storageMode = storage;
        descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        // Blits read and draw to them, and so do the resolves that Metal doesn't have.
        const uint32_t features = formatFeatures(this, desc.format);
        MTLTextureUsage usage = MTLTextureUsageUnknown;
        if ((desc.usage & (USAGE_SAMPLED | USAGE_TRANSFER_SRC)) || (desc.sampleCount > 1 && isInteger(desc.format)))
        {
            usage |= MTLTextureUsageShaderRead;
        }
        if (desc.usage & USAGE_STORAGE)
        {
            usage |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        }
        if ((desc.usage & (USAGE_COLOR_ATTACHMENT | USAGE_DEPTH_STENCIL_ATTACHMENT)) ||
            ((desc.usage & USAGE_TRANSFER_DST) && (features & (FEATURE_DRAW | FEATURE_DEPTH))))
        {
            usage |= MTLTextureUsageRenderTarget;
        }
        descriptor.usage = usage != MTLTextureUsageUnknown ? usage : MTLTextureUsageShaderRead;
        return descriptor;
    }

    // For either kind of memory, as it isn't known yet which the texture goes into.
    MTLSizeAndAlign textureSizeAlign(const GpuTextureDesc& desc) const
    {
        const MTLSizeAndAlign shared = [device heapTextureSizeAndAlignWithDescriptor:textureDescriptor(desc, MTLStorageModeShared)];
        const MTLSizeAndAlign gpu = [device heapTextureSizeAndAlignWithDescriptor:textureDescriptor(desc, MTLStorageModePrivate)];
        return { std::max(shared.size, gpu.size), std::max(shared.align, gpu.align) };
    }
};

static id<MTLDevice> asDevice(const MetalDevice* metalDevice)
{
    return metalDevice->device;
}

static std::string why(NSError* error)
{
    return error != nil && error.localizedDescription != nil ? std::string(error.localizedDescription.UTF8String) : "Metal didn't say why";
}

// Says that the device is lost, and what Metal says about it, once: everything fails then.
// Without submitMutex held.
static void reportLost(MetalDevice* metalDevice)
{
    if (metalDevice->saidLost.exchange(true))
    {
        return;
    }
    // The app destroys things once it is told, so nothing may run any more then, also on another queue
    // that is fine. That ends, as the system stops what hangs.
    for (DeviceQueue& queue : metalDevice->queues)
    {
        uint64_t submitted = 0;
        {
            std::lock_guard lock(metalDevice->submitMutex);
            submitted = queue.submitted;
        }
        [queue.progress waitUntilSignaledValue:submitted timeoutMS:5000];
    }
    std::string reason;
    {
        std::lock_guard lock(metalDevice->loss->mutex);
        reason = metalDevice->loss->why;
    }
    report("the device is lost: the GPU crashed or hung, and does no more work\n  Metal says: %s", reason.c_str());
}

// Metal has no instance. This only keeps the devices, in gpuCreateDevice's index order.
struct MetalInstance
{
    std::vector<id<MTLDevice>> devices;
};
static MetalInstance* metalInstance = nullptr;

void* gpuVulkanInstance()
{
    return nullptr;
}

#ifdef GPU_SURFACE_EXTENSION
// `vulkanSurface` is a CAMetalLayer here.
GpuSurface gpuCreateSurface(void* vulkanSurface, uint32_t width, uint32_t height)
{
    auto surface = new GpuSurface_T{};
    surface->layer = (__bridge CAMetalLayer*)vulkanSurface;
    gpuSetSurfaceSize(surface, width, height);
    return surface;
}

void gpuSetSurfaceSize(GpuSurface surface, uint32_t width, uint32_t height)
{
    if (surface != nullptr)
    {
        surface->size = width | (static_cast<uint64_t>(height) << 32);
    }
}

void* gpuVulkanSurface(GpuSurface surface)
{
    return surface != nullptr ? (__bridge void*)surface->layer : nullptr;
}

void gpuDestroySurface(GpuSurface surface)
{
    delete surface;
}
#endif // GPU_SURFACE_EXTENSION

RESULT gpuCreateInstance()
{
    if (metalInstance != nullptr)
    {
        return RESULT_SUCCESS;
    }
    if (isOn("NGAPI_VALIDATION"))
    {
        setenv("MTL_DEBUG_LAYER", "1", 0); // Metal looks when it is first used
    }
    @autoreleasepool
    {
        metalInstance = new MetalInstance();
        std::string others;
        for (id<MTLDevice> device in MTLCopyAllDevices())
        {
            if ([device supportsFamily:MTLGPUFamilyMetal4] && device.supportsRaytracing)
            {
                metalInstance->devices.push_back(device);
            }
            else
            {
                others += "\n  " + std::string(device.name.UTF8String) + " has no Metal 4";
            }
        }
        if (metalInstance->devices.empty())
        {
            report("no GPU here can be used: %s", others.empty() ? "there is none" : others.c_str());
        }
    }
    return RESULT_SUCCESS;
}

void gpuDestroyInstance()
{
    delete metalInstance;
    metalInstance = nullptr;
}

uint32_t gpuDeviceCount()
{
    return metalInstance != nullptr ? static_cast<uint32_t>(metalInstance->devices.size()) : 0;
}

GpuDeviceDesc gpuDeviceDesc(uint32_t index)
{
    if (index >= gpuDeviceCount())
    {
        return {};
    }
    const id<MTLDevice> device = metalInstance->devices[index];
    GpuDeviceDesc desc = {};
    strncpy(desc.name, device.name.UTF8String, sizeof(desc.name) - 1);
    desc.vendorID = 0x106B; // Apple's
    desc.dedicatedMemory = device.recommendedMaxWorkingSetSize;
    desc.discrete = !device.hasUnifiedMemory;
    desc.cooperativeMatrix = false; // slangc has none for Metal
    desc.timestampPeriod = static_cast<float>(1e9 / static_cast<double>(device.queryTimestampFrequency));
    return desc;
}

static std::optional<uint32_t> samplerSlot(MetalDevice* metalDevice, uint64_t packedState);
static void* gpuMallocHidden(MetalDevice* metalDevice, size_t bytes, size_t align, MEMORY memory, const char* name = librarysOwn);

GpuDevice gpuCreateDevice(uint32_t deviceIndex, GpuDeviceOptions)
{
    if (metalInstance == nullptr)
    {
        report("can't create a device: gpuCreateInstance comes first, and has to succeed");
        return nullptr;
    }
    if (metalInstance->devices.empty())
    {
        return nullptr; // which gpuCreateInstance explained
    }
    if (deviceIndex >= metalInstance->devices.size())
    {
        report("can't create device %u: there are only %zu", deviceIndex, metalInstance->devices.size());
        return nullptr;
    }
    @autoreleasepool
    {
        auto metalDevice = std::make_unique<MetalDevice>();
        metalDevice->device = metalInstance->devices[deviceIndex];
        NSError* error = nil;
        metalDevice->compiler = [metalDevice->device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        MTLResidencySetDescriptor* residency = [MTLResidencySetDescriptor new];
        residency.label = @"NoGraphicsAPI memory";
        metalDevice->residency = metalDevice->compiler != nil ? [metalDevice->device newResidencySetWithDescriptor:residency error:&error] : nil;
        bool made = metalDevice->residency != nil;
        for (DeviceQueue& queue : metalDevice->queues)
        {
            queue.queue = [metalDevice->device newMTL4CommandQueue];
            queue.progress = [metalDevice->device newSharedEvent];
            made = made && queue.queue != nil && queue.progress != nil;
            [queue.queue addResidencySet:metalDevice->residency];
        }
        if (!made)
        {
            report("can't create device %u: %s", deviceIndex, why(error).c_str());
            return nullptr;
        }

        metalDevice->fullBarriers = isOn("NGAPI_FULL_BARRIERS");
        if (metalDevice->fullBarriers)
        {
            report("NGAPI_FULL_BARRIERS is on: every command waits for all before it, which is slow");
        }

        // The samplers, and an NgapiHeaps after them.
        const size_t samplerBytes = MetalDevice::samplerCount * sizeof(MTLResourceID);
        void* memory = gpuMallocHidden(metalDevice.get(), samplerBytes + 2 * sizeof(uint64_t), 256, MEMORY_DEFAULT);
        if (memory == nullptr)
        {
            return nullptr; // which gpuMallocHidden explained
        }
        memset(memory, 0, samplerBytes);
        const Allocation block = metalDevice->findHostAllocation(memory);
        metalDevice->samplerHeap = static_cast<MTLResourceID*>(memory);
        metalDevice->samplerHeapAddress = block.address + (static_cast<uint8_t*>(memory) - static_cast<uint8_t*>(block.ptr));
        metalDevice->noTextureHeap = metalDevice->samplerHeapAddress + samplerBytes;
        uint64_t* heaps = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(memory) + samplerBytes);
        heaps[0] = 0;
        heaps[1] = metalDevice->samplerHeapAddress;
        constexpr uint64_t linearWrap = 7 | (128ull << 23) | (255ull << 39); // see Sampler.h
        if (!samplerSlot(metalDevice.get(), linearWrap))
        {
            return nullptr;
        }
        return new GpuDevice_T{ metalDevice.release() };
    }
}

static void waitForDevice(MetalDevice* metalDevice);

void gpuDestroyDevice(GpuDevice device)
{
    if (device != nullptr)
    {
        @autoreleasepool
        {
            waitForDevice(device->metalDevice);
            device->metalDevice->reportNeverFreed();
            delete device->metalDevice;
            delete device;
        }
    }
}

static void* gpuMallocHidden(MetalDevice* metalDevice, size_t bytes, size_t align, MEMORY memory, const char* name)
{
    NGAPI_PROFILE("gpu.malloc");
    if (memory == MEMORY_DESCRIPTOR)
    {
        // Few, made once: allocations of their own.
        align = std::max<size_t>(align, 64);
        uint64_t shift = 0;
        Allocation alloc = metalDevice->createAllocation(bytes, MTLStorageModeShared, align, &shift);
        if (alloc.ptr == nullptr && metalDevice->freeSpares())
        {
            alloc = metalDevice->createAllocation(bytes, MTLStorageModeShared, align, &shift);
        }
        if (alloc.ptr == nullptr)
        {
            report("MEMORY_DESCRIPTOR: there is no memory left for another %llu MB, or the device doesn't allow that much%s",
                   static_cast<unsigned long long>(bytes >> 20), forName(name).c_str());
            return nullptr;
        }
        {
            std::unique_lock lock(metalDevice->allocationsMutex);
            metalDevice->liveDescriptors[alloc.address] = std::make_shared<const NamedBytes>(NamedBytes{ bytes, name != nullptr ? name : "" });
        }
        memset(alloc.ptr, 0, alloc.size); // as with Vulkan
        return static_cast<uint8_t*>(alloc.ptr) + shift;
    }
    if (memory > MEMORY_DESCRIPTOR)
    {
        return nullptr;
    }
    Allocation block;
    uint64_t address = 0;
    if (!metalDevice->poolAllocate(metalDevice->pools[memory], bytes, align, name, &block, &address))
    {
        return nullptr;
    }
    return memory == MEMORY_GPU ? reinterpret_cast<void*>(address) : static_cast<uint8_t*>(block.ptr) + (address - block.address);
}

void* gpuMalloc(GpuDevice device, size_t bytes, MEMORY memory, const char* name)
{
    return gpuMalloc(device, bytes, GPU_DEFAULT_ALIGNMENT, memory, name);
}

void* gpuMalloc(GpuDevice device, size_t bytes, size_t align, MEMORY memory, const char* name)
{
    return gpuMallocHidden(device->metalDevice, bytes, align, memory, name);
}

static bool isHeapInUse(MetalDevice* metalDevice, uint64_t address);

void gpuFree(GpuDevice device, void* ptr)
{
    NGAPI_PROFILE("gpu.free");
    if (ptr == nullptr)
    {
        return;
    }
    // A host pointer, or a GPU address (MEMORY_GPU). Read as a host pointer first; a GPU address that happens
    // to be one too isn't the start of a range there, and is read as an address.
    MetalDevice* metalDevice = device->metalDevice;
    const auto release = [&](const Allocation& alloc, uint64_t address)
    {
        if (alloc.pool != nullptr)
        {
            return metalDevice->poolFree(alloc, address);
        }
        if (alloc.buffer != nil && !isHeapInUse(metalDevice, alloc.address))
        {
            metalDevice->freeAllocation(alloc);
        }
        return alloc.buffer != nil;
    };
    const Allocation host = metalDevice->findHostAllocation(ptr);
    if (release(host, host.address + (static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(host.ptr))) ||
        release(metalDevice->findAllocation(ptr), reinterpret_cast<uint64_t>(ptr)))
    {
        return;
    }
    static std::atomic<bool> said = false;
    if (!said.exchange(true))
    {
        report("gpuFree(%p): not a pointer gpuMalloc handed out (or freed twice): ignored", ptr);
    }
}

void gpuReserveMemory(GpuDevice device, MEMORY memory, uint64_t bytes)
{
    if (memory > MEMORY_READBACK)
    {
        return;
    }
    MetalDevice* metalDevice = device->metalDevice;
    MemoryPool& pool = metalDevice->pools[memory];
    std::unique_lock lock(pool.mutex);
    pool.keep = std::max(pool.keep, bytes); // already now, so that freeSpares leaves what is made here
    while (pool.stats.reserved < bytes)
    {
        if (metalDevice->addBlock(pool, std::min(pool.blockSize, std::max<uint64_t>(bytes - pool.stats.reserved, 1ull << 20))) != nullptr)
        {
            continue;
        }
        lock.unlock();
        const bool again = metalDevice->freeSpares();
        lock.lock();
        if (!again)
        {
            metalDevice->reportNoMemory(pool, bytes - std::min(bytes, pool.stats.reserved));
            pool.keep = std::min(pool.keep, pool.stats.reserved);
            break;
        }
    }
}

GpuMemoryStats gpuMemoryStats(GpuDevice device, MEMORY memory)
{
    if (memory > MEMORY_READBACK)
    {
        return {};
    }
    MemoryPool& pool = device->metalDevice->pools[memory];
    const uint64_t available = device->metalDevice->available();
    std::scoped_lock lock(pool.mutex);
    GpuMemoryStats stats = pool.stats;
    stats.available = available;
    for (auto& block : pool.blocks)
    {
        stats.largestFree = std::max(stats.largestFree, block->ranges.largestFree());
        stats.freeRanges += block->ranges.freeRanges();
    }
    return stats;
}

void* gpuHostToDevicePointer(GpuDevice device, void* ptr)
{
    const Allocation alloc = device->metalDevice->findHostAllocation(ptr);
    return alloc.buffer != nil ? reinterpret_cast<void*>(alloc.address + (static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(alloc.ptr))) : nullptr;
}

bool gpuTextureSupported(GpuDevice device, GpuTextureDesc desc)
{
    return device->metalDevice->textureProblem(completeTextureDesc(desc)).empty();
}

GpuTextureSizeAlign gpuTextureSizeAlign(GpuDevice device, GpuTextureDesc desc)
{
    desc = completeTextureDesc(desc);
    if (!device->metalDevice->textureProblem(desc).empty())
    {
        return { 0, 1 }; // gpuCreateTexture says why
    }
    @autoreleasepool
    {
        const MTLSizeAndAlign sizeAlign = device->metalDevice->textureSizeAlign(desc);
        return { sizeAlign.size, sizeAlign.align };
    }
}

static GpuTexture newTexture(const GpuTextureDesc& desc, id<MTLTexture> metalTexture, GpuDevice device)
{
    GpuTexture texture = new GpuTexture_T{};
    texture->desc = desc;
    texture->texture = metalTexture;
    texture->device = device;
    return texture;
}

GpuTexture gpuCreateTexture(GpuDevice device, GpuTextureDesc desc, void* ptrGpu)
{
    NGAPI_PROFILE("gpu.create_texture");
    MetalDevice* metalDevice = device->metalDevice;
    desc = completeTextureDesc(desc);
    const std::string problem = metalDevice->textureProblem(desc);
    if (!problem.empty())
    {
        report("can't create the %s texture (%s, %u x %u x %u, %u mips, %u layers): %s",
               textureTypeNames[std::min(desc.type, TEXTURE_NONE)], formatInfo(desc.format).name,
               desc.dimensions.x, desc.dimensions.y, desc.dimensions.z, desc.mipCount, desc.layerCount, problem.c_str());
        return nullptr;
    }
    const Allocation alloc = metalDevice->findAllocation(ptrGpu);
    if (alloc.heap == nil)
    {
        report("can't create a texture: its memory isn't a GPU pointer from gpuMalloc");
        return nullptr;
    }
    @autoreleasepool
    {
        const auto address = reinterpret_cast<uint64_t>(ptrGpu);
        const std::string name = metalDevice->nameAt(address);
        const uint64_t align = metalDevice->textureSizeAlign(desc).align;
        if ((address - alloc.address) % align != 0)
        {
            report("can't create a texture: its memory%s isn't at a multiple of %llu bytes. Give gpuMalloc the align of gpuTextureSizeAlign",
                   forName(name.c_str()).c_str(), static_cast<unsigned long long>(align));
            return nullptr;
        }
        id<MTLTexture> texture = [alloc.heap newTextureWithDescriptor:metalDevice->textureDescriptor(desc, alloc.heap.storageMode) offset:address - alloc.address];
        if (texture == nil)
        {
            report("can't create a texture: there is no memory left, or not as much there as gpuTextureSizeAlign says");
            return nullptr;
        }
        if (!name.empty())
        {
            texture.label = @(name.c_str());
        }
        return newTexture(desc, texture, device);
    }
}

void gpuDestroyTexture(GpuTexture texture)
{
    NGAPI_PROFILE("gpu.destroy_texture");
    @autoreleasepool
    {
        delete texture;
    }
}

// Fills in a view's defaults. Returns what is wrong with it, or nothing.
static std::string completeView(MetalDevice* metalDevice, const GpuTextureDesc& texture, const GpuViewDesc& desc, bool writable, TextureViewKey* key)
{
    *key = { .type = desc.type == TEXTURE_NONE ? texture.type : desc.type,
             .format = desc.format == FORMAT_NONE ? texture.format : desc.format,
             .baseMip = desc.baseMip,
             .baseLayer = desc.baseLayer };
    if (writable && isCube(key->type))
    {
        key->type = TEXTURE_2D_ARRAY; // shaders have no writable cubes
    }
    const std::string as = std::string("viewed as ") + textureTypeNames[std::min(key->type, TEXTURE_NONE)] + ", ";

    if (!(texture.usage & (writable ? USAGE_STORAGE : USAGE_SAMPLED)))
    {
        return writable ? "for shaders to write to it, it needs USAGE_STORAGE" : "for shaders to read it, it needs USAGE_SAMPLED";
    }
    if (key->type >= TEXTURE_NONE || is1D(key->type) != is1D(texture.type) || (key->type == TEXTURE_3D) != (texture.type == TEXTURE_3D) ||
        (isCube(key->type) && !isCube(texture.type)))
    {
        return as + "which it can't be";
    }

    const FormatInfo& format = formatInfo(texture.format);
    if (key->format != texture.format && (key->format != format.twin || format.twin == FORMAT_NONE))
    {
        return std::string("viewed as ") + formatInfo(key->format).name + ", but a view's format is the texture's own, or its _SRGB or _UNORM twin";
    }
    if (!(formatFeatures(metalDevice, key->format) & (writable ? FEATURE_WRITE : FEATURE_READ)))
    {
        const std::string what = std::string("the device's shaders can't ") + (writable ? "write to " : "read ") + formatInfo(key->format).name;
        return format.twin == FORMAT_NONE ? what : what + "; view it as its _UNORM twin";
    }

    if (key->baseMip >= texture.mipCount)
    {
        return "the view starts past its last mip";
    }
    const uint32_t mips = texture.mipCount - key->baseMip;
    key->mipCount = writable ? 1 : desc.mipCount == ALL_MIPS ? mips
                                                             : desc.mipCount;
    if (key->mipCount == 0 || key->mipCount > mips)
    {
        return "the view has more mips than there are, or none";
    }

    if (texture.type == TEXTURE_3D)
    {
        key->baseLayer = 0; // no layers: a shader picks the slice
        key->layerCount = 1;
        return {};
    }
    if (key->baseLayer >= texture.layerCount)
    {
        return "the view starts past its last layer";
    }
    const uint32_t layers = texture.layerCount - key->baseLayer;
    const uint32_t unit = isCube(key->type) ? 6 : 1; // layers come in sixes in a cube
    key->layerCount = desc.layerCount != ALL_LAYERS ? desc.layerCount : isArray(key->type) ? layers / unit * unit
                                                                                           : unit;
    if (key->layerCount == 0 || key->layerCount > layers || key->layerCount % unit != 0 || (!isArray(key->type) && key->layerCount != unit))
    {
        if (isCube(key->type))
        {
            return as + "which takes 6 layers for each cube; view one face as TEXTURE_2D";
        }
        return as + (isArray(key->type) ? "with more layers than there are, or none" : "which takes 1 layer");
    }
    return {};
}

// The view of a texture that `key` says, made when it is first asked for; nil if there is no memory for it.
static id<MTLTexture> viewOf(GpuTexture texture, const TextureViewKey& key)
{
    std::lock_guard lock(texture->viewsMutex);
    const auto view = std::find_if(texture->views.begin(), texture->views.end(), [&](const TextureView& existing)
                                   { return existing.key == key; });
    if (view != texture->views.end())
    {
        return view->view;
    }
    const id<MTLTexture> made = [texture->texture newTextureViewWithPixelFormat:formatInfo(key.format).pixelFormat
                                                                    textureType:textureType(key.type, texture->desc.sampleCount)
                                                                         levels:NSMakeRange(key.baseMip, key.mipCount)
                                                                         slices:NSMakeRange(key.baseLayer, key.layerCount)
                                                                        swizzle:isDepth(key.format) ? MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleOne) // as in Vulkan
                                                                                                    : MTLTextureSwizzleChannelsDefault];
    if (made != nil)
    {
        texture->views.push_back({ key, made });
    }
    return made;
}

static GpuTextureDescriptor viewDescriptor(GpuTexture texture, const GpuViewDesc& desc, bool writable)
{
    if (texture == nullptr)
    {
        report("no descriptor for a null texture");
        return {};
    }
    TextureViewKey key;
    const std::string problem = completeView(texture->device->metalDevice, texture->desc, desc, writable, &key);
    if (!problem.empty())
    {
        report("no descriptor for the %s texture (%s): %s", textureTypeNames[texture->desc.type], formatInfo(texture->desc.format).name, problem.c_str());
        return {};
    }
    @autoreleasepool
    {
        const id<MTLTexture> view = viewOf(texture, key);
        if (view == nil)
        {
            report("no descriptor: there is no memory left");
            return {};
        }
        return { { view.gpuResourceID._impl } }; // what slang's DescriptorHandle is on Metal
    }
}

GpuTextureDescriptor gpuTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc)
{
    return viewDescriptor(texture, desc, false);
}

GpuTextureDescriptor gpuRWTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc)
{
    return viewDescriptor(texture, desc, true);
}

// The slot of the sampler with this packed state (see Sampler.h), made when it is first asked for. None if
// it can't be.
static std::optional<uint32_t> samplerSlot(MetalDevice* metalDevice, uint64_t packedState)
{
    std::lock_guard lock(metalDevice->samplerMutex);
    const auto existing = metalDevice->samplerSlots.find(packedState);
    if (existing != metalDevice->samplerSlots.end())
    {
        return existing->second;
    }
    const uint32_t slot = static_cast<uint32_t>(metalDevice->samplers.size());
    if (slot == MetalDevice::samplerCount)
    {
        report("can't create a pipeline: there are %u different static samplers already, and can't be more", slot - 1); // without the default one
        return std::nullopt;
    }

    // There are more numbers than modes and colors. The others count as 0.
    constexpr MTLSamplerAddressMode addressModes[8] = { MTLSamplerAddressModeRepeat, MTLSamplerAddressModeClampToEdge, MTLSamplerAddressModeMirrorRepeat,
                                                        MTLSamplerAddressModeClampToBorderColor, MTLSamplerAddressModeMirrorClampToEdge,
                                                        MTLSamplerAddressModeRepeat, MTLSamplerAddressModeRepeat, MTLSamplerAddressModeRepeat };
    constexpr MTLSamplerBorderColor borderColors[4] = { MTLSamplerBorderColorTransparentBlack, MTLSamplerBorderColorOpaqueBlack, MTLSamplerBorderColorOpaqueWhite,
                                                        MTLSamplerBorderColorTransparentBlack };
    MTLSamplerDescriptor* descriptor = [MTLSamplerDescriptor new];
    descriptor.minFilter = packedState & 1 ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    descriptor.magFilter = (packedState >> 1) & 1 ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    descriptor.mipFilter = (packedState >> 2) & 1 ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    descriptor.sAddressMode = addressModes[(packedState >> 3) & 7];
    descriptor.tAddressMode = addressModes[(packedState >> 6) & 7];
    descriptor.rAddressMode = addressModes[(packedState >> 9) & 7];
    descriptor.maxAnisotropy = std::clamp<NSUInteger>((packedState >> 12) & 31, 1, 16);
    descriptor.borderColor = borderColors[(packedState >> 17) & 3];
    const uint32_t compare = (packedState >> 19) & 15;
    if (compare > COMPARE_NONE && compare <= COMPARE_ALWAYS)
    {
        descriptor.compareFunction = static_cast<MTLCompareFunction>(compare - 1);
    }
    descriptor.lodBias = static_cast<float>((packedState >> 23) & 255) / 16.0f - 8.0f;
    descriptor.lodMinClamp = static_cast<float>((packedState >> 31) & 255) / 16.0f;
    const uint32_t maxLod = (packedState >> 39) & 255;
    descriptor.lodMaxClamp = maxLod == 255 ? FLT_MAX : static_cast<float>(maxLod) / 16.0f;
    descriptor.supportArgumentBuffers = YES;
    const id<MTLSamplerState> sampler = [metalDevice->device newSamplerStateWithDescriptor:descriptor];
    if (sampler == nil)
    {
        report("can't create a pipeline's static sampler: there is no memory left");
        return std::nullopt;
    }
    metalDevice->samplers.push_back(sampler);
    metalDevice->samplerHeap[slot] = sampler.gpuResourceID;
    metalDevice->samplerSlots[packedState] = slot;
    return slot;
}

// The library's own shaders.
static constexpr const char* ownShaders = R"(
#include <metal_stdlib>
using namespace metal;

// A triangle over the whole target.
vertex float4 cover(uint index [[vertex_id]])
{
    return float4(index == 1 ? 3 : -1, index == 2 ? 3 : -1, 0, 1);
}

// Where gpuBlitTexture reads from, for a pixel of the target. Nearest texels are within the region, but linear
// filtering also takes those beside it, as in Vulkan.
struct Blit
{
    ulong from;
    uint layer;  // or what a 3D texture's slice is, as z
    uint linear;
    float2 destOffset;
    float2 scale;
    float2 offset;
    float2 size;
    float2 whole; // all of the mip
    float z, depth;

    float2 at(float4 pixel) constant { return offset + (pixel.xy - destOffset) * scale; }
    uint2 texel(float4 pixel) constant { return uint2(clamp(floor(at(pixel)), offset, offset + size - 1)); }
};
template <typename T> struct Blit2D { texture2d_array<T> from; };
template <typename T> struct Blit3D { texture3d<T> from; };
struct BlitDepth { depth2d_array<float> from; };
constexpr sampler linear(filter::linear, address::clamp_to_edge);

template <typename T> vec<T, 4> nearest2D(float4 pixel, constant Blit& blit)
{
    return reinterpret_cast<constant Blit2D<T>&>(blit).from.read(blit.texel(pixel), blit.layer);
}
template <typename T> vec<T, 4> nearest3D(float4 pixel, constant Blit& blit)
{
    return reinterpret_cast<constant Blit3D<T>&>(blit).from.read(uint3(blit.texel(pixel), blit.layer));
}
fragment float4 blitFloat2D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]])
{
    if (!blit.linear) return nearest2D<float>(pixel, blit);
    return reinterpret_cast<constant Blit2D<float>&>(blit).from.sample(linear, blit.at(pixel) / blit.whole, blit.layer, level(0));
}
fragment float4 blitFloat3D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]])
{
    if (!blit.linear) return nearest3D<float>(pixel, blit);
    return reinterpret_cast<constant Blit3D<float>&>(blit).from.sample(linear, float3(blit.at(pixel) / blit.whole, blit.z / blit.depth), level(0));
}
fragment uint4 blitUint2D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]]) { return nearest2D<uint>(pixel, blit); }
fragment uint4 blitUint3D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]]) { return nearest3D<uint>(pixel, blit); }
fragment int4 blitInt2D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]]) { return nearest2D<int>(pixel, blit); }
fragment int4 blitInt3D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]]) { return nearest3D<int>(pixel, blit); }
struct Depth { float value [[depth(any)]]; };
fragment Depth blitDepth2D(float4 pixel [[position]], constant Blit& blit [[buffer(1)]])
{
    return { reinterpret_cast<constant BlitDepth&>(blit).from.read(blit.texel(pixel), blit.layer) };
}

// Integers resolve to their first sample, the others to the average.
template <typename T> struct Samples { texture2d_ms<T> from; };
fragment float4 resolveFloat(float4 pixel [[position]], constant Samples<float>& samples [[buffer(1)]])
{
    float4 sum = 0;
    for (uint i = 0; i < samples.from.get_num_samples(); i++) sum += samples.from.read(uint2(pixel.xy), i);
    return sum / samples.from.get_num_samples();
}
fragment uint4 resolveUint(float4 pixel [[position]], constant Samples<uint>& samples [[buffer(1)]]) { return samples.from.read(uint2(pixel.xy), 0); }
fragment int4 resolveInt(float4 pixel [[position]], constant Samples<int>& samples [[buffer(1)]]) { return samples.from.read(uint2(pixel.xy), 0); }

// For gpuBeginRenderPass.
fragment float4 clearFloat(constant float4& color [[buffer(1)]]) { return color; }
fragment uint4 clearUint(constant uint4& color [[buffer(1)]]) { return color; }
fragment int4 clearInt(constant int4& color [[buffer(1)]]) { return color; }
fragment Depth clearDepth(constant float& depth [[buffer(1)]]) { return { depth }; }

// gpuDrawIndexedInstancedIndirectMulti: Metal draws once for each call, doesn't take the number of them from
// memory, and has no draw index. So these are copies of the arguments with no instances past the last draw, and the
// index where the first instance was, which is where shaders look for it (SV_DrawIndex in Texture.h).
struct Arguments { uint indexCount, instanceCount, firstIndex; int vertexOffset; uint firstInstance; };
struct Draws { const device Arguments* from; device Arguments* to; const device uint* count; uint most; };
vertex void convertDraws(uint index [[vertex_id]], constant Draws& draws [[buffer(1)]])
{
    Arguments arguments = draws.from[index];
    arguments.firstInstance = index;
    arguments.instanceCount = index < (draws.count ? *draws.count : draws.most) ? arguments.instanceCount : 0;
    draws.to[index] = arguments;
}

// GpuAccelerationStructureInstanceDesc as Metal has it. A structure's memory starts with Metal's handle of it.
struct Instance { float4 rows[3]; uint idAndMask; uint hitGroupAndFlags; const device ulong* structure; };
struct MetalInstance { packed_float3 columns[4]; uint options, mask, hitGroup, id; uint2 structure; };
struct Instances { const device void* from; device MetalInstance* to; uint pointers; };
kernel void convertInstances(uint index [[thread_position_in_grid]], constant Instances& instances [[buffer(1)]])
{
    const Instance instance = instances.pointers ? *((const device Instance* const device*)instances.from)[index] : ((const device Instance*)instances.from)[index];
    MetalInstance to;
    for (int i = 0; i < 4; i++) to.columns[i] = float3(instance.rows[0][i], instance.rows[1][i], instance.rows[2][i]);
    to.options = instance.hitGroupAndFlags >> 24; // the same bits
    to.hitGroup = instance.hitGroupAndFlags & 0xffffff;
    to.id = instance.idAndMask & 0xffffff;
    to.mask = instance.structure ? instance.idAndMask >> 24 : 0;
    to.structure = instance.structure ? as_type<uint2>(*instance.structure) : uint2(0);
    instances.to[index] = to;
}
)";

static id<MTLLibrary> newLibrary(MetalDevice* metalDevice, NSString* source, NSError** error)
{
    MTL4LibraryDescriptor* descriptor = [MTL4LibraryDescriptor new];
    descriptor.source = source;
    descriptor.options = [MTLCompileOptions new];
    descriptor.options.languageVersion = MTLLanguageVersion4_0;
    // Infinity and NaN are what they are in Vulkan, and shaders can test for them.
    descriptor.options.mathMode = MTLMathModeRelaxed;
    return [metalDevice->compiler newLibraryWithDescriptor:descriptor error:error];
}

static MTL4LibraryFunctionDescriptor* ownFunction(MetalDevice* metalDevice, NSString* name)
{
    std::call_once(metalDevice->ownLibraryOnce, [&]
                   {
                       NSError* error = nil;
                       metalDevice->ownLibrary = newLibrary(metalDevice, @(ownShaders), &error);
                       if (metalDevice->ownLibrary == nil)
                       {
                           report("can't compile the library's own shaders: %s", why(error).c_str());
                       }
                   });
    MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
    function.library = metalDevice->ownLibrary;
    function.name = name;
    return metalDevice->ownLibrary != nil ? function : nil;
}

// A pipeline of the library's own: a vertex shader, and a pixel shader if there is one. nil, having said why,
// if it can't be.
static id<MTLRenderPipelineState> ownDraw(MetalDevice* metalDevice, NSString* vertexName, NSString* pixelName, FORMAT format, uint32_t sampleCount)
{
    const std::string key = std::string(vertexName.UTF8String) + " " + (pixelName != nil ? pixelName.UTF8String : "") + " " + std::to_string(format) + " " + std::to_string(sampleCount);
    std::lock_guard lock(metalDevice->ownPipelinesMutex);
    id<MTLRenderPipelineState> __strong& pipeline = metalDevice->ownDraws[key];
    if (pipeline == nil)
    {
        MTL4RenderPipelineDescriptor* descriptor = [MTL4RenderPipelineDescriptor new];
        descriptor.vertexFunctionDescriptor = ownFunction(metalDevice, vertexName);
        descriptor.fragmentFunctionDescriptor = pixelName != nil ? ownFunction(metalDevice, pixelName) : nil;
        descriptor.rasterizationEnabled = pixelName != nil;
        descriptor.rasterSampleCount = sampleCount;
        if (format != FORMAT_NONE && !isDepth(format))
        {
            descriptor.colorAttachments[0].pixelFormat = formatInfo(format).pixelFormat;
        }
        NSError* error = nil;
        if (descriptor.vertexFunctionDescriptor != nil)
        {
            pipeline = [metalDevice->compiler newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];
            if (pipeline == nil)
            {
                report("can't create a pipeline of the library's own: %s", why(error).c_str());
            }
        }
    }
    return pipeline;
}

// The shader stages, as slang names them.
static const char* stageName(std::string_view stage)
{
    return stage == "vertex"     ? "vertex"
           : stage == "fragment" ? "pixel"
           : stage == "compute"  ? "compute"
           : stage == "mesh"     ? "mesh"
           : stage == "amplification" ? "task"
                                      : "another stage";
}

// An entry point of a shader file.
struct Shader
{
    std::string source;
    std::string function; // what it is called there
    MTLSize threads = { 1, 1, 1 };
};

static bool isWord(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// Finds `entry` in `ir`, by the comments that FinishMetalShader.cmake starts it with; says so if it isn't there.
static bool findShader(ByteSpan ir, std::string_view stage, std::string_view entry, Shader* shader)
{
    if (ir.empty())
    {
        report("can't create a pipeline: the %s shader is empty", stageName(stage));
        return false;
    }
    const std::string_view source(reinterpret_cast<const char*>(ir.data()), ir.size());
    std::string_view rest = source;
    const auto line = [&]
    {
        const size_t end = std::min(rest.find('\n'), rest.size());
        const std::string_view one = rest.substr(0, end);
        rest.remove_prefix(std::min(end + 1, rest.size()));
        return one;
    };
    if (line() != "// NoGraphicsAPI shader for Metal")
    {
        report("can't create a pipeline: the %s shader isn't one that compile_shader (CompileShaders.cmake) made for Metal", stageName(stage));
        return false;
    }

    std::string others;
    while (true)
    {
        char name[256], its[32], inSource[256];
        unsigned x = 1, y = 1, z = 1;
        if (std::sscanf(std::string(line()).c_str(), "// entry %255s %31s %u %u %u %255s", name, its, &x, &y, &z, inSource) != 6)
        {
            report("can't create a pipeline: the shader has no %s entry point \"%s\"%s", stageName(stage), std::string(entry).c_str(), others.c_str());
            return false;
        }
        if (stage == its && entry == name)
        {
            shader->threads = { x, y, z };
            shader->function = inSource;
            break;
        }
        others += std::string(others.empty() ? ", only \"" : ", \"") + name + "\" (" + stageName(its) + ")";
    }

    // Metal keeps the name "main" to itself, so slangc adds a number to it.
    const std::string attribute = std::string("[[") + (stage == "compute" ? "kernel" : std::string(stage)) + "]]";
    for (size_t at = source.find(attribute); at != std::string_view::npos; at = source.find(attribute, at + 1))
    {
        const size_t end = source.find('(', at);
        size_t start = std::min(end, source.size());
        while (start > at && isWord(source[start - 1]))
        {
            start--;
        }
        const std::string_view name = source.substr(start, end - start);
        if (name == shader->function || (shader->function == "main" && name.starts_with("main_")))
        {
            shader->source = source;
            shader->function = name;
            return true;
        }
    }
    report("can't create a pipeline: slangc gave the %s entry point \"%s\" another name", stageName(stage), std::string(entry).c_str());
    return false;
}

// The function for a pipeline, with its samplers in their slots: those of STATIC_SAMPLER are constants that are
// given here, and those of INLINE_SAMPLER numbers in the text (see Sampler.h). nil, having said why, if there is none.
static MTL4FunctionDescriptor* functionOf(MetalDevice* metalDevice, Shader shader)
{
    std::string& source = shader.source;
    const auto number = [&](size_t at, uint64_t* value)
    {
        size_t end = at;
        *value = 0;
        while (end < source.size() && std::isdigit(static_cast<unsigned char>(source[end])))
        {
            *value = *value * 10 + (source[end++] - '0');
        }
        return end;
    };

    MTLFunctionConstantValues* constants = nil;
    constexpr std::string_view declaration = " [[function_constant(";
    for (size_t at = source.find(declaration); at != std::string::npos; at = source.find(declaration, at + 1))
    {
        uint64_t index = 0;
        number(at + declaration.size(), &index);
        // constant ulong fc_x [[function_constant(0)]];
        // constant ulong x = is_function_constant_defined(fc_x) ? fc_x : 5640617247111122947ULL;
        const size_t next = source.find('\n', at);
        const std::string_view line = std::string_view(source).substr(next + 1, source.find('\n', next + 1) - next - 1);
        const size_t colon = line.rfind(" : ");
        uint64_t value = 0;
        if (next == std::string::npos || colon == std::string_view::npos || !line.starts_with("constant ulong "))
        {
            continue;
        }
        number(next + 1 + colon + 3, &value);
        if ((value & STATIC_SAMPLER_MAGIC_MASK) != STATIC_SAMPLER_MAGIC)
        {
            continue;
        }
        const auto slot = samplerSlot(metalDevice, value & ~STATIC_SAMPLER_MAGIC_MASK);
        if (!slot)
        {
            return nil;
        }
        const uint64_t constantValue = *slot;
        constants = constants != nil ? constants : [MTLFunctionConstantValues new];
        [constants setConstantValue:&constantValue type:MTLDataTypeULong atIndex:index];
    }

    for (size_t at = source.find("13"); at != std::string::npos; at = source.find("13", at + 1))
    {
        uint64_t value = 0;
        const size_t end = number(at, &value);
        if ((at > 0 && (isWord(source[at - 1]) || source[at - 1] == '.')) || end == source.size() || source[end] != 'U' || (end + 1 < source.size() && isWord(source[end + 1])) ||
            value > UINT32_MAX || (value & INLINE_SAMPLER_MAGIC_MASK) != INLINE_SAMPLER_MAGIC)
        {
            continue;
        }
        // Without what an inline sampler doesn't have: a bias of 0, and no last mip.
        const auto slot = samplerSlot(metalDevice, (value & 0x7fffff) | (128ull << 23) | (255ull << 39));
        if (!slot)
        {
            return nil;
        }
        source.replace(at, end - at, std::to_string(*slot));
    }

    std::shared_ptr<MetalDevice::Library> library;
    {
        std::lock_guard lock(metalDevice->librariesMutex);
        auto& libraries = metalDevice->libraries;
        const auto found = std::find_if(libraries.begin(), libraries.end(), [&](const auto& other)
                                        { return other->source == source; });
        if (found != libraries.end())
        {
            library = *found;
        }
        else
        {
            library = std::make_shared<MetalDevice::Library>();
            library->source = std::move(source);
            libraries.push_front(library);
            libraries.resize(std::min<size_t>(libraries.size(), 16));
        }
    }
    std::call_once(library->once, [&]
                   {
                       NSError* error = nil;
                       library->library = newLibrary(metalDevice, @(library->source.c_str()), &error);
                       library->problem = why(error);
                   });
    if (library->library == nil)
    {
        report("can't create a pipeline: %s", library->problem.c_str());
        return nil;
    }

    MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
    function.library = library->library;
    function.name = @(shader.function.c_str());
    if (constants == nil)
    {
        return function;
    }
    MTL4SpecializedFunctionDescriptor* specialized = [MTL4SpecializedFunctionDescriptor new];
    specialized.functionDescriptor = function;
    specialized.constantValues = constants;
    return specialized;
}

// (requiredSubgroupSize: Apple's GPUs only have 32.)
GpuPipeline gpuCreateComputePipeline(GpuDevice device, ByteSpan computeIR, const char* entry, uint32_t)
{
    NGAPI_PROFILE("gpu.create_compute_pipeline");
    MetalDevice* metalDevice = device->metalDevice;
    Shader shader;
    if (!findShader(computeIR, "compute", entry, &shader))
    {
        return nullptr;
    }
    @autoreleasepool
    {
        const MTLSize threads = shader.threads;
        MTL4ComputePipelineDescriptor* descriptor = [MTL4ComputePipelineDescriptor new];
        descriptor.label = @(entry);
        descriptor.computeFunctionDescriptor = functionOf(metalDevice, std::move(shader));
        descriptor.requiredThreadsPerThreadgroup = threads;
        if (descriptor.computeFunctionDescriptor == nil)
        {
            return nullptr;
        }
        NSError* error = nil;
        const id<MTLComputePipelineState> compute = [metalDevice->compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];
        if (compute == nil)
        {
            report("can't create a compute pipeline: %s", why(error).c_str());
            return nullptr;
        }
        GpuPipeline pipeline = new GpuPipeline_T{};
        pipeline->device = device;
        pipeline->compute = compute;
        pipeline->threads = threads;
        return pipeline;
    }
}

static MTLBlendOperation blendOperation(BLEND blend)
{
    switch (blend)
    {
    case BLEND_SUBTRACT:
        return MTLBlendOperationSubtract;
    case BLEND_REV_SUBTRACT:
        return MTLBlendOperationReverseSubtract;
    case BLEND_MIN:
        return MTLBlendOperationMin;
    case BLEND_MAX:
        return MTLBlendOperationMax;
    default:
        return MTLBlendOperationAdd;
    }
}

static MTLBlendFactor blendFactor(FACTOR factor)
{
    switch (factor)
    {
    case FACTOR_ZERO:
        return MTLBlendFactorZero;
    case FACTOR_SRC_COLOR:
        return MTLBlendFactorSourceColor;
    case FACTOR_DST_COLOR:
        return MTLBlendFactorDestinationColor;
    case FACTOR_SRC_ALPHA:
        return MTLBlendFactorSourceAlpha;
    case FACTOR_ONE_MINUS_SRC_COLOR:
        return MTLBlendFactorOneMinusSourceColor;
    case FACTOR_ONE_MINUS_DST_COLOR:
        return MTLBlendFactorOneMinusDestinationColor;
    case FACTOR_ONE_MINUS_SRC_ALPHA:
        return MTLBlendFactorOneMinusSourceAlpha;
    case FACTOR_DST_ALPHA:
        return MTLBlendFactorDestinationAlpha;
    case FACTOR_ONE_MINUS_DST_ALPHA:
        return MTLBlendFactorOneMinusDestinationAlpha;
    default:
        return MTLBlendFactorOne;
    }
}

// How a target is blended to: by `blend`, or not at all when there is none or its format can't be, as
// integers can't.
static void setBlend(MTL4RenderPipelineColorAttachmentDescriptor* attachment, const MetalDevice* metalDevice, const ColorTarget& target, const GpuBlendDesc* blend)
{
    const GpuBlendDesc opaque = {};
    const GpuBlendDesc& desc = blend != nullptr ? *blend : opaque;
    const uint8_t writeMask = target.writeMask & desc.colorWriteMask;
    attachment.pixelFormat = formatInfo(target.format).pixelFormat;
    attachment.blendingState = blend != nullptr && (formatFeatures(metalDevice, target.format) & FEATURE_BLEND) ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
    attachment.sourceRGBBlendFactor = blendFactor(desc.srcColorFactor);
    attachment.destinationRGBBlendFactor = blendFactor(desc.dstColorFactor);
    attachment.rgbBlendOperation = blendOperation(desc.colorOp);
    attachment.sourceAlphaBlendFactor = blendFactor(desc.srcAlphaFactor);
    attachment.destinationAlphaBlendFactor = blendFactor(desc.dstAlphaFactor);
    attachment.alphaBlendOperation = blendOperation(desc.alphaOp);
    attachment.writeMask = ((writeMask & 0x1) ? MTLColorWriteMaskRed : 0) | ((writeMask & 0x2) ? MTLColorWriteMaskGreen : 0) |
                           ((writeMask & 0x4) ? MTLColorWriteMaskBlue : 0) | ((writeMask & 0x8) ? MTLColorWriteMaskAlpha : 0);
}

// Leaves it for later. The format too: with only the rest left open, a target that the pixel shader doesn't write
// hangs the GPU (macOS 27.2, M4).
static void leaveBlendOpen(MTL4RenderPipelineColorAttachmentDescriptor* attachment)
{
    attachment.pixelFormat = MTLPixelFormatUnspecialized;
    attachment.blendingState = MTL4BlendStateUnspecialized;
    attachment.sourceRGBBlendFactor = attachment.destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
    attachment.sourceAlphaBlendFactor = attachment.destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
    attachment.rgbBlendOperation = attachment.alphaBlendOperation = MTLBlendOperationUnspecialized;
    attachment.writeMask = MTLColorWriteMaskUnspecialized;
}

static constexpr size_t maxColorTargets = std::size(GpuRenderPassDesc{}.color);

static MTL4RenderPipelineColorAttachmentDescriptorArray* colorAttachments(MTL4PipelineDescriptor* descriptor, bool meshlets)
{
    return meshlets ? static_cast<MTL4MeshRenderPipelineDescriptor*>(descriptor).colorAttachments : static_cast<MTL4RenderPipelineDescriptor*>(descriptor).colorAttachments;
}

static GpuPipeline createGraphicsPipeline(GpuDevice device, ByteSpan vertexIR, bool meshlets, ByteSpan pixelIR, const GpuRasterDesc& desc)
{
    MetalDevice* metalDevice = device->metalDevice;
    if (desc.colorTargets.size() > maxColorTargets)
    {
        report("can't create a pipeline with %zu colour targets: a render pass has at most %zu", desc.colorTargets.size(), maxColorTargets);
        return nullptr;
    }
    if (pixelIR.empty() && !desc.colorTargets.empty())
    {
        report("can't create a pipeline with colour targets but no pixel shader");
        return nullptr;
    }
    if (desc.topology == TOPOLOGY_TRIANGLE_FAN)
    {
        report("can't create a pipeline that draws triangle fans: Metal has none");
        return nullptr;
    }
    Shader vertexShader, pixelShader;
    if (!findShader(vertexIR, meshlets ? "mesh" : "vertex", "main", &vertexShader) || (!pixelIR.empty() && !findShader(pixelIR, "fragment", "main", &pixelShader)))
    {
        return nullptr;
    }
    @autoreleasepool
    {
        auto pipeline = std::make_unique<GpuPipeline_T>();
        pipeline->device = device;
        pipeline->meshlets = meshlets;
        pipeline->threads = vertexShader.threads;
        pipeline->primitive = desc.topology == TOPOLOGY_TRIANGLE_STRIP ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle;
        pipeline->cull = desc.cull == CULL_CCW ? MTLCullModeFront : desc.cull == CULL_CW ? MTLCullModeBack
                                                                                         : MTLCullModeNone; // the front is counter-clockwise
        pipeline->cullAll = desc.cull == CULL_ALL;
        pipeline->sampleCount = std::max<uint32_t>(desc.sampleCount, 1);

        MTL4FunctionDescriptor* vertexFunction = functionOf(metalDevice, std::move(vertexShader));
        MTL4FunctionDescriptor* pixelFunction = pixelIR.empty() || vertexFunction == nil ? nil : functionOf(metalDevice, std::move(pixelShader));
        if (vertexFunction == nil || (pixelFunction == nil && !pixelIR.empty()))
        {
            return nullptr;
        }
        MTL4PipelineDescriptor* descriptor = nil;
        const MTL4AlphaToCoverageState alphaToCoverage = desc.alphaToCoverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
        if (meshlets)
        {
            MTL4MeshRenderPipelineDescriptor* mesh = [MTL4MeshRenderPipelineDescriptor new];
            mesh.meshFunctionDescriptor = vertexFunction;
            mesh.fragmentFunctionDescriptor = pixelFunction;
            mesh.requiredThreadsPerMeshThreadgroup = pipeline->threads;
            mesh.rasterSampleCount = pipeline->sampleCount;
            mesh.alphaToCoverageState = alphaToCoverage;
            descriptor = mesh;
        }
        else
        {
            MTL4RenderPipelineDescriptor* render = [MTL4RenderPipelineDescriptor new];
            render.vertexFunctionDescriptor = vertexFunction;
            render.fragmentFunctionDescriptor = pixelFunction;
            render.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            render.rasterSampleCount = pipeline->sampleCount;
            render.alphaToCoverageState = alphaToCoverage;
            descriptor = render;
        }
        for (size_t i = 0; i < desc.colorTargets.size(); i++)
        {
            MTL4RenderPipelineColorAttachmentDescriptor* attachment = colorAttachments(descriptor, meshlets)[i];
            if (desc.blendState != nullptr || formatInfo(desc.colorTargets[i].format).pixelFormat == MTLPixelFormatInvalid)
            {
                setBlend(attachment, metalDevice, desc.colorTargets[i], desc.blendState);
            }
            else
            {
                leaveBlendOpen(attachment);
            }
        }
        NSError* error = nil;
        pipeline->graphics = [metalDevice->compiler newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error];
        if (pipeline->graphics == nil)
        {
            report("can't create a graphics pipeline: %s", why(error).c_str());
            return nullptr;
        }
        if (desc.blendState == nullptr && !desc.colorTargets.empty())
        {
            pipeline->blendTargets.assign(desc.colorTargets.begin(), desc.colorTargets.end());
            pipeline->descriptor = descriptor;
        }
        return pipeline.release();
    }
}

// The one to draw with: blending by `blend`, if that is up to gpuSetBlendState. nil, having said why, if there is none.
static id<MTLRenderPipelineState> blendedPipeline(GpuPipeline pipeline, const std::optional<GpuBlendDesc>& blend)
{
    if (pipeline->blendTargets.empty())
    {
        return pipeline->graphics;
    }
    uint64_t key = UINT64_MAX;
    if (blend)
    {
        key = blend->colorWriteMask;
        for (const int part : { int(blend->colorOp), int(blend->srcColorFactor), int(blend->dstColorFactor), int(blend->alphaOp), int(blend->srcAlphaFactor), int(blend->dstAlphaFactor) })
        {
            key = (key << 8) | (part & 0xff);
        }
    }
    std::lock_guard lock(pipeline->blendedMutex);
    id<MTLRenderPipelineState> __strong& blended = pipeline->blended[key];
    if (blended == nil)
    {
        MetalDevice* metalDevice = pipeline->device->metalDevice;
        MTL4PipelineDescriptor* descriptor = [pipeline->descriptor copy];
        for (size_t i = 0; i < pipeline->blendTargets.size(); i++)
        {
            setBlend(colorAttachments(descriptor, pipeline->meshlets)[i], metalDevice, pipeline->blendTargets[i], blend ? &*blend : nullptr);
        }
        NSError* error = nil;
        blended = [metalDevice->compiler newRenderPipelineStateBySpecializationWithDescriptor:descriptor pipeline:pipeline->graphics error:&error];
        if (blended == nil)
        {
            report("can't draw with this blend state: %s", why(error).c_str());
        }
    }
    return blended;
}

GpuPipeline gpuCreateGraphicsPipeline(GpuDevice device, ByteSpan vertexIR, ByteSpan pixelIR, GpuRasterDesc desc)
{
    NGAPI_PROFILE("gpu.create_graphics_pipeline");
    return createGraphicsPipeline(device, vertexIR, false, pixelIR, desc);
}

GpuPipeline gpuCreateGraphicsMeshletPipeline(GpuDevice device, ByteSpan meshletIR, ByteSpan pixelIR, GpuRasterDesc desc)
{
    NGAPI_PROFILE("gpu.create_meshlet_pipeline");
    return createGraphicsPipeline(device, meshletIR, true, pixelIR, desc);
}

void gpuFreePipeline(GpuPipeline pipeline)
{
    NGAPI_PROFILE("gpu.free_pipeline");
    @autoreleasepool
    {
        delete pipeline;
    }
}

GpuDepthStencilState gpuCreateDepthStencilState(GpuDepthStencilDesc desc)
{
    return new GpuDepthStencilState_T{ desc };
}

GpuBlendState gpuCreateBlendState(GpuBlendDesc desc)
{
    return new GpuBlendState_T{ desc };
}

void gpuFreeDepthStencilState(GpuDepthStencilState state)
{
    delete state;
}

void gpuFreeBlendState(GpuBlendState state)
{
    delete state;
}

static MTLCompareFunction compareFunction(OP op)
{
    return op <= OP_ALWAYS ? static_cast<MTLCompareFunction>(op) : MTLCompareFunctionAlways;
}
static_assert(OP_NEVER == int(MTLCompareFunctionNever) && OP_LESS == int(MTLCompareFunctionLess) && OP_EQUAL == int(MTLCompareFunctionEqual) &&
              OP_LESS_EQUAL == int(MTLCompareFunctionLessEqual) && OP_GREATER == int(MTLCompareFunctionGreater) && OP_NOT_EQUAL == int(MTLCompareFunctionNotEqual) &&
              OP_GREATER_EQUAL == int(MTLCompareFunctionGreaterEqual) && OP_ALWAYS == int(MTLCompareFunctionAlways));

static MTLStencilOperation stencilOperation(OP op)
{
    switch (op)
    {
    case OP_ZERO:
        return MTLStencilOperationZero;
    case OP_REPLACE:
        return MTLStencilOperationReplace;
    case OP_INCREMENT:
        return MTLStencilOperationIncrementWrap;
    case OP_DECREMENT:
        return MTLStencilOperationDecrementWrap;
    case OP_INCREMENT_CLAMP:
        return MTLStencilOperationIncrementClamp;
    case OP_DECREMENT_CLAMP:
        return MTLStencilOperationDecrementClamp;
    case OP_INVERT:
        return MTLStencilOperationInvert;
    default:
        return MTLStencilOperationKeep;
    }
}

// Metal's object for what of a depth-stencil state isn't set by itself. Without what the render pass has no target for.
static id<MTLDepthStencilState> depthStencilState(MetalDevice* metalDevice, const GpuDepthStencilDesc& desc, bool hasDepth, bool hasStencil)
{
    const bool depth = hasDepth && desc.depthMode != DEPTH_UNDEFINED;
    const bool stencil = hasStencil && desc.stencilTest;
    const MTLCompareFunction test = depth && (desc.depthMode & DEPTH_READ) ? compareFunction(desc.depthTest) : MTLCompareFunctionAlways;
    const bool write = depth && (desc.depthMode & DEPTH_WRITE);
    uint64_t key = test | (write ? 8 : 0);
    if (stencil)
    {
        key = (key << 1 | 1) << 8 | desc.stencilReadMask;
        key = key << 8 | desc.stencilWriteMask;
        for (const Stencil* side : { &desc.stencilFront, &desc.stencilBack })
        {
            for (const OP op : { side->test, side->failOp, side->passOp, side->depthFailOp })
            {
                key = key << 4 | (op & 15);
            }
        }
    }
    std::lock_guard lock(metalDevice->depthStencilMutex);
    id<MTLDepthStencilState> __strong& state = metalDevice->depthStencilStates[key];
    if (state == nil)
    {
        MTLDepthStencilDescriptor* descriptor = [MTLDepthStencilDescriptor new];
        descriptor.depthCompareFunction = test;
        descriptor.depthWriteEnabled = write;
        if (stencil)
        {
            const auto side = [&](const Stencil& from)
            {
                MTLStencilDescriptor* to = [MTLStencilDescriptor new];
                to.stencilCompareFunction = compareFunction(from.test);
                to.stencilFailureOperation = stencilOperation(from.failOp);
                to.depthFailureOperation = stencilOperation(from.depthFailOp);
                to.depthStencilPassOperation = stencilOperation(from.passOp);
                to.readMask = desc.stencilReadMask;
                to.writeMask = desc.stencilWriteMask;
                return to;
            };
            descriptor.frontFaceStencil = side(desc.stencilFront);
            descriptor.backFaceStencil = side(desc.stencilBack);
        }
        state = [metalDevice->device newDepthStencilStateWithDescriptor:descriptor];
    }
    return state;
}

GpuQueue gpuCreateQueue(GpuDevice device, QUEUE kind)
{
    return new GpuQueue_T{ &device->metalDevice->queues[kind], device, kind };
}

void gpuDestroyQueue(GpuQueue queue)
{
    delete queue;
}

// For pools whose command buffers the GPU is done with, or never got.
static void recycleCommandPools(MetalDevice* metalDevice, DeviceQueue* queue, std::vector<CommandPool> pools)
{
    for (CommandPool& pool : pools)
    {
        [pool.allocator reset];
        pool.chunk = 0;
        pool.used = 0;
        pool.heaps.clear();
    }
    std::lock_guard lock(metalDevice->poolFreeListMutex);
    std::move(pools.begin(), pools.end(), std::back_inserter(queue->freePools));
}

GpuCommandBuffer gpuStartCommandRecording(GpuQueue queue)
{
    MetalDevice* metalDevice = queue->device->metalDevice;
    @autoreleasepool
    {
        CommandPool pool;
        {
            std::lock_guard lock(metalDevice->poolFreeListMutex);
            if (!queue->queue->freePools.empty())
            {
                pool = std::move(queue->queue->freePools.back());
                queue->queue->freePools.pop_back();
            }
        }
        if (pool.allocator == nil)
        {
            pool.allocator = [metalDevice->device newCommandAllocator];
            pool.commandBuffer = [metalDevice->device newCommandBuffer];
            MTL4ArgumentTableDescriptor* descriptor = [MTL4ArgumentTableDescriptor new];
            descriptor.maxBufferBindCount = 2;
            NSError* error = nil;
            pool.arguments = [metalDevice->device newArgumentTableWithDescriptor:descriptor error:&error];
            if (pool.allocator == nil || pool.commandBuffer == nil || pool.arguments == nil)
            {
                report("can't start a command buffer: %s", why(error).c_str());
                return nullptr;
            }
        }
        auto cb = new GpuCommandBuffer_T{};
        cb->commandBuffer = pool.commandBuffer;
        cb->device = queue->device;
        cb->queue = queue->queue;
        cb->kind = queue->kind;
        cb->pool = std::move(pool);
        cb->heaps = metalDevice->noTextureHeap;
        cb->passedOn.fill(everyStage); // what the command buffer before this one passes on isn't known yet
        [cb->commandBuffer beginCommandBufferWithAllocator:cb->pool.allocator];
        [cb->pool.arguments setAddress:cb->heaps atIndex:0];
        return cb;
    }
}

// Whether the command buffer's queue does what `needed` does; says so if not. By the kind of queue that was
// asked for, so that a mistake shows here too, where all of Metal's queues do everything.
static bool runsOn(GpuCommandBuffer cb, QUEUE needed, const char* function)
{
    if (cb->kind <= needed)
    {
        return true;
    }
    report("%s does nothing: a %s queue can't do that", function, cb->kind == QUEUE_COMPUTE ? "compute" : "transfer");
    return false;
}

// For what would end the render pass it is in.
static bool outsideRenderPass(GpuCommandBuffer cb, const char* function)
{
    if (cb->targetSize.x != 0)
    {
        report("%s does nothing inside a render pass", function);
    }
    return cb->targetSize.x == 0;
}

// Memory for what the library tells a shader, until the GPU is done with the command buffer. Null, having said why, if
// there is none left.
static void* tell(GpuCommandBuffer cb, size_t bytes, uint64_t* address)
{
    CommandPool& pool = cb->pool;
    bytes = (bytes + 31) & ~size_t(31);
    while (pool.chunk < pool.chunks.size() && pool.used + bytes > pool.chunks[pool.chunk].size)
    {
        pool.chunk++;
        pool.used = 0;
    }
    if (pool.chunk == pool.chunks.size())
    {
        const size_t size = std::max<size_t>(bytes, 64 << 10);
        void* memory = gpuMallocHidden(cb->device->metalDevice, size, 256, MEMORY_DEFAULT);
        if (memory == nullptr)
        {
            return nullptr;
        }
        pool.chunks.push_back({ static_cast<uint8_t*>(memory), reinterpret_cast<uint64_t>(gpuHostToDevicePointer(cb->device, memory)), size });
    }
    const CommandPool::Chunk& chunk = pool.chunks[pool.chunk];
    void* ptr = chunk.ptr + pool.used;
    *address = chunk.address + pool.used;
    pool.used += bytes;
    return ptr;
}

template <typename T>
static bool tellShader(GpuCommandBuffer cb, const T& data)
{
    uint64_t address = 0;
    void* memory = tell(cb, sizeof(T), &address);
    if (memory != nullptr)
    {
        memcpy(memory, &data, sizeof(T));
        [cb->pool.arguments setAddress:address atIndex:1];
    }
    return memory != nullptr;
}

static id<MTL4CommandEncoder> openEncoder(GpuCommandBuffer cb)
{
    return cb->compute != nil ? static_cast<id<MTL4CommandEncoder>>(cb->compute) : cb->render;
}

static void endEncoder(GpuCommandBuffer cb)
{
    if (const id<MTL4CommandEncoder> encoder = openEncoder(cb))
    {
        for (size_t i = 0; i < cb->markers.size(); i++)
        {
            [encoder popDebugGroup];
        }
        [encoder endEncoding];
        cb->compute = nil;
        cb->render = nil;
    }
}

// Markers are of an encoder, so each has those that are open.
static void startedEncoder(GpuCommandBuffer cb)
{
    for (NSString* marker : cb->markers)
    {
        [openEncoder(cb) pushDebugGroup:marker];
    }
    cb->stateChanged = true;
}

static id<MTL4ComputeCommandEncoder> computeEncoder(GpuCommandBuffer cb)
{
    if (cb->compute == nil)
    {
        endEncoder(cb);
        cb->compute = [cb->commandBuffer computeCommandEncoder];
        [cb->compute setArgumentTable:cb->pool.arguments];
        startedEncoder(cb);
    }
    return cb->compute;
}

static id<MTL4RenderCommandEncoder> renderEncoder(GpuCommandBuffer cb, MTL4RenderPassDescriptor* descriptor)
{
    endEncoder(cb);
    cb->render = [cb->commandBuffer renderCommandEncoderWithDescriptor:descriptor];
    [cb->render setArgumentTable:cb->pool.arguments atStages:MTLRenderStageVertex | MTLRenderStageMesh | MTLRenderStageFragment];
    [cb->render setFrontFacingWinding:MTLWindingCounterClockwise];
    startedEncoder(cb);
    return cb->render;
}

static constexpr MTL4VisibilityOptions visible = MTL4VisibilityOptionDevice;

// What comes later in `after` waits for all so far in `before`. That takes up to three of Metal's: for what comes
// in other encoders, and in this one for what was in others and in it.
static void wait(GpuCommandBuffer cb, MTLStages before, MTLStages after, MTL4VisibilityOptions visibility = visible)
{
    if (cb->targetSize.x != 0)
    {
        // Pixels can't be waited for in a pass.
        constexpr MTLStages geometry = MTLStageVertex | MTLStageObject | MTLStageMesh;
        if (cb->render != nil && (before & geometry) && (after & (geometry | MTLStageFragment)))
        {
            [cb->render barrierAfterEncoderStages:before & geometry beforeEncoderStages:after & (geometry | MTLStageFragment) visibilityOptions:visibility];
        }
        return;
    }
    const id<MTL4CommandEncoder> encoder = openEncoder(cb) != nil ? openEncoder(cb) : computeEncoder(cb);
    [encoder barrierAfterStages:before beforeQueueStages:after visibilityOptions:visibility];
    const MTLStages own = cb->compute != nil ? after & computeStages : 0;
    if (own != 0)
    {
        [encoder barrierAfterQueueStages:before beforeStages:own visibilityOptions:visibility];
        if (before & computeStages)
        {
            [encoder barrierAfterEncoderStages:before & computeStages beforeEncoderStages:own visibilityOptions:visibility];
        }
    }
}

// Before every command that uses memory, which it does in `stages`. With NGAPI_FULL_BARRIERS it then waits for all
// that came before it on the queue, to find out whether the app lacks a barrier (docs/synchronization.md). Not draws.
static void beforeWork(GpuCommandBuffer cb, MTLStages stages)
{
    // Only those that do get work: what comes later waits for these, and so for what they wait for.
    for (size_t i = 0; i < std::size(stageList); i++)
    {
        if (stages & stageList[i])
        {
            cb->passedOn[i] = 0;
        }
    }
    if (cb->device->metalDevice->fullBarriers && cb->targetSize.x == 0)
    {
        wait(cb, everyStage, everyStage, MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);
    }
}

// Takes back what the queue's submissions that are done used, and returns their pools (recycleCommandPools). With
// submitMutex held.
static std::vector<CommandPool> takeFinished(MetalDevice* metalDevice, DeviceQueue* queue)
{
    std::vector<CommandPool> pools;
    if (metalDevice->loss->lost)
    {
        return pools; // which are left alone
    }
    const uint64_t done = queue->progress.signaledValue;
    while (!queue->inUse.empty() && queue->inUse.front().until <= done)
    {
        queue->inUse.front().pool.heaps.clear(); // already here, so that no other thread sees them in use
        pools.push_back(std::move(queue->inUse.front().pool));
        queue->inUse.pop_front();
    }
    return pools;
}

// For all queues, to use it again.
static void takeBackFinished(MetalDevice* metalDevice)
{
    for (DeviceQueue& queue : metalDevice->queues)
    {
        std::vector<CommandPool> pools;
        {
            std::lock_guard lock(metalDevice->submitMutex);
            pools = takeFinished(metalDevice, &queue);
        }
        recycleCommandPools(metalDevice, &queue, std::move(pools));
    }
}

// Whether a command buffer uses the texture heap that the GPU isn't done with, or hasn't got yet; says so if one
// does. Other memory stays in its pool when it is freed, but a heap is gone then. A lost device does nothing any more.
static bool isHeapInUse(MetalDevice* metalDevice, uint64_t address)
{
    takeBackFinished(metalDevice);
    std::string name;
    {
        std::shared_lock lock(metalDevice->allocationsMutex);
        const auto heap = metalDevice->liveDescriptors.find(address);
        if (metalDevice->loss->lost || heap == metalDevice->liveDescriptors.end() || heap->second.use_count() == 1)
        {
            return false;
        }
        name = heap->second->name;
    }
    report("gpuFree does nothing: the GPU isn't done with a command buffer that uses the texture heap%s", name.empty() ? "" : (" \"" + name + "\"").c_str());
    return true;
}

// Waits on the CPU until the event is there, for up to `timeout` nanoseconds. Not for a lost device, which may never get
// it there.
static bool waitForEvent(MetalDevice* metalDevice, id<MTLSharedEvent> event, uint64_t value, uint64_t timeout = UINT64_MAX)
{
    const auto start = std::chrono::steady_clock::now();
    while (event.signaledValue < value)
    {
        const uint64_t waited = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        if (metalDevice->loss->lost || waited >= timeout)
        {
            return false;
        }
        [event waitUntilSignaledValue:value timeoutMS:std::clamp<uint64_t>((timeout - waited) / 1000000, 1, 100)];
    }
    return true;
}

// Waits for everything on every queue.
static void waitForDevice(MetalDevice* metalDevice)
{
    for (DeviceQueue& queue : metalDevice->queues)
    {
        uint64_t submitted = 0;
        {
            std::lock_guard lock(metalDevice->submitMutex);
            submitted = queue.submitted;
        }
        waitForEvent(metalDevice, queue.progress, submitted);
    }
    takeBackFinished(metalDevice);
}

// What comes after the last command: gpuWriteTimestamp's times are written where they go.
static void endRecording(GpuCommandBuffer cb)
{
    endEncoder(cb);
    for (uint32_t i = 0; i < cb->timestamps.size(); i++)
    {
        [cb->commandBuffer resolveCounterHeap:cb->pool.timestamps[i / timestampsPerHeap]
                                    withRange:NSMakeRange(i % timestampsPerHeap, 1)
                                   intoBuffer:MTL4BufferRangeMake(reinterpret_cast<uint64_t>(cb->timestamps[i]), sizeof(uint64_t))
                                    waitFence:nil
                                  updateFence:nil];
    }
    [cb->commandBuffer endCommandBuffer];
}

RESULT gpuSubmit(GpuQueue gpuQueue, Span<GpuCommandBuffer> commandBuffers, GpuSemaphore semaphore, uint64_t value)
{
    NGAPI_PROFILE("gpu.submit");
    MetalDevice* metalDevice = gpuQueue->device->metalDevice;
    DeviceQueue* queue = gpuQueue->queue;
    @autoreleasepool
    {
        const bool otherKind = std::any_of(commandBuffers.begin(), commandBuffers.end(), [&](GpuCommandBuffer cb)
                                           { return cb->kind != gpuQueue->kind; });
        std::vector<id<MTL4CommandBuffer>> metalBuffers;
        std::vector<CommandPool> pools;
        for (GpuCommandBuffer cb : commandBuffers)
        {
            endRecording(cb);
            if (otherKind)
            {
                recycleCommandPools(metalDevice, cb->queue, { std::move(cb->pool) });
            }
            else
            {
                metalBuffers.push_back(cb->commandBuffer);
                pools.push_back(std::move(cb->pool));
            }
            delete cb; // the pool lives until the submission is done
        }
        if (otherKind)
        {
            report("work not submitted: a command buffer was started on another kind of queue");
            return RESULT_FAILURE;
        }

        MTL4CommitOptions* options = [MTL4CommitOptions new];
        const std::shared_ptr<Loss> loss = metalDevice->loss;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            if (feedback.error != nil)
            {
                std::lock_guard lock(loss->mutex);
                if (loss->why.empty())
                {
                    loss->why = why(feedback.error);
                }
                loss->lost = true;
            }
        }];

        std::vector<CommandPool> finished;
        {
            std::lock_guard lock(metalDevice->submitMutex);
            finished = takeFinished(metalDevice, queue);
            const uint64_t progress = queue->submitted + 1;
            for (CommandPool& pool : pools)
            {
                queue->inUse.push_back({ progress, std::move(pool) });
            }
            if (!loss->lost)
            {
                for (const DeviceQueue::Wait& wait : queue->waits)
                {
                    [queue->queue waitForEvent:wait.event value:wait.value];
                }
                queue->waits.clear();
                if (!metalBuffers.empty())
                {
                    // Metal's barriers should be enough here, but without this a dispatch now and then read what the
                    // last submission hadn't written yet (macOS 27.2, M4). The cause is not known. It also happened with
                    // barriers between all stages, and with command allocators reused three submissions later.
                    // To repeat it, take this out, build with ThreadSanitizer, and run this some 10 times with nothing
                    // else on the GPU: test_stress --seconds 3 --without streaming --without pipelines
                    [queue->queue waitForEvent:queue->progress value:queue->submitted];
                    [queue->queue commit:metalBuffers.data() count:metalBuffers.size() options:options];
                }
                // Who waits for the semaphore has to find the work done (takeFinished), so `progress` comes before it.
                [queue->queue signalEvent:queue->progress value:progress];
                [queue->queue signalEvent:semaphore->event value:value];
                queue->submitted = progress;
                semaphore->submitted = std::max(semaphore->submitted, value);
            }
        }
        recycleCommandPools(metalDevice, queue, std::move(finished));
        if (loss->lost)
        {
            reportLost(metalDevice);
            return RESULT_FAILURE;
        }
        return RESULT_SUCCESS;
    }
}

GpuSemaphore gpuCreateSemaphore(GpuDevice device, uint64_t initValue)
{
    const id<MTLSharedEvent> event = [device->metalDevice->device newSharedEvent];
    if (event == nil)
    {
        report("can't create a semaphore: there is no memory left");
        return nullptr;
    }
    event.signaledValue = initValue;
    return new GpuSemaphore_T{ event, device, initValue };
}

RESULT gpuWaitSemaphore(GpuSemaphore sema, uint64_t value, uint64_t timeout)
{
    NGAPI_PROFILE("gpu.wait");
    MetalDevice* metalDevice = sema->device->metalDevice;
    @autoreleasepool
    {
        const bool there = waitForEvent(metalDevice, sema->event, value, timeout);
        if (there)
        {
            takeBackFinished(metalDevice); // as something is done
        }
        if (metalDevice->loss->lost)
        {
            reportLost(metalDevice); // so what it waited for isn't there
            return RESULT_FAILURE;
        }
        return there ? RESULT_SUCCESS : RESULT_FAILURE;
    }
}

RESULT gpuWaitSemaphore(GpuQueue queue, GpuSemaphore sema, uint64_t value)
{
    std::lock_guard lock(sema->device->metalDevice->submitMutex);
    // Waiting for what is still to be submitted would work between two queues, but where
    // both are the same one it would never end.
    if (sema->submitted < value)
    {
        report("the queue doesn't wait: nothing submitted so far gets the semaphore to %llu, only to %llu",
               static_cast<unsigned long long>(value), static_cast<unsigned long long>(sema->submitted));
        return RESULT_FAILURE;
    }
    queue->queue->waits.push_back({ sema->event, value });
    return RESULT_SUCCESS;
}

void gpuDestroySemaphore(GpuSemaphore sema)
{
    MetalDevice* metalDevice = sema->device->metalDevice;
    {
        std::lock_guard lock(metalDevice->submitMutex);
        for (DeviceQueue& queue : metalDevice->queues)
        {
            // Of a queue that nothing was submitted to since.
            std::erase_if(queue.waits, [&](const DeviceQueue::Wait& wait)
                          { return wait.event == sema->event; });
        }
    }
    delete sema;
}

void gpuMemCpy(GpuCommandBuffer cb, void* destGpu, void* srcGpu, uint64_t size)
{
    if (!outsideRenderPass(cb, "gpuMemCpy") || size == 0)
    {
        return;
    }
    MetalDevice* metalDevice = cb->device->metalDevice;
    const Allocation src = metalDevice->findAllocation(srcGpu);
    const Allocation dst = metalDevice->findAllocation(destGpu);
    if (src.buffer == nil || dst.buffer == nil)
    {
        report("gpuMemCpy does nothing: that isn't a GPU pointer from gpuMalloc");
        return;
    }
    @autoreleasepool
    {
        beforeWork(cb, MTLStageBlit);
        [computeEncoder(cb) copyFromBuffer:src.buffer
                              sourceOffset:reinterpret_cast<uint64_t>(srcGpu) - src.address
                                  toBuffer:dst.buffer
                         destinationOffset:reinterpret_cast<uint64_t>(destGpu) - dst.address
                                      size:size];
    }
}

// Whether the command buffer's queue can copy the texture; says so if not. As with Vulkan, whose other queues can't.
static bool copiesOn(GpuCommandBuffer cb, GpuTexture texture, void* ptrGpu)
{
    if (cb->kind == QUEUE_GRAPHICS)
    {
        return true;
    }
    if (texture->swapchain || isDepth(texture->desc.format))
    {
        report("texture not copied: only the graphics queue can copy %s", texture->swapchain ? "swapchain images" : "depth");
        return false;
    }
    if (reinterpret_cast<uintptr_t>(ptrGpu) % 4 != 0)
    {
        report("texture not copied: except on the graphics queue, the memory has to start at a multiple of 4 bytes");
        return false;
    }
    return true;
}

static void copyTexture(GpuCommandBuffer cb, void* ptrGpu, GpuTexture texture, GpuTextureRegion region, const GpuTextureLayout& layout, bool toTexture)
{
    if (!outsideRenderPass(cb, toTexture ? "gpuCopyToTexture" : "gpuCopyFromTexture"))
    {
        return;
    }
    const GpuTextureDesc& desc = texture->desc;
    const FormatInfo& format = formatInfo(desc.format);
    if (!completeRegion(desc, &region))
    {
        const uint3 size = gpuMipDimensions(desc.dimensions, region.mip);
        report("texture not copied: the region isn't inside the texture (mip %u of %u is %u x %u x %u, in %u layers)",
               region.mip, desc.mipCount, size.x, size.y, size.z, desc.layerCount);
        return;
    }
    const uint32_t row = blockCount(region.size.x, format) * format.blockBytes;
    const uint32_t rowPitch = layout.rowPitch != 0 ? layout.rowPitch : row;
    const uint32_t slice = blockCount(region.size.y, format) * rowPitch;
    const uint32_t slicePitch = layout.slicePitch != 0 ? layout.slicePitch : slice;
    if (rowPitch < row || rowPitch % format.blockBytes != 0 || slicePitch < slice || slicePitch % rowPitch != 0)
    {
        report("texture not copied: with this region and format, rowPitch must be a multiple of %u bytes, at least %u, and slicePitch a multiple of rowPitch, at least %u",
               format.blockBytes, row, slice);
        return;
    }
    if (!copiesOn(cb, texture, ptrGpu))
    {
        return;
    }
    const Allocation memory = cb->device->metalDevice->findAllocation(ptrGpu);
    if (memory.buffer == nil)
    {
        report("texture not copied: that isn't a GPU pointer from gpuMalloc");
        return;
    }
    @autoreleasepool
    {
        beforeWork(cb, MTLStageBlit);
        const id<MTL4ComputeCommandEncoder> encoder = computeEncoder(cb);
        const MTLOrigin origin = { region.offset.x, region.offset.y, region.offset.z };
        const MTLSize size = { region.size.x, region.size.y, region.size.z };
        const MTLBlitOption options = hasStencil(desc.format) ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
        for (uint32_t i = 0; i < region.layerCount; i++)
        {
            const uint64_t offset = reinterpret_cast<uint64_t>(ptrGpu) - memory.address + uint64_t(i) * slicePitch;
            if (toTexture)
            {
                [encoder copyFromBuffer:memory.buffer
                           sourceOffset:offset
                      sourceBytesPerRow:rowPitch
                    sourceBytesPerImage:slicePitch
                             sourceSize:size
                              toTexture:texture->texture
                       destinationSlice:region.baseLayer + i
                       destinationLevel:region.mip
                      destinationOrigin:origin
                                options:options];
            }
            else
            {
                [encoder copyFromTexture:texture->texture
                             sourceSlice:region.baseLayer + i
                             sourceLevel:region.mip
                            sourceOrigin:origin
                              sourceSize:size
                                toBuffer:memory.buffer
                       destinationOffset:offset
                  destinationBytesPerRow:rowPitch
                destinationBytesPerImage:slicePitch
                                 options:options];
            }
        }
    }
}

void gpuCopyToTexture(GpuCommandBuffer cb, void* srcGpu, GpuTexture texture, GpuTextureRegion region, GpuTextureLayout layout)
{
    copyTexture(cb, srcGpu, texture, region, layout, true);
}

void gpuCopyFromTexture(GpuCommandBuffer cb, void* destGpu, GpuTexture texture, GpuTextureRegion region, GpuTextureLayout layout)
{
    copyTexture(cb, destGpu, texture, region, layout, false);
}

static void setTarget(MTLRenderPassAttachmentDescriptor* attachment, const GpuTextureSlice& slice, LOAD_OP loadOp, STORE_OP storeOp)
{
    const bool has3D = slice.texture->desc.type == TEXTURE_3D;
    attachment.texture = slice.texture->texture;
    attachment.level = slice.mip;
    attachment.slice = has3D ? 0 : slice.layer;
    attachment.depthPlane = has3D ? slice.layer : 0;
    attachment.loadAction = loadOp == LOAD_OP_LOAD ? MTLLoadActionLoad : loadOp == LOAD_OP_CLEAR ? MTLLoadActionClear
                                                                                                 : MTLLoadActionDontCare;
    attachment.storeAction = storeOp == STORE_OP_STORE ? MTLStoreActionStore : MTLStoreActionDontCare;
}

// A render pass of the library's own, which draws one triangle over `scissor` of a target. It can set the stencil too.
static void drawOver(GpuCommandBuffer cb, const GpuTextureSlice& to, const MTLScissorRect& scissor, NSString* pixelName, std::optional<uint8_t> stencil = std::nullopt)
{
    const GpuTextureDesc& desc = to.texture->desc;
    const uint3 size = gpuMipDimensions(desc.dimensions, to.mip);
    const bool all = scissor.x == 0 && scissor.y == 0 && scissor.width == size.x && scissor.height == size.y;
    const id<MTLRenderPipelineState> pipeline = ownDraw(cb->device->metalDevice, @"cover", pixelName, desc.format, desc.sampleCount);
    if (pipeline == nil)
    {
        return;
    }
    MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
    if (isDepth(desc.format))
    {
        setTarget(pass.depthAttachment, to, all ? LOAD_OP_DONT_CARE : LOAD_OP_LOAD, STORE_OP_STORE);
        if (hasStencil(desc.format))
        {
            setTarget(pass.stencilAttachment, to, LOAD_OP_LOAD, STORE_OP_STORE);
        }
    }
    else
    {
        setTarget(pass.colorAttachments[0], to, all ? LOAD_OP_DONT_CARE : LOAD_OP_LOAD, STORE_OP_STORE);
    }
    const id<MTL4RenderCommandEncoder> encoder = renderEncoder(cb, pass);
    [encoder setRenderPipelineState:pipeline];
    [encoder setScissorRect:scissor];
    if (isDepth(desc.format))
    {
        const Stencil replace = { .test = OP_ALWAYS, .passOp = OP_REPLACE };
        const GpuDepthStencilDesc writeAll = { .depthMode = DEPTH_WRITE, .stencilTest = stencil.has_value(), .stencilFront = replace, .stencilBack = replace };
        [encoder setDepthStencilState:depthStencilState(cb->device->metalDevice, writeAll, true, hasStencil(desc.format))];
        [encoder setStencilReferenceValue:stencil.value_or(0)];
    }
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

void gpuBlitTexture(GpuCommandBuffer cb, GpuTexture destTexture, GpuTexture srcTexture, GpuTextureRegion destRegion, GpuTextureRegion srcRegion, FILTER filter)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuBlitTexture") || !outsideRenderPass(cb, "gpuBlitTexture"))
    {
        return;
    }
    MetalDevice* metalDevice = cb->device->metalDevice;
    const GpuTextureDesc& src = srcTexture->desc;
    const GpuTextureDesc& dest = destTexture->desc;
    const uint32_t srcFeatures = formatFeatures(metalDevice, src.format);
    if (!(srcFeatures & FEATURE_READ) || !(formatFeatures(metalDevice, dest.format) & (FEATURE_DRAW | FEATURE_DEPTH)) ||
        isSignedInteger(src.format) != isSignedInteger(dest.format) || isUnsignedInteger(src.format) != isUnsignedInteger(dest.format))
    {
        report("texture not blitted: the device can't blit from %s to %s", formatInfo(src.format).name, formatInfo(dest.format).name);
        return;
    }
    if (src.format != dest.format && (isDepth(src.format) || isDepth(dest.format)))
    {
        report("texture not blitted: depth can only be blitted to the same format, not from %s to %s", formatInfo(src.format).name, formatInfo(dest.format).name);
        return;
    }

    // Left out, the layers are as many as both have.
    const bool matchLayers = srcRegion.layerCount == ALL_LAYERS || destRegion.layerCount == ALL_LAYERS;
    if (!completeRegion(src, &srcRegion) || !completeRegion(dest, &destRegion))
    {
        report("texture not blitted: a region isn't inside its texture");
        return;
    }
    if (matchLayers)
    {
        srcRegion.layerCount = destRegion.layerCount = std::min(srcRegion.layerCount, destRegion.layerCount);
    }

    @autoreleasepool
    {
        const bool sameSize = srcRegion.size.x == destRegion.size.x && srcRegion.size.y == destRegion.size.y && srcRegion.size.z == destRegion.size.z;
        const bool copies = sameSize && src.format == dest.format && !hasStencil(src.format);
        beforeWork(cb, copies ? MTLStageBlit : MTLStageFragment);
        if (copies)
        {
            // Nothing to scale or convert
            const id<MTL4ComputeCommandEncoder> encoder = computeEncoder(cb);
            for (uint32_t i = 0; i < destRegion.layerCount; i++)
            {
                [encoder copyFromTexture:srcTexture->texture
                             sourceSlice:srcRegion.baseLayer + i
                             sourceLevel:srcRegion.mip
                            sourceOrigin:{ srcRegion.offset.x, srcRegion.offset.y, srcRegion.offset.z }
                              sourceSize:{ srcRegion.size.x, srcRegion.size.y, srcRegion.size.z }
                               toTexture:destTexture->texture
                        destinationSlice:destRegion.baseLayer + i
                        destinationLevel:destRegion.mip
                       destinationOrigin:{ destRegion.offset.x, destRegion.offset.y, destRegion.offset.z }];
            }
            return;
        }

        const bool from3D = src.type == TEXTURE_3D;
        const bool to3D = dest.type == TEXTURE_3D;
        const id<MTLTexture> view = viewOf(srcTexture, { .type = from3D ? TEXTURE_3D : TEXTURE_2D_ARRAY,
                                                         .format = src.format,
                                                         .baseMip = srcRegion.mip,
                                                         .mipCount = 1,
                                                         .baseLayer = 0,
                                                         .layerCount = src.layerCount });
        if (view == nil)
        {
            report("texture not blitted: there is no memory left");
            return;
        }
        const char* kind = isDepth(src.format) ? "Depth" : isSignedInteger(src.format) ? "Int" : isUnsignedInteger(src.format) ? "Uint" : "Float";
        NSString* pixelName = [NSString stringWithFormat:@"blit%s%s", kind, from3D ? "3D" : "2D"];
        const uint3 whole = gpuMipDimensions(src.dimensions, srcRegion.mip);
        const uint32_t count = to3D ? destRegion.size.z : destRegion.layerCount;
        for (uint32_t i = 0; i < count; i++)
        {
            struct // Blit, in ownShaders
            {
                MTLResourceID from;
                uint32_t layer, linear;
                float2 destOffset, scale, offset, size, whole;
                float z, depth;
            } blit = {};
            const float slices = static_cast<float>(srcRegion.size.z) / static_cast<float>(destRegion.size.z);
            const float z = static_cast<float>(srcRegion.offset.z) + ((to3D ? static_cast<float>(i) : 0.0f) + 0.5f) * slices;
            blit.from = view.gpuResourceID;
            blit.layer = from3D ? std::min(static_cast<uint32_t>(z), srcRegion.offset.z + srcRegion.size.z - 1) : srcRegion.baseLayer + (to3D ? 0 : i);
            blit.linear = filter == FILTER_LINEAR && (srcFeatures & FEATURE_FILTER);
            blit.destOffset = { static_cast<float>(destRegion.offset.x), static_cast<float>(destRegion.offset.y) };
            blit.scale = { static_cast<float>(srcRegion.size.x) / static_cast<float>(destRegion.size.x), static_cast<float>(srcRegion.size.y) / static_cast<float>(destRegion.size.y) };
            blit.offset = { static_cast<float>(srcRegion.offset.x), static_cast<float>(srcRegion.offset.y) };
            blit.size = { static_cast<float>(srcRegion.size.x), static_cast<float>(srcRegion.size.y) };
            blit.whole = { static_cast<float>(whole.x), static_cast<float>(whole.y) };
            blit.z = z;
            blit.depth = static_cast<float>(whole.z);
            if (!tellShader(cb, blit))
            {
                return;
            }
            const uint16_t layer = static_cast<uint16_t>(to3D ? destRegion.offset.z + i : destRegion.baseLayer + i);
            drawOver(cb, { destTexture, destRegion.mip, layer }, { destRegion.offset.x, destRegion.offset.y, destRegion.size.x, destRegion.size.y }, pixelName);
        }
    }
}

void gpuSetActiveTextureHeapPtr(GpuCommandBuffer cb, void* ptrGpu)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuSetActiveTextureHeapPtr"))
    {
        return;
    }
    MetalDevice* metalDevice = cb->device->metalDevice;
    const Allocation alloc = metalDevice->findAllocation(ptrGpu);
    if (!alloc.descriptors)
    {
        report("gpuSetActiveTextureHeapPtr does nothing: that isn't a device address in MEMORY_DESCRIPTOR");
        return;
    }
    // Any entry would do for Metal. This is so that what works here does elsewhere.
    constexpr uint64_t alignment = 64;
    if (reinterpret_cast<uint64_t>(ptrGpu) % alignment != 0)
    {
        report("gpuSetActiveTextureHeapPtr does nothing: the heap has to start at a multiple of %llu bytes", static_cast<unsigned long long>(alignment));
        return;
    }
    {
        std::shared_lock lock(metalDevice->allocationsMutex);
        const auto heap = metalDevice->liveDescriptors.find(alloc.address);
        if (heap != metalDevice->liveDescriptors.end() && std::find(cb->pool.heaps.begin(), cb->pool.heaps.end(), heap->second) == cb->pool.heaps.end())
        {
            cb->pool.heaps.push_back(heap->second);
        }
    }
    uint64_t address = 0;
    if (auto heaps = static_cast<uint64_t*>(tell(cb, 2 * sizeof(uint64_t), &address)))
    {
        heaps[0] = reinterpret_cast<uint64_t>(ptrGpu);
        heaps[1] = metalDevice->samplerHeapAddress;
        cb->heaps = address;
        [cb->pool.arguments setAddress:address atIndex:0];
    }
}

static MTLStages metalStages(STAGE stage)
{
    switch (stage)
    {
    case STAGE_TRANSFER:
        return MTLStageBlit | MTLStageFragment; // blits can be draws
    case STAGE_COMPUTE:
        return MTLStageDispatch;
    case STAGE_RASTER_COLOR_OUT:
    case STAGE_PIXEL_SHADER:
        return MTLStageFragment; // depth too
    case STAGE_VERTEX_SHADER:
        return MTLStageVertex;
    case STAGE_ACCELERATION_STRUCTURE_BUILD:
        return MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit; // see gpuBuildAccelerationStructures
    case STAGE_TASK_SHADER:
        return MTLStageObject;
    case STAGE_MESH_SHADER:
        return MTLStageMesh;
    default:
        return everyStage;
    }
}

// What a barrier waits for or holds up. Everything, having said so, if the command buffer's queue has no such stage.
static MTLStages stagesFor(GpuCommandBuffer cb, STAGE stage, const char* function)
{
    const bool has = cb->kind == QUEUE_GRAPHICS || stage == STAGE_TRANSFER ||
                     (cb->kind == QUEUE_COMPUTE && (stage == STAGE_COMPUTE || stage == STAGE_ACCELERATION_STRUCTURE_BUILD));
    if (!has)
    {
        report("%s: a %s queue has no such stage. To wait for another queue, use gpuWaitSemaphore", function, cb->kind == QUEUE_COMPUTE ? "compute" : "transfer");
        return everyStage;
    }
    return metalStages(stage);
}

static void recordBarrier(GpuCommandBuffer cb, MTLStages before, MTLStages after, HAZARD_FLAGS hazards)
{
    if (hazards & HAZARD_DRAW_ARGUMENTS)
    {
        after |= MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageDispatch;
    }
    if (hazards & HAZARD_DESCRIPTORS)
    {
        after |= shaderStages;
    }
    if (hazards & HAZARD_DEPTH_STENCIL)
    {
        after |= MTLStageFragment;
    }
    if (hazards & HAZARD_ACCELERATION_STRUCTURE)
    {
        after |= MTLStageAccelerationStructure | shaderStages;
    }

    // In Vulkan, waiting for a stage also waits for what that stage waits for, even if it then did nothing. Metal
    // only waits for work.
    MTLStages all = before;
    for (size_t i = 0; i < std::size(stageList); i++)
    {
        all |= before & stageList[i] ? cb->passedOn[i] : 0;
    }
    for (size_t i = 0; i < std::size(stageList); i++)
    {
        cb->passedOn[i] |= after & stageList[i] ? all : 0;
    }
    @autoreleasepool
    {
        wait(cb, all, after);
    }
}

void gpuBarrier(GpuCommandBuffer cb, STAGE before, STAGE after, HAZARD_FLAGS hazards)
{
    const MTLStages waitsFor = stagesFor(cb, before, "gpuBarrier");
    recordBarrier(cb, waitsFor, stagesFor(cb, after, "gpuBarrier"), hazards);
}

// Metal's fences could split a barrier in two, but only between encoders. So a signal is only noted, and the
// wait is a barrier after the stages of those that make its condition true: right, if more than it asks for.
// Nothing is written to ptrGpu, which only tells signals apart.
void gpuSignalAfter(GpuCommandBuffer cb, STAGE before, void* ptrGpu, uint64_t value, SIGNAL signal)
{
    cb->signals.push_back({ stagesFor(cb, before, "gpuSignalAfter"), ptrGpu, value, signal });
}

void gpuWaitBefore(GpuCommandBuffer cb, STAGE after, void* ptrGpu, uint64_t value, OP op, HAZARD_FLAGS hazards, uint64_t mask)
{
    const MTLStages stages = stagesFor(cb, after, "gpuWaitBefore");
    const auto holds = [&](uint64_t memory)
    {
        switch (op)
        {
        case OP_LESS:
            return (memory & mask) < value;
        case OP_EQUAL:
            return (memory & mask) == value;
        case OP_LESS_EQUAL:
            return (memory & mask) <= value;
        case OP_GREATER:
            return (memory & mask) > value;
        case OP_NOT_EQUAL:
            return (memory & mask) != value;
        case OP_GREATER_EQUAL:
            return (memory & mask) >= value;
        default:
            return false;
        }
    };

    // What the signals would have written, up to where that is what is waited for. All
    // of the bits in it may be needed, but otherwise only the last signal is.
    MTLStages before = 0;
    uint64_t memory = 0;
    for (const auto& signal : cb->signals)
    {
        if (signal.ptrGpu != ptrGpu)
        {
            continue;
        }
        switch (signal.signal)
        {
        case SIGNAL_ATOMIC_OR:
            before |= (signal.value & mask) != 0 ? signal.before : 0;
            memory |= signal.value;
            break;
        case SIGNAL_ATOMIC_MAX:
            before = signal.before;
            memory = std::max(memory, signal.value);
            break;
        default:
            before = signal.before;
            memory = signal.value;
            break;
        }
        if (holds(memory) && before != 0)
        {
            recordBarrier(cb, before, stages, hazards);
            return;
        }
    }
    // The signal is in a command buffer that was submitted before this one, and a barrier
    // after everything until now includes it.
    recordBarrier(cb, everyStage, stages, hazards);
}

void gpuWriteTimestamp(GpuCommandBuffer cb, void* ptrGpu)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuWriteTimestamp") || !outsideRenderPass(cb, "gpuWriteTimestamp"))
    {
        return;
    }
    @autoreleasepool
    {
        const size_t heap = cb->timestamps.size() / timestampsPerHeap;
        if (heap == cb->pool.timestamps.size())
        {
            MTL4CounterHeapDescriptor* descriptor = [MTL4CounterHeapDescriptor new];
            descriptor.type = MTL4CounterHeapTypeTimestamp;
            descriptor.count = timestampsPerHeap;
            NSError* error = nil;
            const id<MTL4CounterHeap> created = [cb->device->metalDevice->device newCounterHeapWithDescriptor:descriptor error:&error];
            if (created == nil)
            {
                report("gpuWriteTimestamp does nothing: %s", why(error).c_str());
                return;
            }
            cb->pool.timestamps.push_back(created);
        }
        endEncoder(cb);
        [cb->commandBuffer writeTimestampIntoHeap:cb->pool.timestamps[heap] atIndex:cb->timestamps.size() % timestampsPerHeap];
        cb->timestamps.push_back(ptrGpu); // see endRecording
    }
}

// Metal's markers have no colours.
void gpuBeginMarker(GpuCommandBuffer cb, const char* name, float3)
{
    @autoreleasepool
    {
        NSString* marker = [NSString stringWithUTF8String:name != nullptr ? name : ""] ?: @"";
        cb->markers.push_back(marker);
        [openEncoder(cb) pushDebugGroup:marker];
    }
}

void gpuEndMarker(GpuCommandBuffer cb)
{
    if (!cb->markers.empty())
    {
        cb->markers.pop_back();
        [openEncoder(cb) popDebugGroup];
    }
}

void gpuInsertMarker(GpuCommandBuffer cb, const char* name, float3)
{
    @autoreleasepool
    {
        [openEncoder(cb) insertDebugSignpost:[NSString stringWithUTF8String:name != nullptr ? name : ""] ?: @""];
    }
}

void gpuSetPipeline(GpuCommandBuffer cb, GpuPipeline pipeline)
{
    if (!runsOn(cb, pipeline->compute != nil ? QUEUE_COMPUTE : QUEUE_GRAPHICS, "gpuSetPipeline"))
    {
        return;
    }
    (pipeline->compute != nil ? cb->computePipeline : cb->graphicsPipeline) = pipeline;
    cb->stateChanged = true;
}

void gpuSetDepthStencilState(GpuCommandBuffer cb, GpuDepthStencilState state)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetDepthStencilState"))
    {
        return;
    }
    cb->depthStencil = state != nullptr ? state->desc : GpuDepthStencilDesc{};
    cb->stateChanged = true;
}

void gpuSetBlendState(GpuCommandBuffer cb, GpuBlendState state)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetBlendState"))
    {
        return;
    }
    cb->blend = state != nullptr ? std::optional(state->desc) : std::nullopt;
    cb->stateChanged = true;
}

// How much a command does. Only the GPU knows that of an indirect one, which may be nothing.
enum class Amount
{
    NONE,
    SOME,
    UNKNOWN
};

// Ready to dispatch; nil, having said why, if it can't be.
static id<MTL4ComputeCommandEncoder> beginDispatch(GpuCommandBuffer cb, void* dataGpu, const char* function, Amount groups)
{
    if (!runsOn(cb, QUEUE_COMPUTE, function) || !outsideRenderPass(cb, function))
    {
        return nil;
    }
    if (cb->computePipeline == nullptr)
    {
        report("%s does nothing: there is no compute pipeline set", function);
        return nil;
    }
    if (groups == Amount::NONE)
    {
        return nil;
    }
    beforeWork(cb, groups == Amount::SOME ? MTLStageDispatch : 0);
    const id<MTL4ComputeCommandEncoder> encoder = computeEncoder(cb);
    if (!tellShader(cb, dataGpu))
    {
        return nil;
    }
    if (cb->stateChanged)
    {
        [encoder setComputePipelineState:cb->computePipeline->compute];
        cb->stateChanged = false;
    }
    return encoder;
}

void gpuDispatch(GpuCommandBuffer cb, void* dataGpu, uint3 gridDimensions)
{
    @autoreleasepool
    {
        const id<MTL4ComputeCommandEncoder> encoder = beginDispatch(cb, dataGpu, "gpuDispatch", gridDimensions.x != 0 && gridDimensions.y != 0 && gridDimensions.z != 0 ? Amount::SOME : Amount::NONE);
        if (encoder != nil)
        {
            [encoder dispatchThreadgroups:{ gridDimensions.x, gridDimensions.y, gridDimensions.z } threadsPerThreadgroup:cb->computePipeline->threads];
        }
    }
}

void gpuDispatchIndirect(GpuCommandBuffer cb, void* dataGpu, void* gridDimensionsGpu)
{
    @autoreleasepool
    {
        const id<MTL4ComputeCommandEncoder> encoder = beginDispatch(cb, dataGpu, "gpuDispatchIndirect", Amount::UNKNOWN);
        if (encoder == nil)
        {
            return;
        }
        [encoder dispatchThreadgroupsWithIndirectBuffer:reinterpret_cast<uint64_t>(gridDimensionsGpu) threadsPerThreadgroup:cb->computePipeline->threads];
    }
}

// Whether a render pass can draw to it; says why if not.
static bool canDrawTo(const GpuTextureSlice& slice, USAGE_FLAGS usage)
{
    const GpuTextureDesc& desc = slice.texture->desc;
    if (!(desc.usage & usage))
    {
        report("a render pass can't draw to the %s texture (%s) as %s", textureTypeNames[desc.type], formatInfo(desc.format).name,
               usage == USAGE_COLOR_ATTACHMENT ? "a colour target: it needs USAGE_COLOR_ATTACHMENT" : "its depth target: it needs USAGE_DEPTH_STENCIL_ATTACHMENT");
        return false;
    }
    // A 3D texture has fewer slices in each mip.
    const uint32_t layers = desc.type == TEXTURE_3D ? gpuMipDimensions(desc.dimensions, slice.mip).z : desc.layerCount;
    if (slice.mip >= desc.mipCount || slice.layer >= layers)
    {
        report("a render pass can't draw to layer %u of mip %u of the %s texture: it has %u mips, and %u layers there",
               slice.layer, slice.mip, textureTypeNames[desc.type], desc.mipCount, layers);
        return false;
    }
    return true;
}

static MTLClearColor clearColor(FORMAT format, const float4& color)
{
    const auto channel = [format](float value) -> double
    {
        // Compared so that a NaN ends up as 0.
        const double rounded = std::round(static_cast<double>(value));
        if (isUnsignedInteger(format))
        {
            return rounded > 0 ? std::min<double>(rounded, UINT32_MAX) : 0;
        }
        if (isSignedInteger(format))
        {
            return rounded == rounded ? std::clamp<double>(rounded, INT32_MIN, INT32_MAX) : 0;
        }
        return value;
    };
    return { channel(color.x), channel(color.y), channel(color.z), channel(color.w) };
}

// Metal loads, and so clears, whole tiles, also past the end of a pass that is smaller than its target. There they keep
// what they had, so the part that the pass covers is cleared by drawing to it before.
static void clearParts(GpuCommandBuffer cb, const GpuRenderPassDesc& desc, MTL4RenderPassDescriptor* pass, uint2 size)
{
    const auto isLarger = [&](const GpuTextureSlice& slice)
    {
        const uint3 own = gpuMipDimensions(slice.texture->desc.dimensions, slice.mip);
        return own.x > size.x || own.y > size.y;
    };
    const MTLScissorRect part = { 0, 0, size.x, size.y };
    bool cleared = false;
    for (uint32_t i = 0; i < maxColorTargets; i++)
    {
        const GpuColorAttachment& target = desc.color[i];
        MTLRenderPassColorAttachmentDescriptor* attachment = pass.colorAttachments[i];
        const GpuTextureSlice slice = { target.texture, target.mip, target.layer };
        if (attachment.texture == nil || !isLarger(slice))
        {
            continue;
        }
        const FORMAT format = target.texture->desc.format;
        if (target.loadOp == LOAD_OP_CLEAR)
        {
            const MTLClearColor color = attachment.clearColor;
            bool told = false;
            if (isUnsignedInteger(format))
            {
                told = tellShader(cb, std::array{ uint32_t(color.red), uint32_t(color.green), uint32_t(color.blue), uint32_t(color.alpha) });
            }
            else if (isSignedInteger(format))
            {
                told = tellShader(cb, std::array{ int32_t(color.red), int32_t(color.green), int32_t(color.blue), int32_t(color.alpha) });
            }
            else
            {
                told = tellShader(cb, target.clearColor);
            }
            if (told)
            {
                drawOver(cb, slice, part, isUnsignedInteger(format) ? @"clearUint" : isSignedInteger(format) ? @"clearInt" : @"clearFloat");
                cleared = true;
            }
        }
        attachment.loadAction = MTLLoadActionLoad;
    }
    const GpuTextureSlice depth = { desc.depth.texture, desc.depth.mip, desc.depth.layer };
    if (pass.depthAttachment.texture != nil && isLarger(depth))
    {
        if (desc.depth.loadOp == LOAD_OP_CLEAR && tellShader(cb, desc.depth.clearDepth))
        {
            drawOver(cb, depth, part, @"clearDepth", static_cast<uint8_t>(desc.depth.clearStencil));
            cleared = true;
        }
        pass.depthAttachment.loadAction = MTLLoadActionLoad;
        pass.stencilAttachment.loadAction = MTLLoadActionLoad;
    }
    if (cleared)
    {
        wait(cb, MTLStageFragment, MTLStageFragment);
    }
}

void gpuBeginRenderPass(GpuCommandBuffer cb, GpuRenderPassDesc desc)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuBeginRenderPass") || !outsideRenderPass(cb, "gpuBeginRenderPass"))
    {
        return;
    }
    @autoreleasepool
    {
        // The pass covers what all of its targets have.
        uint2 size = { UINT32_MAX, UINT32_MAX };
        bool sameSize = true;
        const auto attach = [&](const GpuTextureSlice& slice, USAGE_FLAGS usage)
        {
            if (!canDrawTo(slice, usage))
            {
                return false;
            }
            const uint3 own = gpuMipDimensions(slice.texture->desc.dimensions, slice.mip);
            sameSize = sameSize && (size.x == UINT32_MAX || (size.x == own.x && size.y == own.y));
            size = { std::min(size.x, own.x), std::min(size.y, own.y) };
            return true;
        };

        MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
        bool anyColor = false;
        uint32_t ownResolves = 0; // the targets that gpuEndRenderPass resolves, rather than Metal
        cb->resolves.clear();
        for (uint32_t i = 0; i < maxColorTargets; i++)
        {
            const GpuColorAttachment& target = desc.color[i];
            if (target.texture == nullptr)
            {
                continue;
            }
            anyColor = true;
            const GpuTextureSlice from = { target.texture, target.mip, target.layer };
            if (!attach(from, USAGE_COLOR_ATTACHMENT))
            {
                continue;
            }
            const GpuTextureDesc& texture = target.texture->desc;
            MTLRenderPassColorAttachmentDescriptor* attachment = pass.colorAttachments[i];
            setTarget(attachment, from, target.loadOp, target.storeOp);
            attachment.clearColor = clearColor(texture.format, target.clearColor);

            if (target.resolve.texture == nullptr)
            {
                continue;
            }
            const GpuTextureDesc& resolve = target.resolve.texture->desc;
            if (texture.sampleCount == 1 || resolve.sampleCount != 1 || texture.format != resolve.format)
            {
                report("a render pass can't resolve %s with %u samples to %s with %u: it takes several to one, in the same format",
                       formatInfo(texture.format).name, texture.sampleCount, formatInfo(resolve.format).name, resolve.sampleCount);
                continue;
            }
            if (!attach(target.resolve, USAGE_COLOR_ATTACHMENT))
            {
                continue;
            }
            if (isInteger(texture.format))
            {
                ownResolves |= 1u << i;
            }
            const bool has3D = resolve.type == TEXTURE_3D;
            attachment.resolveTexture = target.resolve.texture->texture;
            attachment.resolveLevel = target.resolve.mip;
            attachment.resolveSlice = has3D ? 0 : target.resolve.layer;
            attachment.resolveDepthPlane = has3D ? target.resolve.layer : 0;
            attachment.storeAction = target.storeOp == STORE_OP_STORE ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
        }

        cb->hasDepth = false;
        cb->hasStencil = false;
        if (desc.depth.texture != nullptr)
        {
            const GpuTextureSlice to = { desc.depth.texture, desc.depth.mip, desc.depth.layer };
            cb->hasDepth = attach(to, USAGE_DEPTH_STENCIL_ATTACHMENT);
            cb->hasStencil = cb->hasDepth && hasStencil(desc.depth.texture->desc.format);
            if (cb->hasDepth)
            {
                setTarget(pass.depthAttachment, to, desc.depth.loadOp, desc.depth.storeOp);
                pass.depthAttachment.clearDepth = desc.depth.clearDepth;
            }
            if (cb->hasStencil)
            {
                setTarget(pass.stencilAttachment, to, desc.depth.loadOp, desc.depth.storeOp);
                pass.stencilAttachment.clearStencil = desc.depth.clearStencil;
            }
        }

        if (!sameSize)
        {
            report("a render pass's targets differ in size: it only draws to the %u x %u they all have", size.x, size.y);
            ownResolves = UINT32_MAX;
        }
        if (!anyColor && desc.depth.texture == nullptr)
        {
            report("a render pass needs a target");
        }
        if (size.x == UINT32_MAX)
        {
            endEncoder(cb); // there is nothing to draw to, and said so: no encoder, so nothing is drawn
            cb->targetSize = { 1, 1 };
            return;
        }
        beforeWork(cb, MTLStageFragment); // that loads and stores
        for (uint32_t i = 0; i < maxColorTargets; i++)
        {
            MTLRenderPassColorAttachmentDescriptor* attachment = pass.colorAttachments[i];
            if ((ownResolves & (1u << i)) && attachment.resolveTexture != nil)
            {
                const GpuColorAttachment& target = desc.color[i];
                cb->resolves.push_back({ { target.texture, target.mip, target.layer }, target.resolve });
                attachment.resolveTexture = nil;
                attachment.storeAction = MTLStoreActionStore;
            }
        }
        if (!sameSize)
        {
            clearParts(cb, desc, pass, size);
        }
        pass.renderTargetWidth = size.x;
        pass.renderTargetHeight = size.y;
        renderEncoder(cb, pass);
        cb->targetSize = size;
        gpuSetViewport(cb, {});
        gpuSetScissor(cb, {});
    }
}

void gpuEndRenderPass(GpuCommandBuffer cb)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuEndRenderPass"))
    {
        return;
    }
    const uint2 size = cb->targetSize;
    cb->targetSize = { 0, 0 };
    if (cb->resolves.empty())
    {
        return;
    }
    @autoreleasepool
    {
        wait(cb, MTLStageFragment, MTLStageFragment);
        for (const auto& [from, to] : cb->resolves)
        {
            const GpuTextureDesc& desc = from.texture->desc;
            const id<MTLTexture> view = viewOf(from.texture, { .type = TEXTURE_2D, .format = desc.format, .baseMip = 0, .mipCount = 1, .baseLayer = from.layer, .layerCount = 1 });
            if (view != nil && tellShader(cb, view.gpuResourceID))
            {
                drawOver(cb, to, { 0, 0, size.x, size.y }, isSignedInteger(desc.format) ? @"resolveInt" : isUnsignedInteger(desc.format) ? @"resolveUint" : @"resolveFloat");
            }
        }
        cb->resolves.clear();
    }
}

// gpuBeginRenderPass sets both, so before it they would be lost.
static bool insideRenderPass(GpuCommandBuffer cb, const char* function)
{
    if (cb->targetSize.x == 0)
    {
        report("%s does nothing outside a render pass", function);
    }
    return cb->targetSize.x != 0;
}

void gpuSetViewport(GpuCommandBuffer cb, GpuViewport viewport)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetViewport") || !insideRenderPass(cb, "gpuSetViewport"))
    {
        return;
    }
    const float width = viewport.size.x != 0.0f ? viewport.size.x : static_cast<float>(cb->targetSize.x) - viewport.offset.x;
    const float height = viewport.size.y != 0.0f ? viewport.size.y : static_cast<float>(cb->targetSize.y) - viewport.offset.y;
    if (!(width > 0.0f))
    {
        report("viewport not set: it starts past the target's right edge, or its width is negative");
        return;
    }
    // Upside down, as a y of 1 is at the top in Metal.
    [cb->render setViewport:{ viewport.offset.x, double(viewport.offset.y) + height, width, -height, viewport.minDepth, viewport.maxDepth }];
}

void gpuSetScissor(GpuCommandBuffer cb, GpuScissor scissor)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetScissor") || !insideRenderPass(cb, "gpuSetScissor"))
    {
        return;
    }
    const uint2 target = cb->targetSize;
    const uint2 offset = { std::min(scissor.offset.x, target.x), std::min(scissor.offset.y, target.y) };
    [cb->render setScissorRect:{ offset.x, offset.y, std::min(scissor.size.x, target.x - offset.x), std::min(scissor.size.y, target.y - offset.y) }];
}

// What draws tell their shaders, as the other backend's push constants.
struct DrawData
{
    void* vertexDataGpu;
    void* pixelDataGpu;
    uint64_t strides; // of the two, from the low bits up
};

// Ready to draw; nil if there is nothing to draw to, or if it can't be, having said why.
static id<MTL4RenderCommandEncoder> beginDraw(GpuCommandBuffer cb, const DrawData& data, const char* function, Amount draws)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, function) || !insideRenderPass(cb, function) || cb->render == nil)
    {
        return nil;
    }
    const GpuPipeline pipeline = cb->graphicsPipeline;
    if (pipeline == nullptr)
    {
        report("%s does nothing: there is no graphics pipeline set", function);
        return nil;
    }
    if (pipeline->cullAll || draws == Amount::NONE || !tellShader(cb, data))
    {
        return nil;
    }
    beforeWork(cb, draws == Amount::UNKNOWN ? 0 : pipeline->meshlets ? MTLStageMesh : MTLStageVertex);
    if (cb->stateChanged)
    {
        const id<MTLRenderPipelineState> state = blendedPipeline(pipeline, cb->blend);
        if (state == nil)
        {
            return nil;
        }
        const GpuDepthStencilDesc& depthStencil = cb->depthStencil;
        [cb->render setRenderPipelineState:state];
        [cb->render setCullMode:pipeline->cull];
        [cb->render setDepthStencilState:depthStencilState(cb->device->metalDevice, depthStencil, cb->hasDepth, cb->hasStencil)];
        [cb->render setStencilFrontReferenceValue:depthStencil.stencilFront.reference backReferenceValue:depthStencil.stencilBack.reference];
        const bool bias = depthStencil.depthBias != 0.0f || depthStencil.depthBiasSlopeFactor != 0.0f;
        [cb->render setDepthBias:bias ? depthStencil.depthBias : 0.0f
                      slopeScale:bias ? depthStencil.depthBiasSlopeFactor : 0.0f
                           clamp:bias ? depthStencil.depthBiasClamp : 0.0f];
        cb->stateChanged = false;
    }
    return cb->render;
}

static MTLIndexType metalIndexType(INDEX_TYPE indexType)
{
    return indexType == INDEX_TYPE_UINT16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
}

void gpuDrawIndexedInstanced(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, uint32_t indexCount, uint32_t instanceCount, INDEX_TYPE indexType)
{
    @autoreleasepool
    {
        const id<MTL4RenderCommandEncoder> encoder = beginDraw(cb, { vertexDataGpu, pixelDataGpu, 0 }, "gpuDrawIndexedInstanced", indexCount != 0 && instanceCount != 0 ? Amount::SOME : Amount::NONE);
        if (encoder != nil)
        {
            [encoder drawIndexedPrimitives:cb->graphicsPipeline->primitive
                                indexCount:indexCount
                                 indexType:metalIndexType(indexType)
                               indexBuffer:reinterpret_cast<uint64_t>(indicesGpu)
                         indexBufferLength:cb->device->metalDevice->room(indicesGpu)
                             instanceCount:instanceCount];
        }
    }
}

void gpuDrawIndexedInstancedIndirect(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, void* argsGpu, INDEX_TYPE indexType)
{
    @autoreleasepool
    {
        const id<MTL4RenderCommandEncoder> encoder = beginDraw(cb, { vertexDataGpu, pixelDataGpu, 0 }, "gpuDrawIndexedInstancedIndirect", Amount::UNKNOWN);
        if (encoder != nil)
        {
            [encoder drawIndexedPrimitives:cb->graphicsPipeline->primitive
                                 indexType:metalIndexType(indexType)
                               indexBuffer:reinterpret_cast<uint64_t>(indicesGpu)
                         indexBufferLength:cb->device->metalDevice->room(indicesGpu)
                            indirectBuffer:reinterpret_cast<uint64_t>(argsGpu)];
        }
    }
}

void gpuDrawIndexedInstancedIndirectMulti(
    GpuCommandBuffer cb,
    void* dataVxGpu,
    uint32_t vxStride,
    void* dataPxGpu,
    uint32_t pxStride,
    void* indicesGpu,
    void* argsGpu,
    void* drawCountGpu,
    uint32_t maxDrawCount,
    INDEX_TYPE indexType)
{
    @autoreleasepool
    {
        const DrawData data = { dataVxGpu, dataPxGpu, vxStride | (static_cast<uint64_t>(pxStride) << 32) };
        id<MTL4RenderCommandEncoder> encoder = beginDraw(cb, data, "gpuDrawIndexedInstancedIndirectMulti", Amount::UNKNOWN);
        // Each is a call here, so not more than there is memory for.
        MetalDevice* metalDevice = cb->device->metalDevice;
        maxDrawCount = static_cast<uint32_t>(std::min<uint64_t>(maxDrawCount, metalDevice->roomInRange(argsGpu) / sizeof(GpuIndirectDrawArgs)));
        if (encoder == nil || maxDrawCount == 0)
        {
            return;
        }

        // See convertDraws. It writes its copies in the vertex stage of this pass, which the draws' then waits for.
        const id<MTLRenderPipelineState> convert = ownDraw(metalDevice, @"convertDraws", nil, FORMAT_NONE, cb->graphicsPipeline->sampleCount);
        struct // Draws, in ownShaders
        {
            void* from;
            uint64_t to;
            void* count;
            uint32_t most;
        } draws = { argsGpu, 0, drawCountGpu, maxDrawCount };
        if (convert == nil || tell(cb, size_t(maxDrawCount) * sizeof(GpuIndirectDrawArgs), &draws.to) == nullptr || !tellShader(cb, draws))
        {
            return;
        }
        [encoder setRenderPipelineState:convert];
        [encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:maxDrawCount];
        [encoder barrierAfterEncoderStages:MTLStageVertex beforeEncoderStages:MTLStageVertex visibilityOptions:visible];
        cb->stateChanged = true;
        encoder = beginDraw(cb, data, "gpuDrawIndexedInstancedIndirectMulti", Amount::UNKNOWN);
        const uint64_t room = metalDevice->room(indicesGpu);
        for (uint32_t i = 0; i < maxDrawCount; i++)
        {
            [encoder drawIndexedPrimitives:cb->graphicsPipeline->primitive
                                 indexType:metalIndexType(indexType)
                               indexBuffer:reinterpret_cast<uint64_t>(indicesGpu)
                         indexBufferLength:room
                            indirectBuffer:draws.to + i * sizeof(GpuIndirectDrawArgs)];
        }
    }
}

void gpuDrawMeshlets(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, uint3 dim)
{
    @autoreleasepool
    {
        const id<MTL4RenderCommandEncoder> encoder = beginDraw(cb, { meshletDataGpu, pixelDataGpu, 0 }, "gpuDrawMeshlets", dim.x != 0 && dim.y != 0 && dim.z != 0 ? Amount::SOME : Amount::NONE);
        if (encoder != nil)
        {
            [encoder drawMeshThreadgroups:{ dim.x, dim.y, dim.z } threadsPerObjectThreadgroup:{ 1, 1, 1 } threadsPerMeshThreadgroup:cb->graphicsPipeline->threads];
        }
    }
}

void gpuDrawMeshletsIndirect(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, void* dimGpu)
{
    @autoreleasepool
    {
        const id<MTL4RenderCommandEncoder> encoder = beginDraw(cb, { meshletDataGpu, pixelDataGpu, 0 }, "gpuDrawMeshletsIndirect", Amount::UNKNOWN);
        if (encoder != nil)
        {
            [encoder drawMeshThreadgroupsWithIndirectBuffer:reinterpret_cast<uint64_t>(dimGpu)
                                threadsPerObjectThreadgroup:{ 1, 1, 1 }
                                  threadsPerMeshThreadgroup:cb->graphicsPipeline->threads];
        }
    }
}

#ifdef GPU_SURFACE_EXTENSION
Span<FORMAT> gpuSurfaceFormats(GpuDevice, GpuSurface surface)
{
    if (surface == nullptr)
    {
        return Span<FORMAT>();
    }
    if (surface->formats.empty())
    {
        surface->formats = { FORMAT_BGRA8_UNORM, FORMAT_BGRA8_SRGB, FORMAT_RGBA16_FLOAT }; // what a CAMetalLayer takes, of ours
    }
    return Span<FORMAT>(surface->formats);
}

static void destroyImages(GpuSwapchain swapchain)
{
    swapchain->drawable = nil;
    for (GpuTexture image : swapchain->images)
    {
        delete image;
    }
    swapchain->images.clear();
}

// Has the layer's images be as large as the window. Those of the old size go, once the GPU is done with them. False while
// the window has no size.
static bool fitToWindow(GpuSwapchain swapchain)
{
    CAMetalLayer* layer = swapchain->surface->layer;
    const uint64_t size = swapchain->surface->size;
    CGSize wanted = { static_cast<double>(size & UINT32_MAX), static_cast<double>(size >> 32) };
    if (wanted.width == 0 || wanted.height == 0)
    {
        wanted = layer.drawableSize;
    }
    if (wanted.width < 1 || wanted.height < 1)
    {
        return false;
    }
    if (wanted.width != swapchain->desc.dimensions.x || wanted.height != swapchain->desc.dimensions.y)
    {
        waitForDevice(swapchain->device->metalDevice);
        destroyImages(swapchain);
        layer.drawableSize = wanted;
        swapchain->desc.dimensions = { static_cast<uint32_t>(wanted.width), static_cast<uint32_t>(wanted.height), 1 };
    }
    return true;
}

GpuSwapchain gpuCreateSwapchain(GpuDevice device, GpuSurface surface, uint32_t images, PRESENT_MODE presentMode)
{
    if (surface == nullptr || surface->layer == nil)
    {
        report("can't create a swapchain: there is no surface to draw to");
        return nullptr;
    }
    @autoreleasepool
    {
        MetalDevice* metalDevice = device->metalDevice;
        CAMetalLayer* layer = surface->layer;
        layer.device = metalDevice->device;
        // UNORM: the app renders display-ready (sRGB-encoded) values and blits them in. An _SRGB one would encode
        // them a second time.
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = NO; // copies and blits
        layer.maximumDrawableCount = images == 0 ? 3 : std::clamp<NSUInteger>(images, 2, 3); // all it can have
        layer.displaySyncEnabled = presentMode != PRESENT_MODE_IMMEDIATE;                     // it has no MAILBOX
        {
            std::lock_guard lock(metalDevice->submitMutex);
            [metalDevice->queues[QUEUE_GRAPHICS].queue addResidencySet:layer.residencySet];
        }
        auto swapchain = new GpuSwapchain_T{};
        swapchain->device = device;
        swapchain->surface = surface;
        swapchain->desc.format = FORMAT_BGRA8_UNORM;
        swapchain->desc.usage = USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_DST;
        swapchain->desc.dimensions = { 0, 0, 1 };
        fitToWindow(swapchain);
        return swapchain;
    }
}

void gpuDestroySwapchain(GpuSwapchain swapchain)
{
    MetalDevice* metalDevice = swapchain->device->metalDevice;
    @autoreleasepool
    {
        waitForDevice(metalDevice);
        destroyImages(swapchain);
        {
            std::lock_guard lock(metalDevice->submitMutex);
            [metalDevice->queues[QUEUE_GRAPHICS].queue removeResidencySet:swapchain->surface->layer.residencySet];
        }
        delete swapchain;
    }
}

GpuTextureDesc gpuSwapchainDesc(GpuSwapchain swapchain)
{
    return swapchain->desc;
}

GpuTexture gpuSwapchainImage(GpuSwapchain swapchain)
{
    NGAPI_PROFILE("gpu.swapchain_image");
    MetalDevice* metalDevice = swapchain->device->metalDevice;
    takeBackFinished(metalDevice);
    @autoreleasepool
    {
        swapchain->drawable = nil;
        const bool hasSize = fitToWindow(swapchain);
        // Waits until one is free, for up to a second: a window that can't be seen may show none.
        swapchain->drawable = hasSize && !metalDevice->loss->lost ? [swapchain->surface->layer nextDrawable] : nil;
        if (swapchain->drawable == nil)
        {
            if (metalDevice->loss->lost)
            {
                reportLost(metalDevice);
            }
            else if (hasSize && !swapchain->saidWhy)
            {
                report("no image to draw to: the window shows none of them, so none is free");
                swapchain->saidWhy = true;
            }
            // The next call tries again. Not at once, as there may be nothing else to keep the app's loop from going
            // round as fast as it can.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            return nullptr;
        }
        swapchain->saidWhy = false;
        {
            // What is submitted from now on waits until the window no longer shows it.
            std::lock_guard lock(metalDevice->submitMutex);
            [metalDevice->queues[QUEUE_GRAPHICS].queue waitForDrawable:swapchain->drawable];
        }
        const id<MTLTexture> texture = swapchain->drawable.texture;
        for (GpuTexture image : swapchain->images)
        {
            if (image->texture == texture)
            {
                return image;
            }
        }
        // The layer can also replace them, as it does for each frame while another window covers this one.
        if (swapchain->images.size() == 8)
        {
            waitForDevice(metalDevice);
            delete swapchain->images.front();
            swapchain->images.erase(swapchain->images.begin());
        }
        swapchain->images.push_back(newTexture(swapchain->desc, texture, swapchain->device));
        swapchain->images.back()->swapchain = true;
        return swapchain->images.back();
    }
}

void gpuPresent(GpuSwapchain swapchain, GpuSemaphore sema, uint64_t value)
{
    NGAPI_PROFILE("gpu.present");
    if (swapchain->drawable == nil)
    {
        return;
    }
    MetalDevice* metalDevice = swapchain->device->metalDevice;
    @autoreleasepool
    {
        if (metalDevice->loss->lost)
        {
            reportLost(metalDevice);
        }
        else
        {
            std::lock_guard lock(metalDevice->submitMutex);
            const id<MTL4CommandQueue> queue = metalDevice->queues[QUEUE_GRAPHICS].queue;
            [queue waitForEvent:sema->event value:value];
            [queue signalDrawable:swapchain->drawable];
            [swapchain->drawable present];
        }
        swapchain->drawable = nil;
    }
}
#endif // GPU_SURFACE_EXTENSION

#ifdef GPU_RAY_TRACING_EXTENSION

// A shader has an acceleration structure's address, and Metal a handle of it. So the handle is at that address,
// where ngapiAccelerationStructure (NoGraphicsAPI.h) finds it, and the structure itself this much further on.
static constexpr uint64_t structureOffset = 256;
static constexpr uint64_t instanceBytes = 72; // MetalInstance in ownShaders
static_assert(sizeof(GpuAccelerationStructureInstanceDesc) == 64);
static_assert(sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) == instanceBytes);

static MTLAttributeFormat vertexFormat(FORMAT format)
{
    switch (format)
    {
    case FORMAT_RGB32_FLOAT:
        return MTLAttributeFormatFloat3;
    case FORMAT_RGBA32_FLOAT:
        return MTLAttributeFormatFloat4;
    case FORMAT_RGBA16_FLOAT:
        return MTLAttributeFormatHalf4;
    case FORMAT_RG32_FLOAT:
        return MTLAttributeFormatFloat2;
    case FORMAT_RG16_FLOAT:
        return MTLAttributeFormatHalf2;
    default:
        return MTLAttributeFormatInvalid;
    }
}

static MTL4AccelerationStructureDescriptor* structureDescriptor(const GpuAccelerationStructureDesc& desc)
{
    const auto at = [](const void* ptrGpu, uint64_t offset = 0)
    {
        return MTL4BufferRangeMake(reinterpret_cast<uint64_t>(ptrGpu) + offset, UINT64_MAX);
    };
    const auto range = [&](size_t i)
    {
        return i < desc.buildRanges.size() ? desc.buildRanges[i] : GpuAccelerationStructureBuildRange{};
    };
    if (desc.type == TYPE_TOP_LEVEL)
    {
        MTL4InstanceAccelerationStructureDescriptor* instances = [MTL4InstanceAccelerationStructureDescriptor new];
        instances.usage = MTLAccelerationStructureUsageRefit;
        instances.instanceCount = range(0).primitiveCount;
        instances.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
        instances.instanceDescriptorStride = instanceBytes;
        return instances; // gpuBuildAccelerationStructures tells it where they are
    }

    NSMutableArray<MTL4AccelerationStructureGeometryDescriptor*>* geometries = [NSMutableArray new];
    if (desc.blasDesc.type == GEOMETRY_TYPE_TRIANGLES)
    {
        for (const GpuAccelerationStructureTrianglesDesc& from : desc.blasDesc.triangles)
        {
            const GpuAccelerationStructureBuildRange build = range(geometries.count);
            MTL4AccelerationStructureTriangleGeometryDescriptor* triangles = [MTL4AccelerationStructureTriangleGeometryDescriptor new];
            triangles.opaque = YES;
            triangles.vertexFormat = vertexFormat(from.vertexFormat);
            triangles.vertexStride = from.vertexStride;
            triangles.triangleCount = build.primitiveCount;
            uint64_t vertices = uint64_t(build.firstVertex) * from.vertexStride;
            if (from.indexDataGpu != nullptr)
            {
                triangles.indexBuffer = at(from.indexDataGpu, build.primitiveOffset);
                triangles.indexType = metalIndexType(from.indexType);
            }
            else
            {
                vertices += build.primitiveOffset;
            }
            triangles.vertexBuffer = at(from.vertexDataGpu, vertices);
            if (from.transformDataGpu != nullptr)
            {
                triangles.transformationMatrixBuffer = at(from.transformDataGpu, static_cast<uint32_t>(build.transformOffset));
                triangles.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
            }
            [geometries addObject:triangles];
        }
    }
    else
    {
        for (const GpuAccelerationStructureAabbsDesc& from : desc.blasDesc.aabbs)
        {
            const GpuAccelerationStructureBuildRange build = range(geometries.count);
            MTL4AccelerationStructureBoundingBoxGeometryDescriptor* boxes = [MTL4AccelerationStructureBoundingBoxGeometryDescriptor new];
            boxes.opaque = YES;
            boxes.boundingBoxBuffer = at(from.aabbDataGpu, build.primitiveOffset);
            boxes.boundingBoxStride = from.stride;
            boxes.boundingBoxCount = build.primitiveCount;
            [geometries addObject:boxes];
        }
    }
    MTL4PrimitiveAccelerationStructureDescriptor* primitives = [MTL4PrimitiveAccelerationStructureDescriptor new];
    primitives.usage = MTLAccelerationStructureUsageRefit;
    primitives.geometryDescriptors = geometries;
    return primitives;
}

static uint64_t alignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

GpuAccelerationStructureSizes gpuAccelerationStructureSizes(GpuDevice device, GpuAccelerationStructureDesc desc)
{
    @autoreleasepool
    {
        const id<MTLDevice> metal = device->metalDevice->device;
        const MTLAccelerationStructureSizes sizes = [metal accelerationStructureSizesWithDescriptor:structureDescriptor(desc)];
        const MTLSizeAndAlign place = [metal heapAccelerationStructureSizeAndAlignWithSize:sizes.accelerationStructureSize];
        // The scratch memory also has a top level's instances as Metal takes them. Whole multiples of 256, so that
        // structures built together (gpuBuildAccelerationStructures) can have theirs end to end.
        const uint64_t instances = desc.type == TYPE_TOP_LEVEL && !desc.buildRanges.empty() ? alignUp(desc.buildRanges[0].primitiveCount * instanceBytes, 256) : 0;
        return {
            structureOffset + (place.align > structureOffset ? place.align : 0) + place.size,
            alignUp(sizes.refitScratchBufferSize, 256) + instances,
            alignUp(sizes.buildScratchBufferSize, 256) + instances
        };
    }
}

GpuAccelerationStructure gpuCreateAccelerationStructure(GpuDevice device, GpuAccelerationStructureDesc desc, void* ptrGpu, uint64_t size)
{
    NGAPI_PROFILE("gpu.create_acceleration_structure");
    MetalDevice* metalDevice = device->metalDevice;
    @autoreleasepool
    {
        const Allocation alloc = metalDevice->findAllocation(ptrGpu);
        if (alloc.heap == nil)
        {
            report("can't create an acceleration structure: its memory isn't a GPU pointer from gpuMalloc");
            return nullptr;
        }
        MTL4AccelerationStructureDescriptor* descriptor = structureDescriptor(desc);
        const MTLAccelerationStructureSizes sizes = [metalDevice->device accelerationStructureSizesWithDescriptor:descriptor];
        const MTLSizeAndAlign place = [metalDevice->device heapAccelerationStructureSizeAndAlignWithSize:sizes.accelerationStructureSize];
        const uint64_t start = reinterpret_cast<uint64_t>(ptrGpu) - alloc.address;
        const uint64_t offset = alignUp(start + structureOffset, place.align);
        const id<MTLAccelerationStructure> structure =
            offset + place.size <= start + size ? [alloc.heap newAccelerationStructureWithSize:sizes.accelerationStructureSize offset:offset] : nil;
        if (structure == nil)
        {
            report("can't create an acceleration structure: it takes more memory than it was given, which gpuAccelerationStructureSizes says, or there is none left");
            return nullptr;
        }
        auto as = new GpuAccelerationStructure_T{};
        as->device = device;
        as->structure = structure;
        as->descriptor = descriptor;
        as->address = reinterpret_cast<uint64_t>(ptrGpu);
        as->sizes = gpuAccelerationStructureSizes(device, desc);
        if (desc.type == TYPE_TOP_LEVEL && !desc.buildRanges.empty())
        {
            as->instances = reinterpret_cast<uint64_t>(desc.tlasDesc.instancesGpu) + desc.buildRanges[0].primitiveOffset;
            as->instanceCount = desc.buildRanges[0].primitiveCount;
            as->arrayOfPointers = desc.tlasDesc.arrayOfPointers;
        }
        return as;
    }
}

void gpuBuildAccelerationStructures(GpuCommandBuffer cb, Span<GpuAccelerationStructure> as, void* scratchGpu, MODE mode)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuBuildAccelerationStructures") || !outsideRenderPass(cb, "gpuBuildAccelerationStructures"))
    {
        return;
    }
    MetalDevice* metalDevice = cb->device->metalDevice;
    @autoreleasepool
    {
        if (as.empty())
        {
            return;
        }
        const bool anyInstances = std::any_of(as.begin(), as.end(), [](GpuAccelerationStructure a)
                                              { return a->instanceCount > 0; });
        beforeWork(cb, MTLStageAccelerationStructure | MTLStageBlit | (anyInstances ? MTLStageDispatch : 0));
        const id<MTL4ComputeCommandEncoder> encoder = computeEncoder(cb);

        // First the handles, and the instances as Metal takes them.
        uint64_t scratch = reinterpret_cast<uint64_t>(scratchGpu);
        bool converts = false;
        for (const GpuAccelerationStructure a : as)
        {
            uint64_t handleAddress = 0;
            auto handle = static_cast<MTLResourceID*>(tell(cb, sizeof(MTLResourceID), &handleAddress));
            if (handle == nullptr)
            {
                return;
            }
            *handle = a->structure.gpuResourceID;
            const Allocation from = metalDevice->findAllocation(handleAddress);
            const Allocation to = metalDevice->findAllocation(a->address);
            [encoder copyFromBuffer:from.buffer sourceOffset:handleAddress - from.address toBuffer:to.buffer destinationOffset:a->address - to.address size:sizeof(MTLResourceID)];

            if (a->instanceCount > 0)
            {
                id<MTLComputePipelineState> convert = nil;
                {
                    std::lock_guard lock(metalDevice->ownPipelinesMutex);
                    if (metalDevice->convertInstances == nil)
                    {
                        MTL4ComputePipelineDescriptor* descriptor = [MTL4ComputePipelineDescriptor new];
                        descriptor.computeFunctionDescriptor = ownFunction(metalDevice, @"convertInstances");
                        if (descriptor.computeFunctionDescriptor != nil)
                        {
                            metalDevice->convertInstances = [metalDevice->compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:nil];
                        }
                    }
                    convert = metalDevice->convertInstances;
                }
                struct // Instances, in ownShaders
                {
                    uint64_t from, to;
                    uint32_t pointers;
                } instances = { a->instances, scratch, a->arrayOfPointers };
                if (convert == nil || !tellShader(cb, instances))
                {
                    return;
                }
                [encoder setComputePipelineState:convert];
                [encoder dispatchThreads:{ a->instanceCount, 1, 1 } threadsPerThreadgroup:{ 32, 1, 1 }];
                cb->stateChanged = true;
                converts = true;
            }
            scratch += mode == MODE_UPDATE ? a->sizes.updateScratchSize : a->sizes.buildScratchSize;
        }
        if (converts)
        {
            [encoder barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:visible];
        }

        // The builds may run at the same time, so none shares its scratch memory.
        scratch = reinterpret_cast<uint64_t>(scratchGpu);
        for (const GpuAccelerationStructure a : as)
        {
            const uint64_t instances = alignUp(a->instanceCount * instanceBytes, 256);
            const uint64_t bytes = mode == MODE_UPDATE ? a->sizes.updateScratchSize : a->sizes.buildScratchSize;
            if (instances > 0)
            {
                static_cast<MTL4InstanceAccelerationStructureDescriptor*>(a->descriptor).instanceDescriptorBuffer = MTL4BufferRangeMake(scratch, a->instanceCount * instanceBytes);
            }
            const MTL4BufferRange own = MTL4BufferRangeMake(scratch + instances, bytes - instances);
            if (mode == MODE_UPDATE)
            {
                [encoder refitAccelerationStructure:a->structure descriptor:a->descriptor destination:a->structure scratchBuffer:own];
            }
            else
            {
                [encoder buildAccelerationStructure:a->structure descriptor:a->descriptor scratchBuffer:own];
            }
            scratch += bytes;
        }
    }
}

void gpuDestroyAccelerationStructure(GpuAccelerationStructure as)
{
    @autoreleasepool
    {
        delete as;
    }
}
#endif // GPU_RAY_TRACING_EXTENSION
