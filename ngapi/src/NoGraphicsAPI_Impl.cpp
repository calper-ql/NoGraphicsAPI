#define GPU_EXPOSE_INTERNAL
#include "NoGraphicsAPI.h"
#include "VkBootstrap.h"

#include "Config.h"
#include "DeviceFault.h"
#include "PatchDescriptors.h"
#include "PatchDescriptorsSpv.h"
#include "RangeAllocator.h"

#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <algorithm>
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
#include <mutex>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <string>
#include <thread>
#include "NoGraphicsAPI_Impl.h"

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

struct GpuPipeline_T
{
    VkPipeline pipeline;
    VkPipelineBindPoint bindPoint;
    GpuDevice device;
    // What gpuSetBlendState blends to. None if the pipeline's blending is its own.
    std::vector<ColorTarget> blendTargets;
};
// What a view of a texture shows: a GpuViewDesc with its defaults filled in.
struct TextureViewKey
{
    TEXTURE type = TEXTURE_NONE;
    FORMAT format = FORMAT_NONE;
    uint32_t baseMip = 0;
    uint32_t mipCount = 0;
    uint32_t baseLayer = 0;
    uint32_t layerCount = 0;
    bool writable = false;
    bool operator==(const TextureViewKey&) const = default;
};
struct TextureView
{
    TextureViewKey key;
    VkImageView view = VK_NULL_HANDLE;
    // Descriptor-patching devices only: the view's slot in the device-global
    // sampled or (writable) storage descriptor array.
    uint32_t patchSlot = UINT32_MAX;
};
struct DeviceQueue;
struct GpuTexture_T
{
    GpuTextureDesc desc = {};
    VkImage image = VK_NULL_HANDLE;
    GpuDevice device;
    // For render passes: a view of each layer (or slice) of each mip, mip after
    // mip, made when it is first drawn to. Atomic, as recording takes no locks.
    std::unique_ptr<std::atomic<VkImageView>[]> attachmentViews;
    // Tracks the image's current Vulkan layout so transitions can be issued
    // automatically. Images rest in VK_IMAGE_LAYOUT_GENERAL; only swapchain
    // images move to PRESENT_SRC for presentation.
    VkImageLayout currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // The queue that sets the texture up, and where its DeviceQueue::progress is
    // once that is done; 0 until it has been submitted.
    std::atomic<uint64_t> setUpAt = 0;
    DeviceQueue* setUpOn = nullptr;
    bool swapchain = false; // one of a swapchain's images, which only the graphics queue can use
    // The views shaders were given descriptors of. They live as long as the
    // texture, as a heap may refer to them; asking again finds the same one.
    std::mutex viewsMutex;
    std::vector<TextureView> views;
};
struct VulkanDevice;
struct NamedBytes;
struct GpuDevice_T
{
    VulkanDevice* vulkanDevice = nullptr;
};
struct GpuDepthStencilState_T
{
    GpuDepthStencilDesc desc;
};
struct GpuBlendState_T
{
    GpuBlendDesc desc;
};
// A part of a frame that has a name: see gpuBeginMarker.
static constexpr uint32_t noPart = UINT32_MAX;
struct Part
{
    std::string name;
    uint32_t outer = noPart; // the one it is in
};
// Work with nothing of another part between. The GPU writes a mark after each: see whereLost.
struct Step
{
    uint32_t part;     // the innermost one it is in
    bool nextIsInPass; // which then can't wait for it, even with NGAPI_FULL_BARRIERS
};
struct Marks
{
    static constexpr uint32_t COUNT = 64;
    uint32_t* marks = nullptr; // not 0 once the GPU got there; null if there was no memory
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
};
// A command buffer with a pool of its own, so that recording needs no locks (Vulkan
// command pools are externally synchronized, also while recording), and what its
// commands need. Reset and used again, with all of it, once the GPU is done: making new
// ones hammers lock-guarded allocation caches inside drivers.
struct CommandPool
{
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    std::vector<VkEvent> events;         // gpuSignalAfter's, one for each
    std::vector<VkQueryPool> timestamps; // gpuWriteTimestamp's, with timestampsPerPool in each
    VkEvent end = VK_NULL_HANDLE;        // set by the last command, if `setsEnd`: see takeFinished
    bool setsEnd = false;
    std::vector<std::shared_ptr<const NamedBytes>> heaps; // the texture heaps it uses: see isHeapInUse

    std::vector<Part> parts; // the first partCount are in use; the rest only saves allocating strings again
    uint32_t partCount = 0;
    std::vector<Step> steps;  // since the first part began
    std::vector<Marks> marks; // one where that is, and one after each step
};
static constexpr uint32_t timestampsPerPool = 64;

// One of the device's queues, which can be more than one QUEUE.
struct DeviceQueue
{
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    uint32_t index = 0; // in the family
    bool timestamps = false;
    std::vector<CommandPool> freePools; // guarded by poolFreeListMutex

    // The rest is guarded by submitMutex. A timeline that goes up by one with each
    // submission, to know when what it used is free again.
    VkSemaphore progress = VK_NULL_HANDLE;
    uint64_t submitted = 0;
    struct InUse
    {
        uint64_t until; // progress
        CommandPool pool;
        VkSemaphore acquire;
    };
    std::deque<InUse> inUse;
    std::vector<VkSemaphoreSubmitInfo> waits; // gpuWaitSemaphore's, for the next submission
    // The last submission that set up textures, and which of other queues' this one has
    // waited for.
    uint64_t setUp = 0;
    std::map<DeviceQueue*, uint64_t> waitedForSetUp;

    // Descriptor-patching devices only: the texture heap that is bound, sampled and
    // (writable) storage, as the device wants it. Each heap bind overwrites it once
    // the queue is done with the last one, so no two queues can share it.
    void* patchedDescriptors = nullptr;
    void* rwPatchedDescriptors = nullptr;
};
// Stages, and how they use memory.
struct Accesses
{
    VkPipelineStageFlags2 stages = 0;
    VkAccessFlags2 access = 0;
};
struct GpuQueue_T
{
    DeviceQueue* queue;
    GpuDevice device;
    QUEUE kind; // as asked for: the queue may be able to do more
};
struct GpuCommandBuffer_T
{
    VkCommandBuffer commandBuffer;
    GpuDevice device;
    DeviceQueue* queue;
    QUEUE kind;
    CommandPool pool; // the command buffer's; free again when its submission is done
    // Recording-local state; a command buffer is owned by one thread at a time.
    GpuPipeline currentPipeline = nullptr;
    // The compute bind point's pipeline, restored after descriptor patching
    // (which binds its own compute pipeline) even when currentPipeline is a
    // graphics pipeline.
    GpuPipeline computePipeline = nullptr;
    std::optional<GpuBlendDesc> blend; // gpuSetBlendState's
    uint2 targetSize = { 0, 0 };       // the render pass's; zero outside one
    // Which textures have to be set up before it runs: any, or those it copies and draws to.
    bool usesTextureHeap = false;
    std::vector<GpuTexture> textures;
    struct Signal
    {
        VkEvent event; // null: waiting for it waits for everything
        Accesses before;
        void* ptrGpu;
        uint64_t value;
        SIGNAL signal;
    };
    std::vector<Signal> signals;
    std::vector<void*> timestamps; // where gpuWriteTimestamp's go
    uint32_t part = noPart;        // the innermost one that is open
    bool worked = false;           // since the last step ended: see beforeWork
};
struct GpuSemaphore_T
{
    VkSemaphore semaphore;
    GpuDevice device;
    uint64_t submitted = 0; // what everything submitted so far gets it to; guarded by submitMutex
};
#ifdef GPU_SURFACE_EXTENSION
struct GpuSurface_T
{
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    std::vector<FORMAT> formats;
    GpuDevice device;
    // The window's framebuffer size in pixels, for swapchains of surfaces that don't
    // report their own (Wayland). 0: unknown.
    std::atomic<VkExtent2D> size = VkExtent2D{ 0, 0 };
};
struct GpuSwapchain_T
{
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    // Kept so the swapchain can be rebuilt in place when the window system
    // retires it (resize, scale change, ...).
    GpuSurface surface = nullptr;
    VkQueue presentQueue = VK_NULL_HANDLE;
    uint32_t presentFamily = 0;
    static constexpr uint32_t noImage = UINT32_MAX;
    uint32_t imageIndex = noImage; // the one gpuSwapchainImage returned, until gpuPresent
    bool rebuild = false;          // it has to be, before there can be another image
    bool saidWhy = false;          // there is no image; again after the next one
    GpuTextureDesc desc = {};
    std::vector<GpuTexture> images;
    std::vector<VkSemaphore> presentSemaphores;
    // The surface's size this was built with, if that is up to us (Wayland).
    bool sizeIsOurs = false;
    VkExtent2D builtSize = { 0, 0 };
    // As asked for by the app, for every rebuild.
    uint32_t minImages = 0;
    PRESENT_MODE presentMode = PRESENT_MODE_MAILBOX;
    GpuDevice device;
};
#endif // GPU_SURFACE_EXTENSION
#ifdef GPU_RAY_TRACING_EXTENSION
struct GpuAccelerationStructure_T
{
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo = {};
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> buildRanges;
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    GpuAccelerationStructureSizes sizes = {};
    GpuDevice device;
};
#endif // GPU_RAY_TRACING_EXTENSION

VkPipelineStageFlags gpuStageToVkStage(STAGE stage)
{
    switch (stage)
    {
    case STAGE_TRANSFER:
        return VK_PIPELINE_STAGE_TRANSFER_BIT;
    case STAGE_COMPUTE:
        return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    case STAGE_RASTER_COLOR_OUT:
        // Color attachment output PLUS the depth fragment-test stages. The STAGE enum
        // has no depth entry, so STAGE_RASTER_COLOR_OUT is the only stage a caller can
        // name as the producer of a depth write -- and HAZARD_DEPTH_STENCIL barriers
        // use VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, which is supported only by
        // the fragment-test stages. Without them a STAGE_RASTER_COLOR_OUT ->
        // STAGE_PIXEL_SHADER barrier is invalid and misses the depth writes.
        return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    case STAGE_PIXEL_SHADER:
        return VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    case STAGE_VERTEX_SHADER:
        return VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
    case STAGE_ACCELERATION_STRUCTURE_BUILD:
        return VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    case STAGE_TASK_SHADER:
        return VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT;
    case STAGE_MESH_SHADER:
        return VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
    default:
        return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    }
}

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
static constexpr const char* librarysHeap = "NoGraphicsAPI texture heap"; // DeviceQueue::patchedDescriptors
static constexpr const char* librarysBlock = "NoGraphicsAPI block";       // all of a pool's block, once it is freed
static bool isLibrarys(const std::string& name)
{
    return name == librarysOwn || name == librarysHeap;
}

// Why a call to Vulkan failed.
static std::string reason(VkResult result)
{
    switch (result)
    {
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
        return "the driver is out of memory";
    case VK_ERROR_DEVICE_LOST:
        return "the device is lost";
    case VK_ERROR_SURFACE_LOST_KHR:
        return "the window's surface is lost. Make a new one, and a new swapchain";
    case VK_ERROR_OUT_OF_DATE_KHR:
        return "the window keeps changing";
    default:
        return "the driver refused it (VkResult " + std::to_string(result) + ")";
    }
}

struct FormatInfo
{
    FORMAT format;
    const char* name;
    VkFormat vkFormat;
    uint32_t blockBytes;       // a texel's bytes or, compressed, a block's
    uint32_t blockSize = 1;    // a block's width and height in texels
    FORMAT twin = FORMAT_NONE; // the same, but for being UNORM or sRGB
};

// By FORMAT.
static constexpr FormatInfo formatInfos[] = {
    { FORMAT_NONE, "NONE", VK_FORMAT_UNDEFINED, 0 },
    { FORMAT_RGBA8_UNORM, "RGBA8_UNORM", VK_FORMAT_R8G8B8A8_UNORM, 4, 1, FORMAT_RGBA8_SRGB },
    { FORMAT_BGRA8_SRGB, "BGRA8_SRGB", VK_FORMAT_B8G8R8A8_SRGB, 4, 1, FORMAT_BGRA8_UNORM },
    { FORMAT_D32_FLOAT, "D32_FLOAT", VK_FORMAT_D32_SFLOAT, 4 },
    { FORMAT_RG11B10_FLOAT, "RG11B10_FLOAT", VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4 },
    { FORMAT_RGB10_A2_UNORM, "RGB10_A2_UNORM", VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4 },
    { FORMAT_RGB32_FLOAT, "RGB32_FLOAT", VK_FORMAT_R32G32B32_SFLOAT, 12 },
    { FORMAT_RG32_FLOAT, "RG32_FLOAT", VK_FORMAT_R32G32_SFLOAT, 8 },
    { FORMAT_RGBA32_FLOAT, "RGBA32_FLOAT", VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
    { FORMAT_RGBA16_FLOAT, "RGBA16_FLOAT", VK_FORMAT_R16G16B16A16_SFLOAT, 8 },
    { FORMAT_R8_UNORM, "R8_UNORM", VK_FORMAT_R8_UNORM, 1 },
    { FORMAT_BGRA8_UNORM, "BGRA8_UNORM", VK_FORMAT_B8G8R8A8_UNORM, 4, 1, FORMAT_BGRA8_SRGB },
    { FORMAT_RG8_UNORM, "RG8_UNORM", VK_FORMAT_R8G8_UNORM, 2 },
    { FORMAT_RGBA8_SRGB, "RGBA8_SRGB", VK_FORMAT_R8G8B8A8_SRGB, 4, 1, FORMAT_RGBA8_UNORM },
    { FORMAT_R8_UINT, "R8_UINT", VK_FORMAT_R8_UINT, 1 },
    { FORMAT_RGBA8_UINT, "RGBA8_UINT", VK_FORMAT_R8G8B8A8_UINT, 4 },
    { FORMAT_R16_UNORM, "R16_UNORM", VK_FORMAT_R16_UNORM, 2 },
    { FORMAT_R16_FLOAT, "R16_FLOAT", VK_FORMAT_R16_SFLOAT, 2 },
    { FORMAT_RG16_FLOAT, "RG16_FLOAT", VK_FORMAT_R16G16_SFLOAT, 4 },
    { FORMAT_R16_UINT, "R16_UINT", VK_FORMAT_R16_UINT, 2 },
    { FORMAT_RG16_UINT, "RG16_UINT", VK_FORMAT_R16G16_UINT, 4 },
    { FORMAT_RGBA16_UINT, "RGBA16_UINT", VK_FORMAT_R16G16B16A16_UINT, 8 },
    { FORMAT_R32_FLOAT, "R32_FLOAT", VK_FORMAT_R32_SFLOAT, 4 },
    { FORMAT_R32_UINT, "R32_UINT", VK_FORMAT_R32_UINT, 4 },
    { FORMAT_R32_SINT, "R32_SINT", VK_FORMAT_R32_SINT, 4 },
    { FORMAT_RG32_UINT, "RG32_UINT", VK_FORMAT_R32G32_UINT, 8 },
    { FORMAT_RGBA32_UINT, "RGBA32_UINT", VK_FORMAT_R32G32B32A32_UINT, 16 },
    { FORMAT_D16_UNORM, "D16_UNORM", VK_FORMAT_D16_UNORM, 2 },
    { FORMAT_BC1_UNORM, "BC1_UNORM", VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 4, FORMAT_BC1_SRGB },
    { FORMAT_BC1_SRGB, "BC1_SRGB", VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, 4, FORMAT_BC1_UNORM },
    { FORMAT_BC3_UNORM, "BC3_UNORM", VK_FORMAT_BC3_UNORM_BLOCK, 16, 4, FORMAT_BC3_SRGB },
    { FORMAT_BC3_SRGB, "BC3_SRGB", VK_FORMAT_BC3_SRGB_BLOCK, 16, 4, FORMAT_BC3_UNORM },
    { FORMAT_BC4_UNORM, "BC4_UNORM", VK_FORMAT_BC4_UNORM_BLOCK, 8, 4 },
    { FORMAT_BC5_UNORM, "BC5_UNORM", VK_FORMAT_BC5_UNORM_BLOCK, 16, 4 },
    { FORMAT_BC6H_UFLOAT, "BC6H_UFLOAT", VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, 4 },
    { FORMAT_BC7_UNORM, "BC7_UNORM", VK_FORMAT_BC7_UNORM_BLOCK, 16, 4, FORMAT_BC7_SRGB },
    { FORMAT_BC7_SRGB, "BC7_SRGB", VK_FORMAT_BC7_SRGB_BLOCK, 16, 4, FORMAT_BC7_UNORM },
    { FORMAT_D32_FLOAT_S8_UINT, "D32_FLOAT_S8_UINT", VK_FORMAT_D32_SFLOAT_S8_UINT, 4 }, // the depth's bytes: copies take only that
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

// What shaders, copies and blits see of it: not the stencil.
static VkImageAspectFlags formatAspect(FORMAT format)
{
    return format == FORMAT_D32_FLOAT || format == FORMAT_D16_UNORM || format == FORMAT_D32_FLOAT_S8_UINT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

// All there is of it.
static VkImageAspectFlags imageAspects(FORMAT format)
{
    return formatAspect(format) | (hasStencil(format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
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

FORMAT gpuVkFormatToGpuFormat(VkFormat format)
{
    for (const FormatInfo& info : formatInfos)
    {
        if (info.vkFormat == format)
        {
            return info.format;
        }
    }
    return FORMAT_NONE;
}

VkFormat gpuFormatToVkFormat(FORMAT format)
{
    return formatInfo(format).vkFormat;
}

USAGE_FLAGS gpuVkUsageToGpuUsage(VkImageUsageFlags usage)
{
    uint32_t result = 0;
    if (usage & VK_IMAGE_USAGE_SAMPLED_BIT)
    {
        result = static_cast<uint32_t>(USAGE_SAMPLED) | result;
    }
    if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
    {
        result = static_cast<uint32_t>(USAGE_STORAGE) | result;
    }
    if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
    {
        result = static_cast<uint32_t>(USAGE_COLOR_ATTACHMENT) | result;
    }
    if (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
    {
        result = static_cast<uint32_t>(USAGE_DEPTH_STENCIL_ATTACHMENT) | result;
    }
    if (usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
    {
        result = static_cast<uint32_t>(USAGE_TRANSFER_DST) | result;
    }
    if (usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
    {
        result = static_cast<uint32_t>(USAGE_TRANSFER_SRC) | result;
    }

    return static_cast<USAGE_FLAGS>(result);
}

VkImageUsageFlagBits gpuGpuUsageToVkUsage(USAGE_FLAGS usage)
{
    uint32_t result = 0;
    if (usage & USAGE_SAMPLED)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_SAMPLED_BIT) | result;
    }
    if (usage & USAGE_STORAGE)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_STORAGE_BIT) | result;
    }
    if (usage & USAGE_COLOR_ATTACHMENT)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) | result;
    }
    if (usage & USAGE_DEPTH_STENCIL_ATTACHMENT)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) | result;
    }
    if (usage & USAGE_TRANSFER_DST)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_TRANSFER_DST_BIT) | result;
    }
    if (usage & USAGE_TRANSFER_SRC)
    {
        result = static_cast<uint32_t>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT) | result;
    }

    return static_cast<VkImageUsageFlagBits>(result);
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

static VkImageType imageType(TEXTURE type)
{
    return type == TEXTURE_1D || type == TEXTURE_1D_ARRAY ? VK_IMAGE_TYPE_1D
           : type == TEXTURE_3D                           ? VK_IMAGE_TYPE_3D
                                                          : VK_IMAGE_TYPE_2D;
}

static VkImageViewType imageViewType(TEXTURE type)
{
    switch (type)
    {
    case TEXTURE_1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case TEXTURE_3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case TEXTURE_CUBE:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case TEXTURE_1D_ARRAY:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case TEXTURE_2D_ARRAY:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case TEXTURE_CUBE_ARRAY:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default:
        return VK_IMAGE_VIEW_TYPE_2D;
    }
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

VkBlendOp gpuBlendOpToVkBlendOp(BLEND blend)
{
    switch (blend)
    {
    case BLEND_ADD:
        return VK_BLEND_OP_ADD;
    case BLEND_SUBTRACT:
        return VK_BLEND_OP_SUBTRACT;
    case BLEND_REV_SUBTRACT:
        return VK_BLEND_OP_REVERSE_SUBTRACT;
    case BLEND_MIN:
        return VK_BLEND_OP_MIN;
    case BLEND_MAX:
        return VK_BLEND_OP_MAX;
    default:
        return VK_BLEND_OP_ADD;
    }
}

VkBlendFactor gpuFactorToVkFactor(FACTOR factor)
{
    switch (factor)
    {
    case FACTOR_ZERO:
        return VK_BLEND_FACTOR_ZERO;
    case FACTOR_ONE:
        return VK_BLEND_FACTOR_ONE;
    case FACTOR_SRC_COLOR:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case FACTOR_DST_COLOR:
        return VK_BLEND_FACTOR_DST_COLOR;
    case FACTOR_SRC_ALPHA:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case FACTOR_ONE_MINUS_SRC_COLOR:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case FACTOR_ONE_MINUS_DST_COLOR:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case FACTOR_ONE_MINUS_SRC_ALPHA:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case FACTOR_DST_ALPHA:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case FACTOR_ONE_MINUS_DST_ALPHA:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    default:
        return VK_BLEND_FACTOR_ONE;
    }
}

VkCompareOp gpuOpToVkCompareOp(OP op)
{
    switch (op)
    {
    case OP_NEVER:
        return VK_COMPARE_OP_NEVER;
    case OP_LESS:
        return VK_COMPARE_OP_LESS;
    case OP_EQUAL:
        return VK_COMPARE_OP_EQUAL;
    case OP_LESS_EQUAL:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case OP_GREATER:
        return VK_COMPARE_OP_GREATER;
    case OP_NOT_EQUAL:
        return VK_COMPARE_OP_NOT_EQUAL;
    case OP_GREATER_EQUAL:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case OP_ALWAYS:
        return VK_COMPARE_OP_ALWAYS;
    default:
        return VK_COMPARE_OP_ALWAYS;
    }
}

VkIndexType gpuIndexTypeToVkIndexType(INDEX_TYPE indexType)
{
    switch (indexType)
    {
    case INDEX_TYPE_UINT16:
        return VK_INDEX_TYPE_UINT16;
    case INDEX_TYPE_UINT32:
        return VK_INDEX_TYPE_UINT32;
    default:
        return VK_INDEX_TYPE_UINT32;
    }
}

VkStencilOp gpuOpToVkStencilOp(OP op)
{
    switch (op)
    {
    case OP_KEEP:
        return VK_STENCIL_OP_KEEP;
    case OP_ZERO:
        return VK_STENCIL_OP_ZERO;
    case OP_REPLACE:
        return VK_STENCIL_OP_REPLACE;
    case OP_INCREMENT:
        return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case OP_DECREMENT:
        return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    case OP_INCREMENT_CLAMP:
        return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case OP_DECREMENT_CLAMP:
        return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case OP_INVERT:
        return VK_STENCIL_OP_INVERT;
    default:
        return VK_STENCIL_OP_KEEP;
    }
}

// A buffer over the whole of its own VkDeviceMemory, bound at its start: a pool's block, or an
// allocation of its own (descriptor heaps). `address` and `ptr` are the buffer's start, so a pointer
// into it is at offset (pointer - address) both in the buffer and in the memory.
struct MemoryPool;
struct Allocation
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t heap = 0; // of the device's memory
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
    void* ptr = nullptr;
    VkBufferUsageFlags usage = 0;
    MemoryPool* pool = nullptr; // whose block it is, if it is one: what's in it is handed out by range
};

// gpuMalloc's pools. A buffer with memory of its own takes the driver 50 to 100 us, so each kind of
// memory is a few large blocks, made up front (gpuReserveMemory) or when the pool runs out. An
// allocation is a range of one. Its pointer is the block's plus an offset, and any pointer into it
// leads back to the block by the block's start. A block that nothing is left in goes back to the
// driver (poolFree), so only what holds the pool's mutex may point to one.
struct NamedBytes
{
    uint64_t bytes = 0;
    std::string name; // gpuMalloc's, if it was given one
};
struct NamedMemory
{
    const char* memory = ""; // its MEMORY
    VkDeviceAddress address = 0;
    uintptr_t ptr = 0; // for the CPU, if it has an address there
    NamedBytes range;
};
struct MemoryBlock
{
    Allocation alloc;
    RangeAllocator ranges;
    std::map<uint64_t, NamedBytes> live; // by offset
    std::deque<NamedMemory> freed;       // the last few that were, the latest first
};
struct MemoryPool
{
    std::mutex mutex;
    std::vector<std::unique_ptr<MemoryBlock>> blocks;
    VkBufferUsageFlags usage = 0;
    VkMemoryPropertyFlags properties = 0;
    VkDeviceSize blockSize = 0;
    VkDeviceSize keep = 0; // gpuReserveMemory's bytes, which stay
    const char* name = "";
    GpuMemoryStats stats = {};

    auto blockAt(VkDeviceAddress start)
    {
        return std::find_if(blocks.begin(), blocks.end(), [&](const auto& block)
                            { return block->alloc.address == start; });
    }
};

struct VulkanInstance
{
    vkb::Instance instance;
    vkb::InstanceDispatchTable instanceDispatchTable;
    std::vector<const char*> requiredDeviceExtensions;
    std::vector<GpuDeviceDesc> deviceDescs;
    bool windowing = false; // has the surface extensions; false on a headless host
    bool saidNoDevices = false;
    bool mayAskForReports = true; // with VK_KHR_device_fault: an older validation layer would complain about it

    // The devices the API can run on, in gpuCreateDevice's index order.
    auto selectDevices() const
    {
        vkb::PhysicalDeviceSelector selector{ instance };
        selector.add_required_extensions(requiredDeviceExtensions);
        if (windowing)
        {
            // Surfaces come after the device. Not said on a headless host:
            // vk-bootstrap enables VK_KHR_swapchain for it.
            selector.defer_surface_initialization();
        }
        return selector.select_devices();
    }

    // Says, once, why selectDevices found none.
    void reportNoDevices(const vkb::Result<std::vector<vkb::PhysicalDevice>>& devices)
    {
        if (saidNoDevices)
        {
            return;
        }
        saidNoDevices = true;
        std::string why;
        for (const std::string& device : devices.detailed_failure_reasons())
        {
            why += "\n  " + device;
        }
        report("no GPU here can be used: %s", why.empty() ? devices.error().message().c_str() : why.c_str());
    }

    static VulkanInstance* create()
    {
        VulkanInstance* inst = new VulkanInstance();

        std::vector<const char*> requiredInstanceExtensions = {};
        std::vector<const char*> optionalInstanceExtensions = {};
        // Enabled when available so tools (and the test harness) can attach a
        // VK_EXT_debug_utils messenger to observe validation messages.
        optionalInstanceExtensions.push_back("VK_EXT_debug_utils");
        // The baseline is a modern desktop GPU (the blog's min spec: Turing,
        // RDNA2, Xe1), which has all of these. VK_KHR_cooperative_matrix is not
        // part of the API -- only CoopMat shaders use it -- so it is optional
        // (see GpuDeviceDesc::cooperativeMatrix) rather than hiding every GPU
        // without it.
        inst->requiredDeviceExtensions = {
            VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME,
            VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME
        };

#ifdef GPU_SURFACE_EXTENSION
        // The window-system surface extension is platform dependent, on Linux
        // even per system (Wayland / Xlib / Xcb). Enable whichever the running
        // system provides instead of hard-requiring one. VK_KHR_display / VK_KHR_display_swapchain
        // are for direct-to-display rendering and are not exposed by typical
        // desktop drivers (e.g. Mesa RADV), so requiring them filters out every
        // GPU and must not be done here.
#ifdef _WIN32
        const std::vector<const char*> platformSurfaceExtensions = { "VK_KHR_win32_surface" };
#else
        const std::vector<const char*> platformSurfaceExtensions = {
            "VK_KHR_wayland_surface",
            "VK_KHR_xlib_surface",
            "VK_KHR_xcb_surface"
        };
#endif
#endif // GPU_SURFACE_EXTENSION
#ifdef GPU_RAY_TRACING_EXTENSION
        inst->requiredDeviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        inst->requiredDeviceExtensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        inst->requiredDeviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        inst->requiredDeviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
#endif // GPU_RAY_TRACING_EXTENSION

        vkb::InstanceBuilder instanceBuilder;

        // Enable optional instance extensions only when the running system
        // exposes them (InstanceBuilder::enable_extensions hard-fails on a
        // missing extension, so filter first via SystemInfo).
        auto systemInfoRet = vkb::SystemInfo::get_system_info();
        if (systemInfoRet.has_value())
        {
#ifdef GPU_SURFACE_EXTENSION
            if (systemInfoRet->is_extension_available(VK_KHR_SURFACE_EXTENSION_NAME))
            {
                for (const char* ext : platformSurfaceExtensions)
                {
                    if (systemInfoRet->is_extension_available(ext))
                    {
                        requiredInstanceExtensions.push_back(ext);
                        inst->windowing = true;
                    }
                }
            }
#endif // GPU_SURFACE_EXTENSION
            for (const char* ext : optionalInstanceExtensions)
            {
                if (systemInfoRet->is_extension_available(ext))
                {
                    requiredInstanceExtensions.push_back(ext);
                }
            }
        }

        if (inst->windowing)
        {
            requiredInstanceExtensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
            inst->requiredDeviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        }
        else
        {
            // No window system (a headless host, or a Vulkan loader or driver
            // built without WSI): offscreen rendering still works, but
            // vk-bootstrap fails to build an instance without surface
            // extensions unless told it is headless. VK_KHR_swapchain depends
            // on VK_KHR_surface, so it is not asked for either.
            instanceBuilder.set_headless(true);
        }

        // Validation is opt-in via NGAPI_VALIDATION (the test harness sets it):
        // the validation layer wraps every command with a global lock and adds
        // ~10us per recorded command, which both serializes multithreaded
        // recording and dominates single-threaded recording time.
        const bool enableValidation = isOn("NGAPI_VALIDATION");
        if (enableValidation && systemInfoRet.has_value())
        {
            for (const VkLayerProperties& layer : systemInfoRet->available_layers)
            {
                if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0)
                {
                    inst->mayAskForReports = layer.specVersion >= DEVICE_FAULT_SINCE;
                }
            }
        }

        auto instanceRet = instanceBuilder
                               .request_validation_layers(enableValidation)
                               .require_api_version(VK_API_VERSION_1_4)
                               .enable_extensions(requiredInstanceExtensions)
                               .build();

        if (!instanceRet.has_value())
        {
            report("can't create the instance: %s", instanceRet.error().message().c_str());
            delete inst;
            return nullptr;
        }

        inst->instance = instanceRet.value();
        inst->instanceDispatchTable = inst->instance.make_table();

        return inst;
    }

    ~VulkanInstance()
    {
        vkb::destroy_instance(instance);
    }
};

VulkanInstance* vulkanInstance = nullptr;

// Optional VK_KHR_cooperative_matrix: enabled by gpuCreateDevice and reported
// by gpuDeviceDesc when the device has the extension and its feature.
static bool supportsCooperativeMatrix(const vkb::PhysicalDevice& physicalDevice)
{
    const std::vector<std::string> available = physicalDevice.get_available_extensions();
    if (std::find(available.begin(), available.end(), VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == available.end())
    {
        return false;
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrixFeatures = {};
    cooperativeMatrixFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 features = {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &cooperativeMatrixFeatures;
    vulkanInstance->instanceDispatchTable.getPhysicalDeviceFeatures2(physicalDevice, &features);
    return cooperativeMatrixFeatures.cooperativeMatrix == VK_TRUE;
}

struct VulkanDevice
{
    // Back-reference to the global instance
    VulkanInstance* inst = nullptr;

    // VkBootstrap objects
    vkb::PhysicalDevice physicalDevice;
    vkb::Device device;
    vkb::DispatchTable dispatchTable;

    // Debug-label commands (VK_EXT_debug_utils). Loaded only when NGAPI_MARKERS
    // is set and the instance extension is present; otherwise null, and the
    // gpu*Marker entry points become no-ops.
    PFN_vkCmdBeginDebugUtilsLabelEXT cmdBeginDebugUtilsLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT cmdEndDebugUtilsLabel = nullptr;
    PFN_vkCmdInsertDebugUtilsLabelEXT cmdInsertDebugUtilsLabel = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT setDebugUtilsObjectName = nullptr;

    // The queues in use, which don't move, and by QUEUE the one that does it.
    std::deque<DeviceQueue> queues;
    DeviceQueue* queueOf[3] = {};
    // For memory and textures to work on all of them. A driver either lets any queue
    // use them as they are, or has to be told the families that will.
    std::vector<uint32_t> queueFamilies;
    bool tellBuffersFamilies = false;
    bool tellImagesFamilies = false;

    // What the library has to do on the GPU itself, which goes along with a
    // submission (submitToQueue) so that nothing has to wait for it. All
    // guarded by submitMutex, but newTextures.
    std::unordered_set<GpuTexture> newTextures; // still in VK_IMAGE_LAYOUT_UNDEFINED
    std::vector<VkSemaphore> acquires;          // of swapchain images; signaled when they can be drawn to
    std::vector<VkSemaphore> acquireFreeList;
    std::atomic<bool> lost = false;
    std::atomic<bool> saidLost = false;
    std::atomic<bool> driverNoticed = true; // that the device is lost, if it is: see haveDriverNotice
    // For whyLost: the device has VK_KHR_device_fault, or else VK_EXT_device_fault.
    PFN_vkGetDeviceFaultReportsKHR getDeviceFaultReports = nullptr;
    bool tellsFaults = false;
    bool marksParts = false;  // the device has VK_AMD_buffer_marker: see mark
    bool tellsBudget = false; // the device has VK_EXT_memory_budget: see available
    std::string whereLost;    // for the message about that; not changed once `lost` is set
    VkSampler defaultSampler = VK_NULL_HANDLE;
    std::map<VkPipelineBindPoint, VkPipelineLayout> layout;
    VkDescriptorSetLayout textureSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout rwTextureSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout samplerSetLayout = VK_NULL_HANDLE;

    // Thread safety. submitMutex serializes the externally-synchronized
    // VkQueues (submits, presents) and what DeviceQueue has for them;
    // newTexturesMutex is apart from it, as creating a texture shouldn't have
    // to wait for a present, and is taken after it when both are;
    // allocationsMutex guards the allocation maps (lookups dominate);
    // samplerMutex guards static-sampler slot allocation at pipeline creation.
    std::mutex submitMutex;
    std::mutex newTexturesMutex;
    std::shared_mutex allocationsMutex;
    std::mutex samplerMutex;
    std::mutex poolFreeListMutex;

    // Vulkan structs
    VkPhysicalDeviceMemoryProperties memoryProperties = {};
    VkPhysicalDeviceProperties2 physicalDeviceProperties2 = {};
    VkPhysicalDeviceDescriptorBufferPropertiesEXT descriptorBufferProperties = {};
    // Subgroup-size limits; cooperative-matrix pipelines pin a required,
    // fully-populated subgroup size and must stay within [min, max].
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupSizeControlProperties = {};
    VkPhysicalDeviceMaintenance3Properties allocationProperties = {};
    VkPhysicalDeviceMaintenance4Properties bufferProperties = {};
#ifdef GPU_RAY_TRACING_EXTENSION
    VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationStructureProperties = {};
#endif // GPU_RAY_TRACING_EXTENSION

    // Allocation tracking: every buffer by its start, the device address and (mapped) the host
    // pointer, to find the one a pointer is in.
    std::map<VkDeviceAddress, Allocation> allocationsByAddress;
    std::map<uintptr_t, Allocation> allocationsByPtr;
    // MEMORY_DESCRIPTOR allocations, which have no pool. Shared with the command buffers that use them.
    std::map<VkDeviceAddress, std::shared_ptr<const NamedBytes>> liveDescriptors;
    VkDeviceSize taken[VK_MAX_MEMORY_HEAPS] = {}; // by all allocations, from each of the device's heaps
    std::deque<NamedMemory> freedMemory;          // what was in the last few that were freed, the latest first: the GPU can crash there
    Allocation samplerDescriptors;
    // gpuMalloc's pools, by MEMORY: DEFAULT, GPU, READBACK (MEMORY_DESCRIPTOR: allocations of their own).
    MemoryPool pools[3];

    // Static samplers (STATIC_SAMPLER in Sampler.h): hardware samplers created
    // on demand at pipeline creation, deduplicated by packed state. Slot 0 is
    // the default sampler.
    std::map<uint64_t, uint32_t> staticSamplerSlots; // packed state -> heap slot
    std::vector<VkSampler> staticSamplers;
    uint32_t nextSamplerSlot = 1;

    // Buffer descriptor sets
    VkDeviceSize descriptorSetLayoutSize = 0;
    VkDeviceSize descriptorSetLayoutOffset = 0;
    VkDeviceSize rwDescriptorSetLayoutSize = 0;
    VkDeviceSize rwDescriptorSetLayoutOffset = 0;
    VkDeviceSize samplerDescriptorSetLayoutSize = 0;
    VkDeviceSize samplerDescriptorSetLayoutOffset = 0;

    // What each FORMAT can be used for, by FORMAT.
    VkFormatFeatureFlags2 formatFeatures[std::size(formatInfos)] = {};
    bool cubeArrays = false; // the device has the imageCubeArray feature
    // gpuSetBlendState works: the device has VK_EXT_extended_dynamic_state3.
    bool dynamicBlend = false;
    bool fullBarriers = false; // NGAPI_FULL_BARRIERS: see beforeWork
    std::atomic<bool> reportedNoDynamicBlend = false;

    // Descriptors
    uint32_t descriptorCount = 0; // of each texture heap: GpuDeviceOptions::textureHeapSize
    static constexpr uint32_t samplerCount = 1024;
    GpuPipeline patchDescriptorsPipeline = nullptr;
    void* descriptorDataCpu = nullptr;   // the raw descriptor data, possibly out of order
    void* rwDescriptorDataCpu = nullptr; // the raw read/write descriptor data, possibly out of order
    // Slot allocation in descriptorDataCpu [0] / rwDescriptorDataCpu [1]:
    // slots are handed out once per view and returned when its texture is destroyed.
    std::mutex patchSlotMutex;
    uint32_t nextPatchSlot[2] = { 0, 0 };
    std::vector<uint32_t> freePatchSlots[2];

    // Which of the device's queues to use for each QUEUE. Returns all to create.
    std::vector<vkb::CustomQueueDescription> chooseQueues()
    {
        const std::vector<VkQueueFamilyProperties> families = physicalDevice.get_queue_families();
        std::vector<uint32_t> counts(families.size(), 1); // presenting may be up to any of them
        const auto find = [&](auto suits) -> DeviceQueue*
        {
            for (uint32_t i = 0; i < families.size(); i++)
            {
                if (suits(families[i]))
                {
                    queues.push_back({ .family = i, .timestamps = families[i].timestampValidBits != 0 });
                    queueFamilies.push_back(i);
                    return &queues.back();
                }
            }
            return nullptr;
        };

        DeviceQueue* graphics = find([](const VkQueueFamilyProperties& family)
                                     { return (family.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0; });
        DeviceQueue* compute = find([](const VkQueueFamilyProperties& family)
                                    { return (family.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == VK_QUEUE_COMPUTE_BIT; });
        // Not one that is there for video, nor one that can't copy just any part of
        // a texture.
        DeviceQueue* transfer = find([](const VkQueueFamilyProperties& family)
                                     {
                                         const VkExtent3D& granularity = family.minImageTransferGranularity;
                                         return (family.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                                                !(family.queueFlags & ~(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_PROTECTED_BIT)) &&
                                                granularity.width == 1 && granularity.height == 1 && granularity.depth == 1; });
        if (transfer == nullptr && compute != nullptr && families[compute->family].queueCount > 1)
        {
            counts[compute->family] = 2;
            queues.push_back({ .family = compute->family, .index = 1, .timestamps = compute->timestamps });
            transfer = &queues.back();
        }
        queueOf[QUEUE_GRAPHICS] = graphics;
        queueOf[QUEUE_COMPUTE] = compute != nullptr ? compute : graphics;
        queueOf[QUEUE_TRANSFER] = transfer != nullptr ? transfer : queueOf[QUEUE_COMPUTE];

        std::vector<vkb::CustomQueueDescription> descriptions;
        for (uint32_t i = 0; i < families.size(); i++)
        {
            descriptions.push_back(vkb::CustomQueueDescription(i, std::vector<float>(counts[i], 1.0f)));
        }
        return descriptions;
    }

    // Whether textures can be used by all queues as they are, which VK_KHR_maintenance9
    // tells. (Memory always can with it.)
    bool sharesImages()
    {
#ifdef VK_KHR_maintenance9
        uint32_t count = 0;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceQueueFamilyProperties2(physicalDevice, &count, nullptr);
        std::vector<VkQueueFamilyOwnershipTransferPropertiesKHR> transfers(count, { .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR });
        std::vector<VkQueueFamilyProperties2> properties(count, { .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2 });
        for (uint32_t i = 0; i < count; i++)
        {
            properties[i].pNext = &transfers[i];
        }
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceQueueFamilyProperties2(physicalDevice, &count, properties.data());
        for (uint32_t from : queueFamilies)
        {
            for (uint32_t to : queueFamilies)
            {
                if (from != to && !(transfers[from].optimalImageTransferToQueueFamilies & (1u << to)))
                {
                    return false;
                }
            }
        }
        return true;
#else
        return false;
#endif
    }

    static VulkanDevice* createVulkan(uint32_t deviceIndex, const GpuDeviceOptions& options)
    {
        if (vulkanInstance == nullptr)
        {
            return nullptr;
        }

        VulkanDevice* vulkanDevice = new VulkanDevice();
        vulkanDevice->inst = vulkanInstance;

        auto physicalDevicesRet = vulkanInstance->selectDevices();
        if (!physicalDevicesRet.has_value())
        {
            vulkanInstance->reportNoDevices(physicalDevicesRet);
            delete vulkanDevice;
            return nullptr;
        }
        if (deviceIndex >= physicalDevicesRet.value().size())
        {
            report("can't create device %u: there are only %zu", deviceIndex, physicalDevicesRet.value().size());
            delete vulkanDevice;
            return nullptr;
        }

        vulkanDevice->physicalDevice = physicalDevicesRet.value()[deviceIndex];

#ifdef GPU_RAY_TRACING_EXTENSION
        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures = {};
        rayQueryFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        rayQueryFeatures.rayQuery = VK_TRUE;

        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures = {};
        accelerationStructureFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        accelerationStructureFeatures.accelerationStructure = VK_TRUE;
#endif // GPU_RAY_TRACING_EXTENSION

        VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptorBufferFeatures = {};
        descriptorBufferFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
        descriptorBufferFeatures.descriptorBuffer = VK_TRUE;

        // Cooperative matrix (CoopMat in shaders) is a device feature gated by
        // VK_KHR_cooperative_matrix; it also requires the Vulkan memory model
        // (enabled in the Vulkan 1.2 feature block below). Optional.
        const bool cooperativeMatrix = supportsCooperativeMatrix(vulkanDevice->physicalDevice);
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrixFeatures = {};
        cooperativeMatrixFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        cooperativeMatrixFeatures.cooperativeMatrix = VK_TRUE;

        // The mesh shader extension is required, but its features must be
        // enabled too, or every meshlet pipeline is invalid.
        VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeatures = {};
        meshShaderFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        meshShaderFeatures.meshShader = VK_TRUE;
        meshShaderFeatures.taskShader = VK_TRUE;

        VkPhysicalDeviceVulkan13Features physicalDeviceVulkan13Features = {};
        physicalDeviceVulkan13Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        physicalDeviceVulkan13Features.synchronization2 = VK_TRUE;
        physicalDeviceVulkan13Features.dynamicRendering = VK_TRUE;
        // Required to pin a fixed, fully-populated subgroup size on the
        // cooperative-matrix (CoopMat) compute pipeline.
        physicalDeviceVulkan13Features.subgroupSizeControl = VK_TRUE;
        physicalDeviceVulkan13Features.computeFullSubgroups = VK_TRUE;

        VkPhysicalDeviceVulkan12Features physicalDeviceVulkan12Features = {};
        physicalDeviceVulkan12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        physicalDeviceVulkan12Features.timelineSemaphore = VK_TRUE;
        physicalDeviceVulkan12Features.bufferDeviceAddress = VK_TRUE;
        physicalDeviceVulkan12Features.runtimeDescriptorArray = VK_TRUE;
        physicalDeviceVulkan12Features.descriptorBindingVariableDescriptorCount = VK_TRUE; // see createPipelineLayout
        physicalDeviceVulkan12Features.shaderInt8 = VK_TRUE;
        physicalDeviceVulkan12Features.samplerMirrorClampToEdge = VK_TRUE; // MIRROR_CLAMP address mode
        physicalDeviceVulkan12Features.vulkanMemoryModel = VK_TRUE;        // required by VK_KHR_cooperative_matrix
        physicalDeviceVulkan12Features.vulkanMemoryModelDeviceScope = VK_TRUE;
        physicalDeviceVulkan12Features.drawIndirectCount = VK_TRUE; // gpuDrawIndexedInstancedIndirectMulti
        physicalDeviceVulkan12Features.shaderFloat16 = VK_TRUE;     // half types in shaders (e.g. fp16 CoopMat inputs)
#ifndef _WIN32
        physicalDeviceVulkan12Features.storagePushConstant8 = VK_TRUE;
#endif

        // Threads side by side using different textures of the heap. Every
        // desktop device can, but not having it is no reason to refuse one.
        VkPhysicalDeviceVulkan12Features supported = {};
        supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        // For gpuSetBlendState. Optional too.
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT supportedState3 = {};
        supportedState3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
        // For whyLost. Optional too, and newer drivers have the second, which can tell more.
        VkPhysicalDeviceFaultFeaturesEXT supportedFaults = {};
        supportedFaults.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        supportedState3.pNext = &supportedFaults;
        VkPhysicalDeviceFaultFeaturesKHR supportedReports = {};
        supportedReports.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR;
        if (vulkanInstance->mayAskForReports && vulkanDevice->physicalDevice.is_extension_present(VK_KHR_DEVICE_FAULT_EXTENSION_NAME))
        {
            supportedFaults.pNext = &supportedReports;
        }
        supported.pNext = &supportedState3;
        VkPhysicalDeviceFeatures2 supported2 = {};
        supported2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        supported2.pNext = &supported;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceFeatures2(vulkanDevice->physicalDevice, &supported2);
        physicalDeviceVulkan12Features.shaderSampledImageArrayNonUniformIndexing = supported.shaderSampledImageArrayNonUniformIndexing;
        physicalDeviceVulkan12Features.shaderStorageImageArrayNonUniformIndexing = supported.shaderStorageImageArrayNonUniformIndexing;

        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT dynamicState3Features = {};
        dynamicState3Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
        dynamicState3Features.extendedDynamicState3ColorBlendEnable = VK_TRUE;
        dynamicState3Features.extendedDynamicState3ColorBlendEquation = VK_TRUE;
        dynamicState3Features.extendedDynamicState3ColorWriteMask = VK_TRUE;
        vulkanDevice->dynamicBlend = supportedState3.extendedDynamicState3ColorBlendEnable &&
                                     supportedState3.extendedDynamicState3ColorBlendEquation &&
                                     supportedState3.extendedDynamicState3ColorWriteMask &&
                                     vulkanDevice->physicalDevice.enable_extension_if_present(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);

        VkPhysicalDeviceFaultFeaturesEXT faultFeatures = {};
        faultFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        faultFeatures.deviceFault = VK_TRUE;
        VkPhysicalDeviceFaultFeaturesKHR reportFeatures = {};
        reportFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR;
        reportFeatures.deviceFault = VK_TRUE;
        reportFeatures.deviceFaultReportMasked = supportedReports.deviceFaultReportMasked; // also those the driver doesn't count as a loss
        const bool tellsReports = supportedReports.deviceFault && vulkanDevice->physicalDevice.enable_extension_if_present(VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
        vulkanDevice->tellsFaults = !tellsReports && supportedFaults.deviceFault && vulkanDevice->physicalDevice.enable_extension_if_present(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);

        vulkanDevice->marksParts = vulkanDevice->physicalDevice.enable_extension_if_present(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        vulkanDevice->tellsBudget = vulkanDevice->physicalDevice.enable_extension_if_present(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

        vulkanDevice->physicalDevice.features.shaderInt64 = VK_TRUE;
        vulkanDevice->physicalDevice.features.samplerAnisotropy = VK_TRUE; // static samplers can request anisotropy
        // Each on its own, as a device may have only some of them.
        const auto enableIfPresent = [&](VkBool32 VkPhysicalDeviceFeatures::* feature)
        {
            VkPhysicalDeviceFeatures features = {};
            features.*feature = VK_TRUE;
            return vulkanDevice->physicalDevice.enable_features_if_present(features);
        };
        // What some textures need; without it gpuTextureSupported turns them down.
        enableIfPresent(&VkPhysicalDeviceFeatures::textureCompressionBC);
        vulkanDevice->cubeArrays = enableIfPresent(&VkPhysicalDeviceFeatures::imageCubeArray);
        // Colour targets with write masks of their own, or of formats that can't
        // all be blended.
        enableIfPresent(&VkPhysicalDeviceFeatures::independentBlend);
        // gpuDrawIndexedInstancedIndirectMulti without a count, and what
        // GpuIndirectDrawArgs::firstInstance needs.
        enableIfPresent(&VkPhysicalDeviceFeatures::multiDrawIndirect);
        enableIfPresent(&VkPhysicalDeviceFeatures::drawIndirectFirstInstance);

#ifdef GPU_RAY_TRACING_EXTENSION
#endif // GPU_RAY_TRACING_EXTENSION
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceMemoryProperties(vulkanDevice->physicalDevice, &vulkanDevice->memoryProperties);

        vulkanDevice->descriptorBufferProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
        vulkanDevice->subgroupSizeControlProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        vulkanDevice->descriptorBufferProperties.pNext = &vulkanDevice->subgroupSizeControlProperties;
        vulkanDevice->allocationProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        vulkanDevice->bufferProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
        vulkanDevice->allocationProperties.pNext = &vulkanDevice->bufferProperties;
        vulkanDevice->subgroupSizeControlProperties.pNext = &vulkanDevice->allocationProperties;
#ifdef GPU_RAY_TRACING_EXTENSION
        vulkanDevice->accelerationStructureProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        vulkanDevice->bufferProperties.pNext = &vulkanDevice->accelerationStructureProperties;
#endif // GPU_RAY_TRACING_EXTENSION
        vulkanDevice->physicalDeviceProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        vulkanDevice->physicalDeviceProperties2.pNext = &vulkanDevice->descriptorBufferProperties;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceProperties2(vulkanDevice->physicalDevice, &vulkanDevice->physicalDeviceProperties2);
        vulkanDevice->setupPools();
        vulkanDevice->setupTextures(options);

        if (cooperativeMatrix)
        {
            vulkanDevice->physicalDevice.enable_extension_if_present(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }

        const std::vector<vkb::CustomQueueDescription> queueDescriptions = vulkanDevice->chooseQueues();
        const bool severalFamilies = vulkanDevice->queueFamilies.size() > 1;
        vulkanDevice->tellBuffersFamilies = severalFamilies;
        vulkanDevice->tellImagesFamilies = severalFamilies;
#ifdef VK_KHR_maintenance9
        VkPhysicalDeviceMaintenance9FeaturesKHR maintenance9Features = {};
        maintenance9Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR;
        maintenance9Features.maintenance9 = VK_TRUE;
        const bool maintenance9 = severalFamilies && vulkanDevice->physicalDevice.enable_extension_if_present(VK_KHR_MAINTENANCE_9_EXTENSION_NAME);
        if (maintenance9)
        {
            vulkanDevice->tellBuffersFamilies = false;
            vulkanDevice->tellImagesFamilies = !vulkanDevice->sharesImages();
        }
#endif

        vkb::DeviceBuilder deviceBuilder{ vulkanDevice->physicalDevice };
        deviceBuilder.custom_queue_setup(queueDescriptions);
#ifdef VK_KHR_maintenance9
        if (maintenance9)
        {
            deviceBuilder.add_pNext(&maintenance9Features);
        }
#endif
        deviceBuilder
            .add_pNext(&physicalDeviceVulkan12Features)
            .add_pNext(&physicalDeviceVulkan13Features)
            .add_pNext(&descriptorBufferFeatures)
            .add_pNext(&meshShaderFeatures);
        if (cooperativeMatrix)
        {
            deviceBuilder.add_pNext(&cooperativeMatrixFeatures);
        }
        if (vulkanDevice->dynamicBlend)
        {
            deviceBuilder.add_pNext(&dynamicState3Features);
        }
        if (vulkanDevice->tellsFaults)
        {
            deviceBuilder.add_pNext(&faultFeatures);
        }
        if (tellsReports)
        {
            deviceBuilder.add_pNext(&reportFeatures);
        }
#ifdef GPU_RAY_TRACING_EXTENSION
        deviceBuilder
            .add_pNext(&rayQueryFeatures)
            .add_pNext(&accelerationStructureFeatures);
#endif // GPU_RAY_TRACING_EXTENSION
        auto deviceRet = deviceBuilder.build();
        if (!deviceRet.has_value())
        {
            report("can't create device %u: %s", deviceIndex, deviceRet.error().message().c_str());
            delete vulkanDevice;
            return nullptr;
        }
        vulkanDevice->device = deviceRet.value();
        vulkanDevice->dispatchTable = vulkanDevice->device.make_table();
        if (tellsReports)
        {
            vulkanDevice->getDeviceFaultReports = reinterpret_cast<PFN_vkGetDeviceFaultReportsKHR>(
                vulkanDevice->device.fp_vkGetDeviceProcAddr(vulkanDevice->device.device, "vkGetDeviceFaultReportsKHR"));
        }

        // VK_EXT_debug_utils is an instance extension whose command-buffer label
        // functions are device-dispatchable. Load them lazily only when the user
        // opts in via NGAPI_MARKERS; if the extension wasn't enabled the loader
        // returns null and every marker call short-circuits.
        if (isOn("NGAPI_MARKERS"))
        {
            VkDevice vkDevice = vulkanDevice->device.device;
            PFN_vkGetDeviceProcAddr getDeviceProcAddr = vulkanDevice->device.fp_vkGetDeviceProcAddr;
            vulkanDevice->cmdBeginDebugUtilsLabel = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(getDeviceProcAddr(vkDevice, "vkCmdBeginDebugUtilsLabelEXT"));
            vulkanDevice->cmdEndDebugUtilsLabel = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(getDeviceProcAddr(vkDevice, "vkCmdEndDebugUtilsLabelEXT"));
            vulkanDevice->cmdInsertDebugUtilsLabel = reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(getDeviceProcAddr(vkDevice, "vkCmdInsertDebugUtilsLabelEXT"));
        }
        if (isOn("NGAPI_MARKERS") || isOn("NGAPI_VALIDATION"))
        {
            vulkanDevice->setDebugUtilsObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
                vulkanDevice->device.fp_vkGetDeviceProcAddr(vulkanDevice->device.device, "vkSetDebugUtilsObjectNameEXT"));
        }

        vulkanDevice->fullBarriers = isOn("NGAPI_FULL_BARRIERS");
        if (vulkanDevice->fullBarriers)
        {
            report("NGAPI_FULL_BARRIERS is on: every command waits for all before it, which is slow");
        }

        VkSemaphoreTypeCreateInfo timelineInfo = {};
        timelineInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timelineInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo progressInfo = {};
        progressInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        progressInfo.pNext = &timelineInfo;
        VkResult result = VK_SUCCESS;
        for (DeviceQueue& queue : vulkanDevice->queues)
        {
            vulkanDevice->dispatchTable.getDeviceQueue(queue.family, queue.index, &queue.queue);
            result = result == VK_SUCCESS ? vulkanDevice->dispatchTable.createSemaphore(&progressInfo, nullptr, &queue.progress) : result;
        }

        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;
        result = result == VK_SUCCESS ? vulkanDevice->dispatchTable.createSampler(&samplerInfo, nullptr, &vulkanDevice->defaultSampler) : result;
        result = result == VK_SUCCESS ? vulkanDevice->createPipelineLayout() : result;
        if (result != VK_SUCCESS)
        {
            report("can't create device %u: %s", deviceIndex, reason(result).c_str());
            delete vulkanDevice;
            return nullptr;
        }

        return vulkanDevice;
    }

    ~VulkanDevice()
    {
        if (device.device == VK_NULL_HANDLE)
        {
            return; // createVulkan didn't get that far
        }
        dispatchTable.deviceWaitIdle();

        for (DeviceQueue& queue : queues)
        {
            for (auto& used : queue.inUse)
            {
                queue.freePools.push_back(std::move(used.pool));
                dispatchTable.destroySemaphore(used.acquire, nullptr);
            }
            for (CommandPool& pool : queue.freePools)
            {
                dispatchTable.destroyCommandPool(pool.pool, nullptr);
                for (VkEvent event : pool.events)
                {
                    dispatchTable.destroyEvent(event, nullptr);
                }
                dispatchTable.destroyEvent(pool.end, nullptr);
                for (VkQueryPool timestamps : pool.timestamps)
                {
                    dispatchTable.destroyQueryPool(timestamps, nullptr);
                }
            }
            dispatchTable.destroySemaphore(queue.progress, nullptr);
        }
        for (auto semaphore : acquireFreeList)
        {
            dispatchTable.destroySemaphore(semaphore, nullptr);
        }
        for (auto semaphore : acquires) // of images that a lost device didn't draw to
        {
            dispatchTable.destroySemaphore(semaphore, nullptr);
        }
        acquireFreeList.clear();

        if (patchDescriptorsPipeline != nullptr)
        {
            dispatchTable.destroyPipeline(patchDescriptorsPipeline->pipeline, nullptr);
            delete patchDescriptorsPipeline;
        }

        while (!liveDescriptors.empty())
        {
            freeAllocation(findAllocation(liveDescriptors.begin()->first));
        }
        for (auto& pool : pools)
        {
            for (auto& block : pool.blocks)
            {
                freeAllocation(block->alloc);
            }
            pool.blocks.clear();
        }

        dispatchTable.destroySampler(defaultSampler, nullptr);
        for (auto sampler : staticSamplers)
        {
            dispatchTable.destroySampler(sampler, nullptr);
        }
        dispatchTable.destroyDescriptorSetLayout(textureSetLayout, nullptr);
        dispatchTable.destroyDescriptorSetLayout(rwTextureSetLayout, nullptr);
        dispatchTable.destroyDescriptorSetLayout(samplerSetLayout, nullptr);
        dispatchTable.destroyPipelineLayout(layout[VK_PIPELINE_BIND_POINT_GRAPHICS], nullptr);
        dispatchTable.destroyPipelineLayout(layout[VK_PIPELINE_BIND_POINT_COMPUTE], nullptr);
        // dispatchTable.destroyPipelineLayout(layout[VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR], nullptr);
        vkb::destroy_device(device);
    }

    bool descriptorsNeedPatching()
    {
        return descriptorBufferProperties.sampledImageDescriptorSize != sizeof(GpuTextureDescriptor) ||
               descriptorBufferProperties.storageImageDescriptorSize != sizeof(GpuTextureDescriptor);
    }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties)
    {
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++)
        {
            if ((typeFilter & (1 << i)) && (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties)
            {
                return i;
            }
        }

        return UINT32_MAX;
    }

    // The buffer a device address is in (the last one starting at or before it), or none.
    Allocation findAllocation(VkDeviceAddress address)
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

    Allocation findAllocation(void* ptr)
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

    // `had` is what was in a pool's block, for messages.
    void freeAllocation(Allocation alloc, std::deque<NamedMemory> had = {})
    {
        if (alloc.pool != nullptr)
        {
            had.push_back({ alloc.pool->name, alloc.address, 0, { alloc.size, librarysBlock } });
        }
        {
            std::unique_lock lock(allocationsMutex);
            if (const auto descriptors = liveDescriptors.find(alloc.address); descriptors != liveDescriptors.end())
            {
                had.push_back({ "MEMORY_DESCRIPTOR", alloc.address, 0, *descriptors->second });
                liveDescriptors.erase(descriptors);
            }
            freedMemory.insert(freedMemory.begin(), had.begin(), had.end());
            freedMemory.resize(std::min<size_t>(freedMemory.size(), 256));
            taken[alloc.heap] -= alloc.size;
            allocationsByAddress.erase(alloc.address);
            if (alloc.ptr)
            {
                allocationsByPtr.erase(reinterpret_cast<uintptr_t>(alloc.ptr));
            }
        }

        if (alloc.ptr)
        {
            dispatchTable.unmapMemory(alloc.memory);
        }

        dispatchTable.destroyBuffer(alloc.buffer, nullptr);
        dispatchTable.freeMemory(alloc.memory, nullptr);
    }

    // The most bytes there can be in one allocation, if there is that much memory.
    VkDeviceSize mostBytes(VkBufferUsageFlags usage) const
    {
        const VkDeviceSize most = std::min(allocationProperties.maxMemoryAllocationSize, bufferProperties.maxBufferSize);
        return usage & VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT ? std::min(most, descriptorBufferProperties.resourceDescriptorBufferAddressSpaceSize) : most;
    }

    // A buffer over memory of its own; none if there isn't that much. `shift` (when asked for) is how far past its start the first
    // byte at `alignment` is; the buffer is that much longer.
    Allocation createAllocation(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkDeviceSize alignment, VkDeviceSize* shift = nullptr, MemoryPool* pool = nullptr)
    {
        // Compared before they are added, which could wrap around.
        const VkDeviceSize most = mostBytes(usage);
        if (size > most || alignment > most - size + 1)
        {
            return {};
        }

        // (Room for the shift: the buffer's start is aligned to its own requirement only.)
        const VkDeviceSize room = size + (alignment > 1 ? alignment - 1 : 0);
        Allocation alloc = { .size = room, .usage = usage, .pool = pool };

        VkBufferCreateInfo bufferInfo = {};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = room;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = tellBuffersFamilies ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
        bufferInfo.queueFamilyIndexCount = tellBuffersFamilies ? static_cast<uint32_t>(queueFamilies.size()) : 0;
        bufferInfo.pQueueFamilyIndices = queueFamilies.data();
        if (dispatchTable.createBuffer(&bufferInfo, nullptr, &alloc.buffer) != VK_SUCCESS)
        {
            return {};
        }

        VkMemoryRequirements memRequirements = {};
        dispatchTable.getBufferMemoryRequirements(alloc.buffer, &memRequirements);

        VkMemoryAllocateFlagsInfo allocateFlagsInfo = {};
        allocateFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        allocateFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT_KHR;

        VkMemoryAllocateInfo allocInfo = {};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.pNext = &allocateFlagsInfo;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

        const auto fits = [&]
        {
            alloc.heap = memoryProperties.memoryTypes[allocInfo.memoryTypeIndex].heapIndex;
            return allocInfo.allocationSize <= std::min(memoryProperties.memoryHeaps[alloc.heap].size, allocationProperties.maxMemoryAllocationSize);
        };
        if (allocInfo.memoryTypeIndex == UINT32_MAX || !fits() || dispatchTable.allocateMemory(&allocInfo, nullptr, &alloc.memory) != VK_SUCCESS)
        {
            dispatchTable.destroyBuffer(alloc.buffer, nullptr);
            return {};
        }
        if (dispatchTable.bindBufferMemory(alloc.buffer, alloc.memory, 0) != VK_SUCCESS ||
            ((properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && dispatchTable.mapMemory(alloc.memory, 0, VK_WHOLE_SIZE, 0, &alloc.ptr) != VK_SUCCESS))
        {
            dispatchTable.destroyBuffer(alloc.buffer, nullptr);
            dispatchTable.freeMemory(alloc.memory, nullptr);
            return {};
        }

        VkBufferDeviceAddressInfo addressInfo = {};
        addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addressInfo.buffer = alloc.buffer;
        alloc.address = dispatchTable.getBufferDeviceAddress(&addressInfo);

        if (shift != nullptr)
        {
            *shift = alignment > 1 ? (alignment - (alloc.address % alignment)) % alignment : 0;
        }

        {
            std::unique_lock lock(allocationsMutex);
            std::erase_if(freedMemory, [&](const NamedMemory& memory)
                          { return memory.address < alloc.address + alloc.size && alloc.address < memory.address + memory.range.bytes; });
            taken[alloc.heap] += alloc.size;
            allocationsByAddress[alloc.address] = alloc;
            if (alloc.ptr)
            {
                allocationsByPtr[reinterpret_cast<uintptr_t>(alloc.ptr)] = alloc;
            }
        }

        return alloc;
    }

    // How many more bytes a pool could get from the driver, as far as that can tell. Without VK_EXT_memory_budget,
    // it is what the library hasn't taken: what other programs have isn't known then.
    VkDeviceSize available(const MemoryPool& pool)
    {
        const uint32_t type = findMemoryType(UINT32_MAX, pool.properties);
        if (type == UINT32_MAX)
        {
            return 0;
        }
        const uint32_t heap = memoryProperties.memoryTypes[type].heapIndex;
        if (!tellsBudget)
        {
            std::shared_lock lock(allocationsMutex);
            const VkDeviceSize size = memoryProperties.memoryHeaps[heap].size;
            return size - std::min(size, taken[heap]);
        }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 properties = {};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        properties.pNext = &budget;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceMemoryProperties2(physicalDevice, &properties);
        // The budget is for all that this program has, and can be less than it has.
        return budget.heapBudget[heap] - std::min(budget.heapBudget[heap], budget.heapUsage[heap]);
    }

    // The pools' buffers' usages and memory, as gpuMalloc made each allocation's before, and their
    // blocks' size (a request larger than that gets a block of its own size, kept in the pool).
    void setupPools()
    {
        const VkBufferUsageFlags common =
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        MemoryPool& def = pools[MEMORY_DEFAULT];
        def.name = "MEMORY_DEFAULT";
        def.usage = common;
        def.properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        def.blockSize = 64ull << 20;
        MemoryPool& gpu = pools[MEMORY_GPU];
        gpu.name = "MEMORY_GPU";
        gpu.usage = common | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
        gpu.properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        gpu.blockSize = 256ull << 20;
        MemoryPool& readback = pools[MEMORY_READBACK];
        readback.name = "MEMORY_READBACK";
        readback.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        readback.properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        readback.blockSize = 16ull << 20;
    }

    // A range of `bytes` at `align` from a pool: a block's buffer and the range's offset in it. A new
    // block when none has room (`grown`), as large as the request if that is larger than the pool's
    // blocks.
    bool poolAllocate(MemoryPool& pool, VkDeviceSize bytes, VkDeviceSize align, const char* name, Allocation* out, VkDeviceSize* offset)
    {
        const VkDeviceSize grain = std::max<VkDeviceSize>(256, physicalDeviceProperties2.properties.limits.bufferImageGranularity);
        const VkDeviceSize most = mostBytes(pool.usage) & ~(grain - 1);
        if (bytes > most || align > most)
        {
            report("%s: no %llu MB aligned to %llu bytes%s: the device allows %llu MB at once", pool.name, static_cast<unsigned long long>(bytes >> 20),
                   static_cast<unsigned long long>(align), forName(name).c_str(), static_cast<unsigned long long>(most >> 20));
            return false;
        }
        align = std::max(align, grain);
        bytes = (std::max<VkDeviceSize>(bytes, 1) + grain - 1) & ~(grain - 1);
        const VkDeviceSize blockBytes = std::clamp<VkDeviceSize>((bytes + align + (1ull << 20) - 1) & ~((1ull << 20) - 1), pool.blockSize, most);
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
                        return poolTake(pool, *block, at, bytes, name, out, offset);
                    }
                }
                if (MemoryBlock* block = addBlock(pool, blockBytes); block != nullptr)
                {
                    pool.stats.grown++;
                    const uint64_t at = block->ranges.allocate(bytes, align);
                    return at != RangeAllocator::kNone && poolTake(pool, *block, at, bytes, name, out, offset);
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

    bool poolTake(MemoryPool& pool, MemoryBlock& block, uint64_t at, VkDeviceSize bytes, const char* name, Allocation* out, VkDeviceSize* offset)
    {
        const std::string& named = (block.live[at] = { bytes, name != nullptr ? name : "" }).name;
        if (!isLibrarys(named))
        {
            pool.stats.used += bytes;
            pool.stats.peak = std::max(pool.stats.peak, pool.stats.used);
            pool.stats.allocations++;
        }
        *out = block.alloc;
        *offset = at;
        return true;
    }

    // (The pool's mutex held.)
    static void reportNoMemory(const MemoryPool& pool, VkDeviceSize bytes, const char* name = nullptr)
    {
        report("%s: there is no memory left for another %llu MB (%llu MB in %zu blocks)%s", pool.name,
               static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(pool.stats.reserved >> 20), pool.blocks.size(), forName(name).c_str());
    }

    // A block of `bytes` in the pool (its mutex held), or null if there is no memory for it.
    MemoryBlock* addBlock(MemoryPool& pool, VkDeviceSize bytes)
    {
        NGAPI_PROFILE("gpu.pool_block");
        auto block = std::make_unique<MemoryBlock>();
        block->alloc = createAllocation(bytes, pool.usage, pool.properties, 1, nullptr, &pool);
        if (block->alloc.buffer == VK_NULL_HANDLE)
        {
            return nullptr;
        }
        block->ranges = RangeAllocator(bytes);
        pool.stats.reserved += bytes;
        pool.stats.blocks++;
        pool.blocks.push_back(std::move(block));
        return pool.blocks.back().get();
    }

    // Takes the blocks that nothing is left in out of the pool (its mutex held), except for what
    // gpuReserveMemory was asked for, and one spare of the usual size if `keepSpare`. Without that, an app
    // that allocates and frees a little where a block is just full would have the driver make one each time.
    // The last ones made go first: a large one shouldn't stay in place of those that were reserved.
    static std::vector<std::unique_ptr<MemoryBlock>> takeUnused(MemoryPool& pool, bool keepSpare)
    {
        std::vector<std::unique_ptr<MemoryBlock>> unused;
        for (auto& block : std::views::reverse(pool.blocks))
        {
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

    // Gives blocks back to the driver. Without the pool's mutex: it can take a while, and other threads would wait.
    void freeBlocks(std::vector<std::unique_ptr<MemoryBlock>> blocks)
    {
        for (auto& block : blocks)
        {
            NGAPI_PROFILE("gpu.free_pool_block");
            freeAllocation(block->alloc, std::move(block->freed));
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

    // Gives a pooled range back: `alloc` the block it's in, `offset` where in it. False when no range
    // starts there. The driver gets the block back if nothing is left in it.
    bool poolFree(const Allocation& alloc, VkDeviceSize offset)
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
            const auto it = block.live.find(offset);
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
            block.freed.push_front({ pool.name, alloc.address + offset, 0, std::move(it->second) });
            block.freed.resize(std::min<size_t>(block.freed.size(), 64));
            block.live.erase(it);
            if (block.live.empty())
            {
                unused = takeUnused(pool, true);
            }
        }
        freeBlocks(std::move(unused));
        return true;
    }

    // The name of what a device address is in.
    std::string nameAt(VkDeviceAddress address)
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
        auto after = live.upper_bound(address - alloc.address);
        if (after == live.begin())
        {
            return "";
        }
        --after;
        return address - alloc.address < after->first + after->second.bytes ? after->second.name : "";
    }

    // What there is now, the library's own included.
    std::vector<NamedMemory> everyAllocation()
    {
        std::vector<NamedMemory> all;
        for (MemoryPool& pool : pools)
        {
            std::scoped_lock lock(pool.mutex);
            for (const auto& block : pool.blocks)
            {
                const auto ptr = reinterpret_cast<uintptr_t>(block->alloc.ptr);
                for (const auto& [offset, range] : block->live)
                {
                    all.push_back({ pool.name, block->alloc.address + offset, ptr != 0 ? ptr + offset : 0, range });
                }
            }
        }
        std::shared_lock lock(allocationsMutex);
        for (const auto& [address, range] : liveDescriptors)
        {
            all.push_back({ "MEMORY_DESCRIPTOR", address, reinterpret_cast<uintptr_t>(allocationsByAddress.at(address).ptr), *range });
        }
        return all;
    }

    // Where the GPU went wrong, for a message: at one of the addresses from `first` to `last`.
    std::string placeOf(VkDeviceAddress first, VkDeviceAddress last)
    {
        const std::vector<NamedMemory> all = everyAllocation();
        const auto called = [](const NamedMemory& memory)
        {
            return memory.range.name == librarysHeap    ? "the library's copy of a texture heap"
                   : memory.range.name == librarysOwn   ? "the library's own memory"
                   : memory.range.name == librarysBlock ? std::string("a block of ") + memory.memory
                                                        : (memory.range.name.empty() ? "memory without a name" : "\"" + memory.range.name + "\"") +
                                                              " (" + std::to_string(memory.range.bytes) + " bytes of " + memory.memory + ")";
        };
        const auto overlaps = [&](uint64_t start, uint64_t bytes)
        {
            return start <= last && first < start + bytes;
        };
        const std::string in = first == last ? "in " : "in or near ";

        // All there is, as the driver may only know the page. What has the most of it first, as that is
        // the likeliest one.
        const auto list = [&](auto startOf)
        {
            std::vector<std::pair<uint64_t, const NamedMemory*>> there;
            for (const NamedMemory& memory : all)
            {
                const uint64_t start = startOf(memory);
                if (start != 0 && overlaps(start, memory.range.bytes))
                {
                    there.emplace_back(std::min(last, start + memory.range.bytes - 1) - std::max(first, start), &memory);
                }
            }
            std::ranges::stable_sort(there, std::greater(), &std::pair<uint64_t, const NamedMemory*>::first);
            std::string found;
            for (size_t i = 0; i < std::min<size_t>(there.size(), 3); i++)
            {
                found += (i == 0 ? in : ", ") + called(*there[i].second);
            }
            return found + (there.size() > 3 ? " or " + std::to_string(there.size() - 3) + " more" : "");
        };

        if (const std::string found = list([](const NamedMemory& memory)
                                           { return memory.address; });
            !found.empty())
        {
            return found;
        }
        {
            std::shared_lock lock(allocationsMutex);
            for (const NamedMemory& memory : freedMemory)
            {
                if (overlaps(memory.address, memory.range.bytes))
                {
                    return in + called(memory) + ", which was freed";
                }
            }
        }
        if (const std::string found = list([](const NamedMemory& memory)
                                           { return memory.ptr; });
            !found.empty())
        {
            return found + ", but at the CPU's address: gpuHostToDevicePointer has the GPU's";
        }

        // Nothing is there, so what is nearest. Null counts too: a null pointer's member, or an element of it.
        uint64_t distance = first;
        std::string nearest = "past a null pointer";
        for (const NamedMemory& memory : all)
        {
            const VkDeviceAddress end = memory.address + memory.range.bytes;
            const bool past = end <= first;
            const uint64_t away = past ? first - end : memory.address - last;
            if (away < distance)
            {
                distance = away;
                nearest = (past ? "past the end of " : "before ") + called(memory);
            }
        }
        if (distance == 0 && first == 0)
        {
            return first == last ? "a null pointer" : "a null pointer, or close to one";
        }
        if (distance >= 4ull << 30)
        {
            return "nowhere near any memory from gpuMalloc";
        }
        const bool few = distance < 10ull << 10;
        const std::string amount = few                      ? std::to_string(distance) + (distance == 1 ? " byte " : " bytes ")
                                   : distance < 10ull << 20 ? std::to_string(distance >> 10) + " KB "
                                                            : std::to_string(distance >> 20) + " MB ";
        return (first == last && few ? "" : "about ") + amount + nearest;
    }

    // What the driver knows about why the device was lost: lines to go with that message.
    std::string whyLost()
    {
        constexpr uint32_t MOST = 8;
        std::vector<VkDeviceFaultAddressInfoEXT> addresses;
        std::vector<std::string> descriptions; // in the driver's own words
        if (getDeviceFaultReports != nullptr)
        {
            // Without waiting for one. This may be asked at any time, so also if the driver didn't notice.
            std::vector<VkDeviceFaultInfoKHR> reports(MOST, { .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR });
            uint32_t count = MOST;
            const VkResult result = getDeviceFaultReports(device.device, 0, &count, reports.data());
            if (result != VK_SUCCESS && result != VK_INCOMPLETE && result != VK_TIMEOUT)
            {
                return "";
            }
            reports.resize(result == VK_TIMEOUT ? 0 : count); // TIMEOUT: there is none
            for (const VkDeviceFaultInfoKHR& fault : reports)
            {
                if ((fault.flags & VK_DEVICE_FAULT_FLAG_MEMORY_ADDRESS_KHR) != 0)
                {
                    addresses.push_back(fault.faultAddressInfo);
                }
                descriptions.push_back(fault.description);
                if ((fault.flags & VK_DEVICE_FAULT_FLAG_VENDOR_KHR) != 0)
                {
                    descriptions.push_back(fault.vendorInfo.description);
                }
            }
        }
        else if (tellsFaults)
        {
            if (!driverNoticed)
            {
                return "\n  the driver didn't notice, so it can't say why"; // and mustn't be asked
            }
            VkDeviceFaultCountsEXT counts = { .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
            if (dispatchTable.getDeviceFaultInfoEXT(&counts, nullptr) != VK_SUCCESS)
            {
                return "";
            }
            counts.addressInfoCount = std::min(counts.addressInfoCount, MOST);
            counts.vendorInfoCount = std::min(counts.vendorInfoCount, MOST);
            addresses.resize(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> details(counts.vendorInfoCount);
            std::vector<uint8_t> dump(counts.vendorBinarySize); // unused, but RADV_DEBUG=hang makes RADV write it unasked
            VkDeviceFaultInfoEXT info = { .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
            info.pAddressInfos = addresses.data();
            info.pVendorInfos = details.data();
            info.pVendorBinaryData = dump.data();
            const VkResult result = dispatchTable.getDeviceFaultInfoEXT(&counts, &info);
            if (result != VK_SUCCESS && result != VK_INCOMPLETE)
            {
                return "";
            }
            addresses.resize(counts.addressInfoCount);
            descriptions.push_back(info.description);
            for (uint32_t i = 0; i < counts.vendorInfoCount; i++)
            {
                descriptions.push_back(details[i].description);
            }
        }
        else
        {
            return "";
        }

        std::string lines;
        const auto add = [&](const std::string& line)
        {
            lines += lines.find(line) == std::string::npos ? line : "";
        };
        for (const VkDeviceFaultAddressInfoEXT& address : addresses)
        {
            // An instruction's address says nothing to the app. RADV has type NONE for GPUs that don't tell reads from writes.
            static constexpr const char* did[] = { "used", "read", "wrote to", "ran" };
            const bool isAccess = address.addressType != VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT || address.addressPrecision != 0;
            if (address.addressType >= std::size(did) || !isAccess)
            {
                continue;
            }
            const VkDeviceSize rest = std::max<VkDeviceSize>(address.addressPrecision, 1) - 1; // a power of two, less one
            const VkDeviceAddress first = address.reportedAddress & ~rest;
            char where[64];
            std::snprintf(where, sizeof(where), rest == 0 ? "0x%llx" : "0x%llx to 0x%llx", static_cast<unsigned long long>(first), static_cast<unsigned long long>(first + rest));
            add("\n  it " + std::string(did[address.addressType]) + " " + where + ": " + placeOf(first, first + rest));
        }
        if (!lines.empty())
        {
            return lines;
        }

        lines = "\n  the driver knows of no bad address: a shader that doesn't end can be the reason";
        for (const std::string& description : descriptions)
        {
            add(description.empty() ? "" : "\n  the driver says: " + description);
        }
        return lines;
    }

    // Says what the app didn't free, the largest first.
    void reportNeverFreed()
    {
        std::vector<NamedMemory> all = everyAllocation();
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

    // What textures can be on this device, and how many views of them.
    void setupTextures(const GpuDeviceOptions& options)
    {
        for (const FormatInfo& info : formatInfos)
        {
            VkFormatProperties3 properties3 = {};
            properties3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
            VkFormatProperties2 properties = {};
            properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
            properties.pNext = &properties3;
            if (info.format != FORMAT_NONE)
            {
                vulkanInstance->instanceDispatchTable.getPhysicalDeviceFormatProperties2(physicalDevice, info.vkFormat, &properties);
            }
            formatFeatures[info.format] = properties3.optimalTilingFeatures;
        }

        // A pipeline layout has the heap twice, as sampled and as storage
        // images, and render targets count as resources too. The last two are
        // the descriptor buffer's size and the patching dispatch's.
        const VkPhysicalDeviceLimits& limits = physicalDeviceProperties2.properties.limits;
        const uint32_t most = std::min({ limits.maxPerStageDescriptorSampledImages,
                                         limits.maxPerStageDescriptorStorageImages,
                                         limits.maxDescriptorSetSampledImages,
                                         limits.maxDescriptorSetStorageImages,
                                         (limits.maxPerStageResources - limits.maxColorAttachments) / 2,
                                         static_cast<uint32_t>(std::min<VkDeviceSize>(descriptorBufferProperties.maxResourceDescriptorBufferRange / std::max(descriptorBufferProperties.sampledImageDescriptorSize, descriptorBufferProperties.storageImageDescriptorSize), UINT32_MAX)),
                                         static_cast<uint32_t>(std::min<uint64_t>(uint64_t(16) * limits.maxComputeWorkGroupCount[0], UINT32_MAX)) });
        descriptorCount = std::clamp(options.textureHeapSize, 1u, most);
        if (options.textureHeapSize > most)
        {
            report("the texture heap has %u entries, as many as the device allows, not the %u of GpuDeviceOptions::textureHeapSize", most, options.textureHeapSize);
        }
    }

    // The VkImageCreateInfo of a completed desc, with what it points to.
    struct ImageInfo
    {
        VkImageCreateInfo image = {};
        VkImageFormatListCreateInfo formatList = {};
        VkFormat formats[2] = {};

        ImageInfo(const VulkanDevice& device, const GpuTextureDesc& desc)
        {
            const FormatInfo& format = formatInfo(desc.format);
            image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            image.imageType = imageType(desc.type);
            image.extent = { desc.dimensions.x, desc.dimensions.y, desc.dimensions.z };
            image.mipLevels = desc.mipCount;
            image.arrayLayers = desc.layerCount;
            image.samples = static_cast<VkSampleCountFlagBits>(desc.sampleCount);
            image.format = format.vkFormat;
            image.tiling = VK_IMAGE_TILING_OPTIMAL;
            image.usage = gpuGpuUsageToVkUsage(desc.usage);
            image.sharingMode = device.tellImagesFamilies ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
            image.queueFamilyIndexCount = device.tellImagesFamilies ? static_cast<uint32_t>(device.queueFamilies.size()) : 0;
            image.pQueueFamilyIndices = device.queueFamilies.data();
            image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (isCube(desc.type))
            {
                image.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            }
            if (desc.type == TEXTURE_3D && (desc.usage & USAGE_COLOR_ATTACHMENT))
            {
                image.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; // a render pass draws to a slice
            }
            if (format.twin != FORMAT_NONE)
            {
                // Views may be of either twin. Naming the two lets drivers keep
                // the image compressed.
                formats[0] = format.vkFormat;
                formats[1] = gpuFormatToVkFormat(format.twin);
                formatList.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                formatList.viewFormatCount = 2;
                formatList.pViewFormats = formats;
                image.pNext = &formatList;
                image.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                if (desc.usage & USAGE_STORAGE)
                {
                    // Few devices can write sRGB; the UNORM twin is enough.
                    image.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                }
            }
        }
        ImageInfo(const ImageInfo&) = delete;
    };

    // Why a texture of this (completed) desc can't be created; empty if it can.
    std::string textureProblem(const GpuTextureDesc& desc)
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
        if (imageType(desc.type) == VK_IMAGE_TYPE_1D && (size.y != 1 || size.z != 1))
        {
            return "a 1D texture only has a width: dimensions = { w }";
        }
        if (imageType(desc.type) == VK_IMAGE_TYPE_2D && size.z != 1)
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
        if (desc.type == TEXTURE_CUBE_ARRAY && !cubeArrays)
        {
            return "the device has no cube arrays";
        }

        const ImageInfo info(*this, desc);
        VkPhysicalDeviceImageFormatInfo2 query = {};
        query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        query.pNext = info.image.pNext;
        query.format = info.image.format;
        query.type = info.image.imageType;
        query.tiling = info.image.tiling;
        query.usage = info.image.usage;
        query.flags = info.image.flags;
        VkImageFormatProperties2 result = {};
        result.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        if (vulkanInstance->instanceDispatchTable.getPhysicalDeviceImageFormatProperties2(physicalDevice, &query, &result) != VK_SUCCESS)
        {
            return "the device has no such texture in this format with this usage";
        }
        const VkImageFormatProperties& limits = result.imageFormatProperties;
        if (size.x > limits.maxExtent.width || size.y > limits.maxExtent.height || size.z > limits.maxExtent.depth ||
            desc.mipCount > limits.maxMipLevels || desc.layerCount > limits.maxArrayLayers)
        {
            return "it is larger than the device allows";
        }
        if (!std::has_single_bit(desc.sampleCount) || !(limits.sampleCounts & desc.sampleCount))
        {
            return "the device doesn't have this sampleCount for it";
        }
        return {};
    }

    // Null when the driver is out of memory.
    VkImage createImage(const GpuTextureDesc& desc)
    {
        const ImageInfo info(*this, desc);
        VkImage image = VK_NULL_HANDLE;
        return dispatchTable.createImage(&info.image, nullptr, &image) == VK_SUCCESS ? image : VK_NULL_HANDLE;
    }

    // `usage`: what the view is for. The image's others may not suit its format.
    VkImageView createView(VkImage image, const TextureViewKey& key, VkImageUsageFlags usage)
    {
        VkImageViewUsageCreateInfo usageInfo = {};
        usageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        usageInfo.usage = usage;
        VkImageViewCreateInfo viewInfo = {};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.pNext = &usageInfo;
        viewInfo.image = image;
        viewInfo.viewType = imageViewType(key.type);
        viewInfo.format = gpuFormatToVkFormat(key.format);
        viewInfo.subresourceRange.aspectMask = usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT ? imageAspects(key.format) : formatAspect(key.format);
        viewInfo.subresourceRange.baseMipLevel = key.baseMip;
        viewInfo.subresourceRange.levelCount = key.mipCount;
        viewInfo.subresourceRange.baseArrayLayer = key.baseLayer;
        viewInfo.subresourceRange.layerCount = key.layerCount;
        VkImageView view = VK_NULL_HANDLE;
        return dispatchTable.createImageView(&viewInfo, nullptr, &view) == VK_SUCCESS ? view : VK_NULL_HANDLE;
    }

    VkResult createPipelineLayout()
    {
        VkDescriptorSetLayoutBinding textureBinding = {};
        textureBinding.binding = 0;
        textureBinding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        textureBinding.descriptorCount = descriptorCount;
        textureBinding.stageFlags = VK_SHADER_STAGE_ALL;

        // The app's heap is bound as it is where descriptors are 32 bytes, and
        // may be shorter than the layout: a variable count allows that.
        const VkDescriptorBindingFlags heapFlags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo heapFlagsInfo = {};
        heapFlagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        heapFlagsInfo.bindingCount = 1;
        heapFlagsInfo.pBindingFlags = &heapFlags;

        VkDescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo = {};
        descriptorSetLayoutCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptorSetLayoutCreateInfo.pNext = &heapFlagsInfo;
        descriptorSetLayoutCreateInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        descriptorSetLayoutCreateInfo.bindingCount = 1;
        descriptorSetLayoutCreateInfo.pBindings = &textureBinding;
        VkResult result = dispatchTable.createDescriptorSetLayout(&descriptorSetLayoutCreateInfo, nullptr, &textureSetLayout);
        if (result != VK_SUCCESS)
        {
            return result;
        }

        VkDescriptorSetLayoutBinding rwTextureBinding = {};
        rwTextureBinding.binding = 0;
        rwTextureBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        rwTextureBinding.descriptorCount = descriptorCount;
        rwTextureBinding.stageFlags = VK_SHADER_STAGE_ALL;

        VkDescriptorSetLayoutCreateInfo rwDescriptorSetLayoutCreateInfo = {};
        rwDescriptorSetLayoutCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        rwDescriptorSetLayoutCreateInfo.pNext = &heapFlagsInfo;
        rwDescriptorSetLayoutCreateInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        rwDescriptorSetLayoutCreateInfo.bindingCount = 1;
        rwDescriptorSetLayoutCreateInfo.pBindings = &rwTextureBinding;
        result = dispatchTable.createDescriptorSetLayout(&rwDescriptorSetLayoutCreateInfo, nullptr, &rwTextureSetLayout);
        if (result != VK_SUCCESS)
        {
            return result;
        }

        VkDescriptorSetLayoutBinding samplerBinding = {};
        samplerBinding.binding = 0;
        samplerBinding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        samplerBinding.descriptorCount = samplerCount;
        samplerBinding.stageFlags = VK_SHADER_STAGE_ALL;

        VkDescriptorSetLayoutCreateInfo samplerDescriptorSetLayoutCreateInfo = {};
        samplerDescriptorSetLayoutCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        samplerDescriptorSetLayoutCreateInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        samplerDescriptorSetLayoutCreateInfo.bindingCount = 1;
        samplerDescriptorSetLayoutCreateInfo.pBindings = &samplerBinding;
        result = dispatchTable.createDescriptorSetLayout(&samplerDescriptorSetLayoutCreateInfo, nullptr, &samplerSetLayout);
        if (result != VK_SUCCESS)
        {
            return result;
        }

        dispatchTable.getDescriptorSetLayoutSizeEXT(textureSetLayout, &descriptorSetLayoutSize);
        dispatchTable.getDescriptorSetLayoutBindingOffsetEXT(textureSetLayout, 0, &descriptorSetLayoutOffset);
        dispatchTable.getDescriptorSetLayoutSizeEXT(rwTextureSetLayout, &rwDescriptorSetLayoutSize);
        dispatchTable.getDescriptorSetLayoutBindingOffsetEXT(rwTextureSetLayout, 0, &rwDescriptorSetLayoutOffset);
        dispatchTable.getDescriptorSetLayoutSizeEXT(samplerSetLayout, &samplerDescriptorSetLayoutSize);
        dispatchTable.getDescriptorSetLayoutBindingOffsetEXT(samplerSetLayout, 0, &samplerDescriptorSetLayoutOffset);

        // Graphics
        {
            VkPushConstantRange pushConstantRange = {};
            pushConstantRange.stageFlags =
                VK_SHADER_STAGE_VERTEX_BIT |
                VK_SHADER_STAGE_TASK_BIT_EXT |
                VK_SHADER_STAGE_MESH_BIT_EXT |
                VK_SHADER_STAGE_FRAGMENT_BIT;
            pushConstantRange.offset = 0;
            pushConstantRange.size = sizeof(VkDeviceAddress) * 3; // vertex/mesh + pixel + indirect multi strides

            VkDescriptorSetLayout descriptorSetLayouts[] = { textureSetLayout, rwTextureSetLayout, samplerSetLayout };

            VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {};
            pipelineLayoutCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipelineLayoutCreateInfo.setLayoutCount = 3;
            pipelineLayoutCreateInfo.pSetLayouts = descriptorSetLayouts;
            pipelineLayoutCreateInfo.pushConstantRangeCount = 1;
            pipelineLayoutCreateInfo.pPushConstantRanges = &pushConstantRange;

            result = dispatchTable.createPipelineLayout(&pipelineLayoutCreateInfo, nullptr, &layout[VK_PIPELINE_BIND_POINT_GRAPHICS]);
            if (result != VK_SUCCESS)
            {
                return result;
            }
        }

        // Compute
        {
            // Shaders take one pointer; the internal descriptor-patching shader
            // takes its whole parameter block (see gpuSetActiveTextureHeapPtr).
            static_assert(sizeof(PatchDescriptorsData) <= 128, "must fit the guaranteed maxPushConstantsSize");
            VkPushConstantRange pushConstantRange = {};
            pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pushConstantRange.offset = 0;
            pushConstantRange.size = std::max<uint32_t>(sizeof(VkDeviceAddress), sizeof(PatchDescriptorsData));

            VkDescriptorSetLayout descriptorSetLayouts[] = { textureSetLayout, rwTextureSetLayout, samplerSetLayout };

            VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {};
            pipelineLayoutCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipelineLayoutCreateInfo.setLayoutCount = 3;
            pipelineLayoutCreateInfo.pSetLayouts = descriptorSetLayouts;
            pipelineLayoutCreateInfo.pushConstantRangeCount = 1;
            pipelineLayoutCreateInfo.pPushConstantRanges = &pushConstantRange;

            result = dispatchTable.createPipelineLayout(&pipelineLayoutCreateInfo, nullptr, &layout[VK_PIPELINE_BIND_POINT_COMPUTE]);
        }

        // Ray tracing ignored for now
        return result;
    }
};

// How many of its marks the GPU got to. 0 if that isn't known.
static size_t marksReached(const CommandPool& pool)
{
    size_t reached = 0;
    for (const Marks& some : pool.marks)
    {
        if (some.marks == nullptr)
        {
            return 0;
        }
        const size_t count = std::find(some.marks, some.marks + Marks::COUNT, 0u) - some.marks;
        reached += count;
        if (count < Marks::COUNT)
        {
            break;
        }
    }
    return reached;
}

// How far the GPU got before it crashed: a line to go with the message, with the first part on each
// queue that isn't done. `taken` are command buffers that count as done, apart from those the queues
// still have. What came after it can have run too, if it didn't wait.
static std::string whereLost(VulkanDevice* vulkanDevice, const std::vector<CommandPool>& taken)
{
    if (!vulkanDevice->marksParts)
    {
        return "";
    }
    std::vector<const CommandPool*> pools;
    for (const CommandPool& pool : taken)
    {
        pools.push_back(&pool);
    }
    for (const DeviceQueue& queue : vulkanDevice->queues)
    {
        for (const DeviceQueue::InUse& used : queue.inUse)
        {
            pools.push_back(&used.pool);
        }
    }

    bool named = false;
    bool inPass = false;
    std::string where;
    for (const CommandPool* pool : pools)
    {
        named = named || pool->partCount > 0;
        const size_t reached = pool->partCount > 0 ? marksReached(*pool) : 0;
        if (reached == 0 || reached > pool->steps.size() || pool->steps[reached - 1].part == noPart)
        {
            continue; // not there yet, all done, or in between
        }
        const Step& step = pool->steps[reached - 1];
        std::string path = pool->parts[step.part].name;
        for (uint32_t out = pool->parts[step.part].outer; out != noPart; out = pool->parts[out].outer)
        {
            path = pool->parts[out].name + " > " + path;
        }
        where += (where.empty() ? "\"" : " or \"") + path + "\"";
        inPass = inPass || step.nextIsInPass;
    }
    if (!named)
    {
        return "\n  name the parts of a frame with gpuBeginMarker to know which one it was in";
    }
    where = "\n  it was in " + (where.empty() ? "work without a name" : where);
    if (!vulkanDevice->fullBarriers)
    {
        return where + ", or in a later part that didn't wait for it\n  with NGAPI_FULL_BARRIERS=1 all parts wait, to know which one";
    }
    return where + (inPass ? ", or in a later part of the render pass" : "");
}

// Says what failed, and why. That the device is lost only once, as everything fails then.
// Without submitMutex held.
static void reportFailure(VulkanDevice* vulkanDevice, const char* what, VkResult result)
{
    if (result != VK_ERROR_DEVICE_LOST)
    {
        report("%s: %s", what, reason(result).c_str());
    }
    else
    {
        {
            // The app destroys things once it is told, so nothing may run any more then, also on
            // another queue that is fine. That ends, as the driver resets what hangs.
            std::lock_guard lock(vulkanDevice->submitMutex);
            if (!vulkanDevice->lost)
            {
                vulkanDevice->dispatchTable.deviceWaitIdle();
                vulkanDevice->whereLost = whereLost(vulkanDevice, {});
                vulkanDevice->lost = true;
            }
        }
        if (vulkanDevice->saidLost.exchange(true))
        {
            return;
        }
        report("the device is lost: the GPU crashed or hung, and does no more work%s", (vulkanDevice->whyLost() + vulkanDevice->whereLost).c_str());
    }
}

void* gpuVulkanInstance()
{
    return vulkanInstance->instance.instance;
}

#ifdef GPU_SURFACE_EXTENSION
GpuSurface gpuCreateSurface(void* vulkanSurface, uint32_t width, uint32_t height)
{
    auto surface = new GpuSurface_T{ static_cast<VkSurfaceKHR>(vulkanSurface), {} };
    gpuSetSurfaceSize(surface, width, height);
    return surface;
}

void gpuSetSurfaceSize(GpuSurface surface, uint32_t width, uint32_t height)
{
    if (surface != nullptr)
    {
        surface->size = VkExtent2D{ width, height };
    }
}

void* gpuVulkanSurface(GpuSurface surface)
{
    if (surface == nullptr)
    {
        return nullptr;
    }

    return surface->surface;
}

void gpuDestroySurface(GpuSurface surface)
{
    if (surface == nullptr)
    {
        return;
    }

    delete surface;
}
#endif // GPU_SURFACE_EXTENSION

RESULT gpuCreateInstance()
{
    if (vulkanInstance == nullptr)
    {
        vulkanInstance = VulkanInstance::create();
        if (vulkanInstance == nullptr)
        {
            return RESULT_FAILURE;
        }
    }

    return RESULT_SUCCESS;
}

void gpuDestroyInstance()
{
    if (vulkanInstance != nullptr)
    {
        delete vulkanInstance;
        vulkanInstance = nullptr;
    }
}

static void gpuPopulateDeviceDescs()
{
    if (!vulkanInstance->deviceDescs.empty())
    {
        return;
    }

    auto physicalDevicesRet = vulkanInstance->selectDevices();

    if (!physicalDevicesRet.has_value())
    {
        vulkanInstance->reportNoDevices(physicalDevicesRet);
        return;
    }

    auto& devices = physicalDevicesRet.value();
    for (uint32_t i = 0; i < static_cast<uint32_t>(devices.size()); i++)
    {
        VkPhysicalDeviceProperties props;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceProperties(devices[i], &props);

        VkPhysicalDeviceMemoryProperties memProps;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceMemoryProperties(devices[i], &memProps);

        uint64_t dedicatedMemory = 0;
        for (uint32_t j = 0; j < memProps.memoryHeapCount; j++)
        {
            if (memProps.memoryHeaps[j].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            {
                dedicatedMemory += memProps.memoryHeaps[j].size;
            }
        }

        GpuDeviceDesc desc = {};
        memset(desc.name, 0, sizeof(desc.name));
        strncpy(desc.name, props.deviceName, sizeof(desc.name) - 1);
        desc.vendorID = props.vendorID;
        desc.dedicatedMemory = dedicatedMemory;
        desc.discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        desc.cooperativeMatrix = supportsCooperativeMatrix(devices[i]);
        desc.timestampPeriod = props.limits.timestampPeriod;
        vulkanInstance->deviceDescs.push_back(desc);
    }
}

uint32_t gpuDeviceCount()
{
    if (vulkanInstance == nullptr)
    {
        return 0;
    }

    gpuPopulateDeviceDescs();
    return static_cast<uint32_t>(vulkanInstance->deviceDescs.size());
}

GpuDeviceDesc gpuDeviceDesc(uint32_t index)
{
    if (vulkanInstance == nullptr)
    {
        return {};
    }

    gpuPopulateDeviceDescs();

    if (index >= static_cast<uint32_t>(vulkanInstance->deviceDescs.size()))
    {
        return {};
    }

    return vulkanInstance->deviceDescs[index];
}

// Defined after pipeline creation below; creates everything that used to be
// lazily initialized so no first-use initialization races command recording.
bool initDeviceResources(GpuDevice device);

GpuDevice gpuCreateDevice(uint32_t deviceIndex, GpuDeviceOptions options)
{
    if (vulkanInstance == nullptr)
    {
        report("can't create a device: gpuCreateInstance comes first, and has to succeed");
        return nullptr;
    }

    VulkanDevice* vulkanDevice = VulkanDevice::createVulkan(deviceIndex, options);
    if (vulkanDevice == nullptr)
    {
        return nullptr;
    }

    GpuDevice device = new GpuDevice_T{ vulkanDevice };
    if (!initDeviceResources(device)) // which said why
    {
        delete vulkanDevice;
        delete device;
        return nullptr;
    }
    return device;
}

void gpuDestroyDevice(GpuDevice device)
{
    if (device != nullptr)
    {
        device->vulkanDevice->reportNeverFreed();
        delete device->vulkanDevice;
        delete device;
    }
}

void* gpuMalloc(GpuDevice device, size_t bytes, MEMORY memory, const char* name)
{
    return gpuMalloc(device, bytes, GPU_DEFAULT_ALIGNMENT, memory, name);
}

void* gpuMallocHidden(VulkanDevice* vulkanDevice, size_t bytes, size_t align, MEMORY memory, const char* name = librarysOwn, bool sampler = false)
{
    NGAPI_PROFILE("gpu.malloc");
    switch (memory)
    {
    case MEMORY_DEFAULT: // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    case MEMORY_DESCRIPTOR:
    {
        auto usage =
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

        if (sampler)
        {
            usage |= VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        else if (memory == MEMORY_DESCRIPTOR)
        {
            usage |= VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
        }

        if (sampler || memory == MEMORY_DESCRIPTOR)
        {
            align = std::max<size_t>(align, vulkanDevice->descriptorBufferProperties.descriptorBufferOffsetAlignment);
        }

        auto properties =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        if (sampler || memory == MEMORY_DESCRIPTOR)
        {
            // The descriptor heaps: few, made once, with usages of their own: allocations of their own.
            VkDeviceSize shift = 0;
            auto alloc = vulkanDevice->createAllocation(bytes, usage, properties, align, &shift);
            if (alloc.ptr == nullptr && vulkanDevice->freeSpares())
            {
                alloc = vulkanDevice->createAllocation(bytes, usage, properties, align, &shift);
            }
            if (alloc.ptr == nullptr)
            {
                report("MEMORY_DESCRIPTOR: there is no memory left for another %llu MB, or the device doesn't allow that much%s",
                       static_cast<unsigned long long>(bytes >> 20), forName(name).c_str());
                return nullptr;
            }
            {
                std::unique_lock lock(vulkanDevice->allocationsMutex);
                vulkanDevice->liveDescriptors[alloc.address] = std::make_shared<const NamedBytes>(NamedBytes{ bytes, name != nullptr ? name : "" });
            }
            // Vulkan doesn't clear memory, and on descriptor-patching devices
            // every entry of a bound heap is read, written by the app or not:
            // garbage there would send the patch shader out of bounds. Zeros
            // are a valid entry. The whole buffer, alignment slack included,
            // because the patch pass runs to its end.
            memset(alloc.ptr, 0, alloc.size);
            return static_cast<uint8_t*>(alloc.ptr) + shift;
        }
        Allocation block;
        VkDeviceSize offset = 0;
        if (!vulkanDevice->poolAllocate(vulkanDevice->pools[MEMORY_DEFAULT], bytes, align, name, &block, &offset))
        {
            return nullptr;
        }
        return static_cast<uint8_t*>(block.ptr) + offset;
    }
    case MEMORY_GPU: // DEVICE_LOCAL
    {
        auto usage =
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;

        (void)usage;
        Allocation block;
        VkDeviceSize offset = 0;
        if (!vulkanDevice->poolAllocate(vulkanDevice->pools[MEMORY_GPU], bytes, align, name, &block, &offset))
        {
            return nullptr;
        }
        return reinterpret_cast<void*>(block.address + offset);
    }
    case MEMORY_READBACK: // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
    {
        auto usage =
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        (void)usage;
        Allocation block;
        VkDeviceSize offset = 0;
        if (!vulkanDevice->poolAllocate(vulkanDevice->pools[MEMORY_READBACK], bytes, align, name, &block, &offset))
        {
            return nullptr;
        }
        return static_cast<uint8_t*>(block.ptr) + offset;
    }
    };

    return nullptr;
}

void* gpuMalloc(GpuDevice device, size_t bytes, size_t align, MEMORY memory, const char* name)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    return gpuMallocHidden(vulkanDevice, bytes, align, memory, name);
}

static bool isHeapInUse(VulkanDevice* vulkanDevice, VkDeviceAddress address);

void gpuFree(GpuDevice device, void* ptr)
{
    NGAPI_PROFILE("gpu.free");
    // GPU-only allocations have ptr == nullptr, so without this a null free
    // would match (and free) the first MEMORY_GPU allocation below.
    if (ptr == nullptr)
    {
        return;
    }

    // A host pointer (MEMORY_DEFAULT, READBACK) or a device address (MEMORY_GPU): the buffer it's
    // in, then its range in a pool's block or the allocation of its own.
    // (Read as a host pointer first; a device address that happens to fall in a mapping isn't the
    // start of a range there, and is read as an address.)
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    Allocation host = vulkanDevice->findAllocation(ptr);
    if (host.buffer != VK_NULL_HANDLE)
    {
        if (host.pool == nullptr)
        {
            if (!isHeapInUse(vulkanDevice, host.address))
            {
                vulkanDevice->freeAllocation(host);
            }
            return;
        }
        if (vulkanDevice->poolFree(host, static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(host.ptr)))
        {
            return;
        }
    }
    Allocation gpu = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(ptr));
    if (gpu.buffer != VK_NULL_HANDLE)
    {
        if (gpu.pool == nullptr)
        {
            if (!isHeapInUse(vulkanDevice, gpu.address))
            {
                vulkanDevice->freeAllocation(gpu);
            }
            return;
        }
        if (vulkanDevice->poolFree(gpu, reinterpret_cast<VkDeviceAddress>(ptr) - gpu.address))
        {
            return;
        }
    }
    static bool said = false;
    if (!said)
    {
        said = true;
        report("gpuFree(%p): not a pointer gpuMalloc handed out (or freed twice): ignored", ptr);
    }
}

void gpuReserveMemory(GpuDevice device, MEMORY memory, uint64_t bytes)
{
    if (memory > MEMORY_READBACK)
    {
        return;
    }
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    MemoryPool& pool = vulkanDevice->pools[memory];
    std::unique_lock lock(pool.mutex);
    pool.keep = std::max<VkDeviceSize>(pool.keep, bytes); // already now, so that freeSpares leaves what is made here
    while (pool.stats.reserved < bytes)
    {
        if (vulkanDevice->addBlock(pool, std::min<VkDeviceSize>(pool.blockSize, std::max<VkDeviceSize>(bytes - pool.stats.reserved, 1ull << 20))) != nullptr)
        {
            continue;
        }
        lock.unlock();
        const bool again = vulkanDevice->freeSpares();
        lock.lock();
        if (!again)
        {
            vulkanDevice->reportNoMemory(pool, bytes - std::min<VkDeviceSize>(bytes, pool.stats.reserved));
            pool.keep = std::min<VkDeviceSize>(pool.keep, pool.stats.reserved);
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
    MemoryPool& pool = device->vulkanDevice->pools[memory];
    const VkDeviceSize available = device->vulkanDevice->available(pool);
    std::scoped_lock lock(pool.mutex);
    GpuMemoryStats stats = pool.stats;
    stats.available = available;
    for (auto& block : pool.blocks)
    {
        stats.largestFree = std::max<uint64_t>(stats.largestFree, block->ranges.largestFree());
        stats.freeRanges += block->ranges.freeRanges();
    }
    return stats;
}

void* gpuHostToDevicePointer(GpuDevice device, void* ptr)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    Allocation alloc = vulkanDevice->findAllocation(ptr);
    if (alloc.buffer != VK_NULL_HANDLE)
    {
        return reinterpret_cast<void*>(alloc.address + (static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(alloc.ptr)));
    }
    return nullptr;
}

bool gpuTextureSupported(GpuDevice device, GpuTextureDesc desc)
{
    return device->vulkanDevice->textureProblem(completeTextureDesc(desc)).empty();
}

GpuTextureSizeAlign gpuTextureSizeAlign(GpuDevice device, GpuTextureDesc desc)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    desc = completeTextureDesc(desc);
    // An unsupported texture has no size; gpuCreateTexture says why.
    VkImage image = vulkanDevice->textureProblem(desc).empty() ? vulkanDevice->createImage(desc) : VK_NULL_HANDLE;
    if (image == VK_NULL_HANDLE)
    {
        return { 0, 1 };
    }

    VkMemoryRequirements imageMemoryRequirements = {};
    vulkanDevice->dispatchTable.getImageMemoryRequirements(image, &imageMemoryRequirements);
    vulkanDevice->dispatchTable.destroyImage(image, nullptr);

    return { imageMemoryRequirements.size, imageMemoryRequirements.alignment };
}

static VkImageMemoryBarrier layoutBarrier(GpuTexture texture, VkImageLayout oldLayout, VkImageLayout newLayout)
{
    VkImageMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = texture->image;
    barrier.subresourceRange.aspectMask = imageAspects(texture->desc.format);
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    return barrier;
}

// Records an image layout transition. Images are never used in UNDEFINED on
// drivers that honour layouts (e.g. Mesa RADV), so every image access path
// routes through here. Conservative ALL_COMMANDS stage / MEMORY access masks
// keep this simple and hazard-free; it is a no-op when already in newLayout.
static void transitionImageLayout(VulkanDevice* vulkanDevice, VkCommandBuffer cb, GpuTexture texture, VkImageLayout newLayout)
{
    if (texture->currentLayout == newLayout)
    {
        return;
    }

    const VkImageMemoryBarrier barrier = layoutBarrier(texture, texture->currentLayout, newLayout);
    vulkanDevice->dispatchTable.cmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &barrier);

    texture->currentLayout = newLayout;
}

// How many layers a render pass can choose from in mip 0: the slices of a 3D texture.
static uint32_t attachmentLayers(const GpuTextureDesc& desc)
{
    return desc.type == TEXTURE_3D ? desc.dimensions.z : desc.layerCount;
}

static GpuTexture newTexture(const GpuTextureDesc& desc, VkImage image, GpuDevice device)
{
    GpuTexture texture = new GpuTexture_T{ desc, image, device };
    if (desc.usage & (USAGE_COLOR_ATTACHMENT | USAGE_DEPTH_STENCIL_ATTACHMENT))
    {
        texture->attachmentViews = std::make_unique<std::atomic<VkImageView>[]>(size_t(desc.mipCount) * attachmentLayers(desc));
    }
    return texture;
}

GpuTexture gpuCreateTexture(GpuDevice device, GpuTextureDesc desc, void* ptrGpu)
{
    NGAPI_PROFILE("gpu.create_texture");
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    desc = completeTextureDesc(desc);
    const std::string problem = vulkanDevice->textureProblem(desc);
    if (!problem.empty())
    {
        report("can't create the %s texture (%s, %u x %u x %u, %u mips, %u layers): %s",
               textureTypeNames[std::min(desc.type, TEXTURE_NONE)], formatInfo(desc.format).name,
               desc.dimensions.x, desc.dimensions.y, desc.dimensions.z, desc.mipCount, desc.layerCount, problem.c_str());
        return nullptr;
    }
    Allocation alloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(ptrGpu));
    if (alloc.memory == VK_NULL_HANDLE)
    {
        report("can't create a texture: its memory isn't a GPU pointer from gpuMalloc");
        return nullptr;
    }

    VkImage image = vulkanDevice->createImage(desc);
    const VkDeviceSize offset = reinterpret_cast<VkDeviceAddress>(ptrGpu) - alloc.address;
    if (image != VK_NULL_HANDLE)
    {
        VkMemoryRequirements requirements = {};
        vulkanDevice->dispatchTable.getImageMemoryRequirements(image, &requirements);
        if (offset % requirements.alignment != 0)
        {
            report("can't create a texture: its memory%s isn't at a multiple of %llu bytes. Give gpuMalloc the align of gpuTextureSizeAlign",
                   forName(vulkanDevice->nameAt(reinterpret_cast<VkDeviceAddress>(ptrGpu)).c_str()).c_str(), static_cast<unsigned long long>(requirements.alignment));
            vulkanDevice->dispatchTable.destroyImage(image, nullptr);
            return nullptr;
        }
    }
    if (image == VK_NULL_HANDLE || vulkanDevice->dispatchTable.bindImageMemory(image, alloc.memory, offset) != VK_SUCCESS)
    {
        report("can't create a texture: the driver is out of memory");
        vulkanDevice->dispatchTable.destroyImage(image, nullptr);
        return nullptr;
    }

    if (vulkanDevice->setDebugUtilsObjectName != nullptr)
    {
        const std::string name = vulkanDevice->nameAt(reinterpret_cast<VkDeviceAddress>(ptrGpu));
        VkDebugUtilsObjectNameInfoEXT nameInfo = {};
        nameInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
        nameInfo.objectType = VK_OBJECT_TYPE_IMAGE;
        nameInfo.objectHandle = reinterpret_cast<uint64_t>(image);
        nameInfo.pObjectName = name.c_str();
        if (!name.empty())
        {
            vulkanDevice->setDebugUtilsObjectName(vulkanDevice->device.device, &nameInfo);
        }
    }

    GpuTexture texture = newTexture(desc, image, device);

    // The next submission starts by moving the image out of UNDEFINED into its
    // resting layout (see gpuSubmit): using it in UNDEFINED hangs the GPU on
    // drivers that honour layouts (RADV). Whatever uses the texture is submitted
    // after this, so command buffers can take that as done.
    texture->currentLayout = VK_IMAGE_LAYOUT_GENERAL;
    std::lock_guard lock(vulkanDevice->newTexturesMutex);
    vulkanDevice->newTextures.insert(texture);
    return texture;
}

// Descriptor-patching devices keep each view's real descriptor in a
// device-global array (descriptorDataCpu [0] / rwDescriptorDataCpu [1]) and put
// its byte offset in the user's heap entry. A view keeps its slot until its
// texture is destroyed. UINT32_MAX when there are none left.
static uint32_t acquirePatchSlot(VulkanDevice* vulkanDevice, uint32_t type)
{
    std::lock_guard lock(vulkanDevice->patchSlotMutex);
    auto& freeList = vulkanDevice->freePatchSlots[type];
    if (!freeList.empty())
    {
        const uint32_t slot = freeList.back();
        freeList.pop_back();
        return slot;
    }
    return vulkanDevice->nextPatchSlot[type] < vulkanDevice->descriptorCount ? vulkanDevice->nextPatchSlot[type]++ : UINT32_MAX;
}

// Destroys the texture's views, and with them every descriptor of it.
static void destroyViews(VulkanDevice* vulkanDevice, GpuTexture texture)
{
    for (const TextureView& view : texture->views)
    {
        vulkanDevice->dispatchTable.destroyImageView(view.view, nullptr);
    }
    if (texture->attachmentViews)
    {
        for (size_t i = 0; i < size_t(texture->desc.mipCount) * attachmentLayers(texture->desc); i++)
        {
            vulkanDevice->dispatchTable.destroyImageView(texture->attachmentViews[i].load(), nullptr);
        }
    }

    // Only for this: a driver can take a while to destroy a view, and other threads would wait.
    std::lock_guard lock(vulkanDevice->patchSlotMutex);
    for (const TextureView& view : texture->views)
    {
        if (view.patchSlot != UINT32_MAX)
        {
            vulkanDevice->freePatchSlots[view.key.writable].push_back(view.patchSlot);
        }
    }
    texture->views.clear();
}

// The app only waits for its own use of a texture. Setting it up may still be to
// come, or be in a submission from another thread that is still running.
static void waitForSetUp(VulkanDevice* vulkanDevice, GpuTexture texture)
{
    uint64_t setUpAt = texture->setUpAt.load(std::memory_order_acquire);
    if (setUpAt == 0)
    {
        // Under submitMutex, so not halfway a submission either.
        std::lock_guard lock(vulkanDevice->submitMutex);
        std::lock_guard newTexturesLock(vulkanDevice->newTexturesMutex);
        if (vulkanDevice->newTextures.erase(texture) != 0)
        {
            return;
        }
        setUpAt = texture->setUpAt.load(std::memory_order_acquire);
    }

    if (vulkanDevice->lost)
    {
        return; // nothing runs any more
    }

    uint64_t done = 0;
    if (vulkanDevice->dispatchTable.getSemaphoreCounterValue(texture->setUpOn->progress, &done) != VK_SUCCESS || done < setUpAt)
    {
        VkSemaphoreWaitInfo waitInfo = {};
        waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &texture->setUpOn->progress;
        waitInfo.pValues = &setUpAt;
        vulkanDevice->dispatchTable.waitSemaphores(&waitInfo, UINT64_MAX);
    }
}

void gpuDestroyTexture(GpuTexture texture)
{
    NGAPI_PROFILE("gpu.destroy_texture");
    if (texture == nullptr)
    {
        return;
    }

    VulkanDevice* vulkanDevice = texture->device->vulkanDevice;
    waitForSetUp(vulkanDevice, texture);
    destroyViews(vulkanDevice, texture);
    vulkanDevice->dispatchTable.destroyImage(texture->image, nullptr);
    delete texture;
}

// Fills in a view's defaults. Returns what is wrong with it, or nothing.
static std::string completeView(VulkanDevice* vulkanDevice, const GpuTextureDesc& texture, const GpuViewDesc& desc, bool writable, TextureViewKey* key)
{
    *key = { .type = desc.type == TEXTURE_NONE ? texture.type : desc.type,
             .format = desc.format == FORMAT_NONE ? texture.format : desc.format,
             .baseMip = desc.baseMip,
             .baseLayer = desc.baseLayer,
             .writable = writable };
    if (writable && isCube(key->type))
    {
        key->type = TEXTURE_2D_ARRAY; // shaders have no writable cubes
    }
    const std::string as = std::string("viewed as ") + textureTypeNames[std::min(key->type, TEXTURE_NONE)] + ", ";

    if (!(texture.usage & (writable ? USAGE_STORAGE : USAGE_SAMPLED)))
    {
        return writable ? "for shaders to write to it, it needs USAGE_STORAGE" : "for shaders to read it, it needs USAGE_SAMPLED";
    }
    if (key->type >= TEXTURE_NONE || imageType(key->type) != imageType(texture.type) || (isCube(key->type) && !isCube(texture.type)))
    {
        return as + "which it can't be";
    }

    const FormatInfo& format = formatInfo(texture.format);
    if (key->format != texture.format && (key->format != format.twin || format.twin == FORMAT_NONE))
    {
        return std::string("viewed as ") + formatInfo(key->format).name + ", but a view's format is the texture's own, or its _SRGB or _UNORM twin";
    }
    if (!(vulkanDevice->formatFeatures[key->format] & (writable ? VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT : VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)))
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

static GpuTextureDescriptor viewDescriptor(GpuTexture texture, const GpuViewDesc& desc, bool writable)
{
    if (texture == nullptr)
    {
        report("no descriptor for a null texture");
        return {};
    }
    VulkanDevice* vulkanDevice = texture->device->vulkanDevice;
    TextureViewKey key;
    const std::string problem = completeView(vulkanDevice, texture->desc, desc, writable, &key);
    if (!problem.empty())
    {
        report("no descriptor for the %s texture (%s): %s", textureTypeNames[texture->desc.type], formatInfo(texture->desc.format).name, problem.c_str());
        return {};
    }

    std::lock_guard lock(texture->viewsMutex);
    auto view = std::find_if(texture->views.begin(), texture->views.end(), [&](const TextureView& existing)
                             { return existing.key == key; });
    const bool isNew = view == texture->views.end();
    if (isNew)
    {
        TextureView created = { .key = key };
        if (vulkanDevice->descriptorsNeedPatching())
        {
            created.patchSlot = acquirePatchSlot(vulkanDevice, writable);
            if (created.patchSlot == UINT32_MAX)
            {
                report("no descriptor: there are already %u views for shaders to %s, as many as GpuDeviceOptions::textureHeapSize allows",
                       vulkanDevice->descriptorCount, writable ? "write to" : "read");
                return {};
            }
        }
        created.view = vulkanDevice->createView(texture->image, key, writable ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT);
        if (created.view == VK_NULL_HANDLE)
        {
            if (created.patchSlot != UINT32_MAX)
            {
                std::lock_guard slotLock(vulkanDevice->patchSlotMutex);
                vulkanDevice->freePatchSlots[writable].push_back(created.patchSlot);
            }
            report("no descriptor: the driver is out of memory");
            return {};
        }
        view = texture->views.insert(view, created);
    }

    const auto& sizes = vulkanDevice->descriptorBufferProperties;
    const size_t size = writable ? sizes.storageImageDescriptorSize : sizes.sampledImageDescriptorSize;
    GpuTextureDescriptor descriptor = {};
    void* destination = descriptor.data;
    if (vulkanDevice->descriptorsNeedPatching())
    {
        // The descriptor arrays are created with the device, and the slot is
        // this view's alone, so concurrent view creation is safe.
        descriptor.data[0] = view->patchSlot * size; // byte offset in our array
        descriptor.data[1] = writable;               // which of them
        destination = static_cast<uint8_t*>(writable ? vulkanDevice->rwDescriptorDataCpu : vulkanDevice->descriptorDataCpu) + descriptor.data[0];
        if (!isNew)
        {
            return descriptor;
        }
    }

    VkDescriptorImageInfo imageInfo = {};
    imageInfo.imageView = view->view;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorGetInfoEXT getInfo = {};
    getInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    getInfo.type = writable ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    getInfo.data.pSampledImage = &imageInfo; // pStorageImage is the same member of the union
    vulkanDevice->dispatchTable.getDescriptorEXT(&getInfo, size, destination);
    return descriptor;
}

GpuTextureDescriptor gpuTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc)
{
    return viewDescriptor(texture, desc, false);
}

GpuTextureDescriptor gpuRWTextureViewDescriptor(GpuTexture texture, GpuViewDesc desc)
{
    return viewDescriptor(texture, desc, true);
}

// Lazily creates the internal sampler descriptor heap (set 2) with the
// default sampler at slot 0; static samplers fill the slots above it.
bool ensureSamplerHeap(VulkanDevice* vulkanDevice)
{
    if (vulkanDevice->samplerDescriptors.buffer != VK_NULL_HANDLE)
    {
        return true;
    }

    auto cpu = gpuMallocHidden(vulkanDevice,
                               vulkanDevice->samplerDescriptorSetLayoutSize,
                               vulkanDevice->descriptorBufferProperties.descriptorBufferOffsetAlignment,
                               MEMORY_DEFAULT,
                               librarysOwn,
                               true // sampler
    );
    if (cpu == nullptr)
    {
        return false;
    }

    vulkanDevice->samplerDescriptors = vulkanDevice->findAllocation(cpu);

    VkDescriptorGetInfoEXT samplerDescriptorGetInfo = {};
    samplerDescriptorGetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    samplerDescriptorGetInfo.type = VK_DESCRIPTOR_TYPE_SAMPLER;
    samplerDescriptorGetInfo.data.pSampler = &vulkanDevice->defaultSampler;
    vulkanDevice->dispatchTable.getDescriptorEXT(&samplerDescriptorGetInfo, vulkanDevice->descriptorBufferProperties.samplerDescriptorSize, vulkanDevice->samplerDescriptors.ptr);
    return true;
}

// Scans SPIR-V for sampler declarations (see Sampler.h): 64-bit specialization
// constants whose default carries STATIC_SAMPLER_MAGIC, and 32-bit literals
// carrying INLINE_SAMPLER_MAGIC. Types and decorations precede constants in a
// valid module, so one pass is enough.
struct StaticSamplerRequests
{
    std::vector<std::pair<uint32_t, uint64_t>> spec;         // SpecId -> packed 48-bit state
    std::vector<std::pair<size_t, uint64_t>> inlineLiterals; // value word index -> canonical state
};

StaticSamplerRequests findStaticSamplerRequests(ByteSpan ir)
{
    StaticSamplerRequests requests;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(ir.data());
    const size_t wordCount = ir.size() / sizeof(uint32_t);
    if (wordCount < 5 || words[0] != 0x07230203) // little-endian SPIR-V only
    {
        return requests;
    }

    std::map<uint32_t, uint32_t> specIds;       // result id -> SpecId
    std::map<uint32_t, uint32_t> unsignedWidth; // type id -> integer width (unsigned types only)
    for (size_t at = 5; at < wordCount;)
    {
        const uint32_t length = words[at] >> 16;
        const uint32_t opcode = words[at] & 0xffff;
        if (length == 0 || at + length > wordCount)
        {
            break;
        }

        constexpr uint32_t OpTypeInt = 21, OpConstant = 43, OpSpecConstant = 50, OpDecorate = 71, DecorationSpecId = 1;
        if (opcode == OpTypeInt && length == 4 && words[at + 3] == 0)
        {
            unsignedWidth[words[at + 1]] = words[at + 2];
        }
        else if (opcode == OpDecorate && length == 4 && words[at + 2] == DecorationSpecId)
        {
            specIds[words[at + 1]] = words[at + 3];
        }
        else if (opcode == OpSpecConstant && length == 5 && unsignedWidth[words[at + 1]] == 64)
        {
            const uint64_t value = words[at + 3] | (static_cast<uint64_t>(words[at + 4]) << 32);
            auto specId = specIds.find(words[at + 2]);
            if (specId != specIds.end() && (value & STATIC_SAMPLER_MAGIC_MASK) == STATIC_SAMPLER_MAGIC)
            {
                requests.spec.push_back({ specId->second, value & ~STATIC_SAMPLER_MAGIC_MASK });
            }
        }
        else if (opcode == OpConstant && length == 4 && unsignedWidth[words[at + 1]] == 32)
        {
            const uint32_t value = words[at + 3];
            if ((value & INLINE_SAMPLER_MAGIC_MASK) == INLINE_SAMPLER_MAGIC)
            {
                // Canonicalize to the 48-bit layout: inline samplers carry no
                // lod fields, so bias 0 (encoded 128) and an unbounded maxLod.
                const uint64_t state = (value & 0x7fffff) | (128ull << 23) | (255ull << 39);
                requests.inlineLiterals.push_back({ at + 3, state });
            }
        }
        at += length;
    }
    return requests;
}

// Returns the sampler heap slot for a packed 48-bit sampler state, creating
// and deduplicating the VkSampler on first use. None if it can't be created.
std::optional<uint32_t> staticSamplerSlot(VulkanDevice* vulkanDevice, uint64_t packedState)
{
    // Pipelines may be created from any thread; the lock covers the dedup
    // lookup, slot allocation and the descriptor write.
    std::lock_guard lock(vulkanDevice->samplerMutex);

    auto existing = vulkanDevice->staticSamplerSlots.find(packedState);
    if (existing != vulkanDevice->staticSamplerSlots.end())
    {
        return existing->second;
    }

    const uint32_t slot = vulkanDevice->nextSamplerSlot;
    if (slot == VulkanDevice::samplerCount)
    {
        report("can't create a pipeline: there are %u different static samplers already, and can't be more", slot - 1); // without the default one
        return std::nullopt;
    }

    constexpr VkFilter filters[] = { VK_FILTER_NEAREST, VK_FILTER_LINEAR };
    constexpr VkSamplerMipmapMode mipModes[] = { VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_MIPMAP_MODE_LINEAR };
    constexpr VkSamplerAddressMode addressModes[] = { VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                                      VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                                                      VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE };
    constexpr VkBorderColor borderColors[] = { VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                                               VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE };
    // There are more numbers than modes and colors. The others count as 0.
    const auto addressMode = [&](uint32_t shift)
    {
        const uint32_t mode = (packedState >> shift) & 7;
        return addressModes[mode < std::size(addressModes) ? mode : WRAP];
    };
    const uint32_t border = (packedState >> 17) & 3;

    const VkPhysicalDeviceLimits& limits = vulkanDevice->physicalDeviceProperties2.properties.limits;

    VkSamplerCreateInfo samplerInfo = {};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.minFilter = filters[packedState & 1];
    samplerInfo.magFilter = filters[(packedState >> 1) & 1];
    samplerInfo.mipmapMode = mipModes[(packedState >> 2) & 1];
    samplerInfo.addressModeU = addressMode(3);
    samplerInfo.addressModeV = addressMode(6);
    samplerInfo.addressModeW = addressMode(9);
    samplerInfo.borderColor = borderColors[border < std::size(borderColors) ? border : TRANSPARENT_BLACK];

    const uint32_t maxAnisotropy = (packedState >> 12) & 31;
    if (maxAnisotropy > 1)
    {
        samplerInfo.anisotropyEnable = VK_TRUE;
        samplerInfo.maxAnisotropy = std::min(static_cast<float>(maxAnisotropy), limits.maxSamplerAnisotropy);
    }

    const uint32_t compare = (packedState >> 19) & 15;
    if (compare > COMPARE_NONE && compare <= COMPARE_ALWAYS)
    {
        samplerInfo.compareEnable = VK_TRUE;
        samplerInfo.compareOp = static_cast<VkCompareOp>(compare - 1);
    }

    const float lodBias = static_cast<float>((packedState >> 23) & 255) / 16.0f - 8.0f;
    samplerInfo.mipLodBias = std::clamp(lodBias, -limits.maxSamplerLodBias, limits.maxSamplerLodBias);
    samplerInfo.minLod = static_cast<float>((packedState >> 31) & 255) / 16.0f;
    const uint32_t maxLodBits = (packedState >> 39) & 255;
    samplerInfo.maxLod = maxLodBits == 255 ? VK_LOD_CLAMP_NONE : static_cast<float>(maxLodBits) / 16.0f;

    VkSampler sampler = VK_NULL_HANDLE;
    const VkResult result = vulkanDevice->dispatchTable.createSampler(&samplerInfo, nullptr, &sampler);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a pipeline's static sampler", result);
        return std::nullopt;
    }
    vulkanDevice->nextSamplerSlot++;
    vulkanDevice->staticSamplers.push_back(sampler);

    VkDescriptorGetInfoEXT getInfo = {};
    getInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    getInfo.type = VK_DESCRIPTOR_TYPE_SAMPLER;
    getInfo.data.pSampler = &sampler;
    vulkanDevice->dispatchTable.getDescriptorEXT(&getInfo,
                                                 vulkanDevice->descriptorBufferProperties.samplerDescriptorSize,
                                                 static_cast<uint8_t*>(vulkanDevice->samplerDescriptors.ptr) +
                                                     vulkanDevice->samplerDescriptorSetLayoutOffset +
                                                     slot * vulkanDevice->descriptorBufferProperties.samplerDescriptorSize);

    vulkanDevice->staticSamplerSlots[packedState] = slot;
    return slot;
}

// Per-stage sampler resolution: STATIC_SAMPLER spec constants get a
// VkSpecializationInfo mapping them to their heap slots; INLINE_SAMPLER
// literals are patched in a copy of the IR. Must stay alive until the
// pipeline is created.
struct StaticSamplerStage
{
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint64_t> slots;
    VkSpecializationInfo info = {};
    std::vector<uint8_t> patchedIR;

    // Returns the IR to create the shader module from and sets *specInfo for
    // the stage (or nullptr). No IR if a sampler can't be created.
    ByteSpan prepare(VulkanDevice* vulkanDevice, ByteSpan ir, const VkSpecializationInfo** specInfo)
    {
        auto requests = findStaticSamplerRequests(ir);

        for (auto& [specId, packedState] : requests.spec)
        {
            const auto slot = staticSamplerSlot(vulkanDevice, packedState);
            if (!slot)
            {
                return {};
            }
            entries.push_back({ specId, static_cast<uint32_t>(slots.size() * sizeof(uint64_t)), sizeof(uint64_t) });
            slots.push_back(*slot);
        }
        *specInfo = nullptr;
        if (!entries.empty())
        {
            info.mapEntryCount = static_cast<uint32_t>(entries.size());
            info.pMapEntries = entries.data();
            info.dataSize = slots.size() * sizeof(uint64_t);
            info.pData = slots.data();
            *specInfo = &info;
        }

        if (requests.inlineLiterals.empty())
        {
            return ir;
        }
        patchedIR.assign(ir.data(), ir.data() + ir.size());
        uint32_t* words = reinterpret_cast<uint32_t*>(patchedIR.data());
        for (auto& [wordIndex, packedState] : requests.inlineLiterals)
        {
            const auto slot = staticSamplerSlot(vulkanDevice, packedState);
            if (!slot)
            {
                return {};
            }
            words[wordIndex] = *slot;
        }
        return ByteSpan(patchedIR.data(), patchedIR.size());
    }
};

// The shader stages, as SPIR-V numbers them.
enum ExecutionModel : uint32_t
{
    ExecutionModelVertex = 0,
    ExecutionModelPixel = 4,
    ExecutionModelCompute = 5,
    ExecutionModelTask = 5364,
    ExecutionModelMesh = 5365
};

static const char* stageName(uint32_t model)
{
    switch (model)
    {
    case ExecutionModelVertex:
        return "vertex";
    case ExecutionModelPixel:
        return "pixel";
    case ExecutionModelCompute:
        return "compute";
    case ExecutionModelTask:
        return "task";
    case ExecutionModelMesh:
        return "mesh";
    default:
        return "another stage";
    }
}

// Whether `ir` is a compiled shader with that entry point; says so if not. From drivers
// there is only an error code, or a crash.
static bool checkShader(ByteSpan ir, ExecutionModel model, const std::string& entry)
{
    if (ir.empty())
    {
        report("can't create a pipeline: the %s shader is empty", stageName(model));
        return false;
    }
    const uint32_t* words = reinterpret_cast<const uint32_t*>(ir.data());
    const size_t wordCount = ir.size() / sizeof(uint32_t);
    if (wordCount < 5 || ir.size() % sizeof(uint32_t) != 0 || words[0] != 0x07230203)
    {
        report("can't create a pipeline: the %s shader isn't SPIR-V", stageName(model));
        return false;
    }

    std::string others;
    for (size_t at = 5; at < wordCount;)
    {
        const uint32_t length = words[at] >> 16;
        const uint32_t opcode = words[at] & 0xffff;
        if (length == 0 || at + length > wordCount)
        {
            break;
        }
        constexpr uint32_t OpEntryPoint = 15; // its model, its id, and its name, which ends with a 0
        if (opcode == OpEntryPoint && length > 3)
        {
            const char* characters = reinterpret_cast<const char*>(&words[at + 3]);
            const std::string name(characters, std::find(characters, characters + (length - 3) * sizeof(uint32_t), '\0'));
            if (words[at + 1] == model && name == entry)
            {
                return true;
            }
            others += (others.empty() ? ", only \"" : ", \"") + name + "\" (" + stageName(words[at + 1]) + ")";
        }
        at += length;
    }
    report("can't create a pipeline: the shader has no %s entry point \"%s\"%s", stageName(model), entry.c_str(), others.c_str());
    return false;
}

GpuPipeline gpuCreateComputePipeline(GpuDevice device, ByteSpan computeIR, const char* entry, uint32_t requiredSubgroupSize)
{
    NGAPI_PROFILE("gpu.create_compute_pipeline");
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    if (!checkShader(computeIR, ExecutionModelCompute, entry))
    {
        return nullptr;
    }

    VkShaderModuleCreateInfo shaderModuleCreateInfo = {};
    StaticSamplerStage samplerStage;
    const VkSpecializationInfo* samplerSpecInfo = nullptr;
    ByteSpan moduleIR = samplerStage.prepare(vulkanDevice, computeIR, &samplerSpecInfo);
    if (moduleIR.empty())
    {
        return nullptr;
    }

    shaderModuleCreateInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderModuleCreateInfo.codeSize = moduleIR.size();
    shaderModuleCreateInfo.pCode = reinterpret_cast<const uint32_t*>(moduleIR.data());
    VkShaderModule shaderModule;
    auto createResult = vulkanDevice->dispatchTable.createShaderModule(&shaderModuleCreateInfo, nullptr, &shaderModule);
    if (createResult != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a compute pipeline", createResult);
        return nullptr;
    }

    VkComputePipelineCreateInfo pipelineCreateInfo = {};
    pipelineCreateInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineCreateInfo.layout = vulkanDevice->layout[VK_PIPELINE_BIND_POINT_COMPUTE];
    pipelineCreateInfo.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    pipelineCreateInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineCreateInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineCreateInfo.stage.module = shaderModule;
    pipelineCreateInfo.stage.pSpecializationInfo = samplerSpecInfo;
    pipelineCreateInfo.stage.pName = entry;

    // Cooperative-matrix shaders use Subgroup memory scope and require a fixed,
    // fully-populated subgroup size; pin it (clamped to the device's supported
    // range) so the dispatch doesn't fault on hardware whose default subgroup
    // size differs from what the shader was compiled for.
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo requiredSubgroupSizeInfo = {};
    const VkPhysicalDeviceSubgroupSizeControlProperties& subgroupLimits = vulkanDevice->subgroupSizeControlProperties;
    if (requiredSubgroupSize != 0 && (subgroupLimits.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
    {
        uint32_t clamped = std::clamp(requiredSubgroupSize, subgroupLimits.minSubgroupSize, subgroupLimits.maxSubgroupSize);
        requiredSubgroupSizeInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        requiredSubgroupSizeInfo.requiredSubgroupSize = clamped;
        pipelineCreateInfo.stage.pNext = &requiredSubgroupSizeInfo;
        pipelineCreateInfo.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }

    VkPipeline pipeline;
    createResult = vulkanDevice->dispatchTable.createComputePipelines(VK_NULL_HANDLE, 1, &pipelineCreateInfo, nullptr, &pipeline);
    vulkanDevice->dispatchTable.destroyShaderModule(shaderModule, nullptr);

    if (createResult != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a compute pipeline", createResult);
        return nullptr;
    }

    return new GpuPipeline_T{ pipeline, VK_PIPELINE_BIND_POINT_COMPUTE, device };
}

// Everything here used to be created lazily on first use — including inside
// command recording. Creating it all at device creation removes that whole
// class of cross-thread first-use races; the sizes are bounded by
// descriptorCount, so eager creation costs a few fixed buffers. (What each queue
// has of its own is up to gpuCreateQueue.) False if there is no memory for it.
bool initDeviceResources(GpuDevice device)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;

    if (!ensureSamplerHeap(vulkanDevice))
    {
        return false;
    }

    if (vulkanDevice->descriptorsNeedPatching())
    {
        const auto& props = vulkanDevice->descriptorBufferProperties;
        vulkanDevice->descriptorDataCpu =
            gpuMallocHidden(vulkanDevice, props.sampledImageDescriptorSize * vulkanDevice->descriptorCount, GPU_DEFAULT_ALIGNMENT, MEMORY_DEFAULT);
        if (vulkanDevice->descriptorDataCpu == nullptr)
        {
            return false;
        }
        vulkanDevice->rwDescriptorDataCpu =
            gpuMallocHidden(vulkanDevice, props.storageImageDescriptorSize * vulkanDevice->descriptorCount, GPU_DEFAULT_ALIGNMENT, MEMORY_DEFAULT);
        if (vulkanDevice->rwDescriptorDataCpu == nullptr)
        {
            return false;
        }

        // Embedded at build time (PatchDescriptorsSpv.h) so the library works
        // without a .spv file on disk; copied because ByteSpan is non-const.
        std::vector<uint8_t> patchDescriptorsSpv(std::begin(NgapiPatchDescriptorsSpv), std::end(NgapiPatchDescriptorsSpv));
        vulkanDevice->patchDescriptorsPipeline = gpuCreateComputePipeline(device, patchDescriptorsSpv);
        return vulkanDevice->patchDescriptorsPipeline != nullptr;
    }
    return true;
}

// How a target is blended to: by `blend`, or not at all when there is none or
// its format can't be, as integers can't.
static VkPipelineColorBlendAttachmentState blendAttachment(const VulkanDevice* vulkanDevice, const ColorTarget& target, const GpuBlendDesc* blend)
{
    const GpuBlendDesc opaque = {};
    const GpuBlendDesc& desc = blend != nullptr ? *blend : opaque;
    const uint8_t writeMask = target.writeMask & desc.colorWriteMask;

    VkPipelineColorBlendAttachmentState attachment = {};
    attachment.blendEnable = blend != nullptr && (vulkanDevice->formatFeatures[formatInfo(target.format).format] & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT);
    attachment.srcColorBlendFactor = gpuFactorToVkFactor(desc.srcColorFactor);
    attachment.dstColorBlendFactor = gpuFactorToVkFactor(desc.dstColorFactor);
    attachment.colorBlendOp = gpuBlendOpToVkBlendOp(desc.colorOp);
    attachment.srcAlphaBlendFactor = gpuFactorToVkFactor(desc.srcAlphaFactor);
    attachment.dstAlphaBlendFactor = gpuFactorToVkFactor(desc.dstAlphaFactor);
    attachment.alphaBlendOp = gpuBlendOpToVkBlendOp(desc.alphaOp);
    attachment.colorWriteMask =
        ((writeMask & 0x1) ? VK_COLOR_COMPONENT_R_BIT : 0) |
        ((writeMask & 0x2) ? VK_COLOR_COMPONENT_G_BIT : 0) |
        ((writeMask & 0x4) ? VK_COLOR_COMPONENT_B_BIT : 0) |
        ((writeMask & 0x8) ? VK_COLOR_COMPONENT_A_BIT : 0);
    return attachment;
}

static constexpr size_t maxColorTargets = std::size(GpuRenderPassDesc{}.color);

// Whether gpuSetBlendState decides how the pipeline blends.
static bool blendsDynamically(const VulkanDevice* vulkanDevice, const GpuRasterDesc& desc)
{
    return vulkanDevice->dynamicBlend && desc.blendState == nullptr && !desc.colorTargets.empty();
}

VkPipeline gpuCreateGraphicsPipelineInternal(VulkanDevice* vulkanDevice, ByteSpan vertexIR, ByteSpan meshletIR, ByteSpan pixelIR, GpuRasterDesc desc)
{
    if (desc.colorTargets.size() > maxColorTargets)
    {
        report("can't create a pipeline with %zu colour targets: a render pass has at most %zu", desc.colorTargets.size(), maxColorTargets);
        return VK_NULL_HANDLE;
    }
    if (pixelIR.empty() && !desc.colorTargets.empty())
    {
        report("can't create a pipeline with colour targets but no pixel shader");
        return VK_NULL_HANDLE;
    }

    bool vertex = vertexIR.size() > 0;
    ByteSpan actualIR = vertex ? vertexIR : meshletIR;
    if (!checkShader(actualIR, vertex ? ExecutionModelVertex : ExecutionModelMesh, "main") ||
        (!pixelIR.empty() && !checkShader(pixelIR, ExecutionModelPixel, "main")))
    {
        return VK_NULL_HANDLE;
    }

    StaticSamplerStage vertexSamplerStage;
    const VkSpecializationInfo* vertexSamplerSpecInfo = nullptr;
    ByteSpan vertexModuleIR = vertexSamplerStage.prepare(vulkanDevice, actualIR, &vertexSamplerSpecInfo);

    StaticSamplerStage pixelSamplerStage;
    const VkSpecializationInfo* pixelSamplerSpecInfo = nullptr;
    ByteSpan pixelModuleIR = pixelIR.empty() ? pixelIR : pixelSamplerStage.prepare(vulkanDevice, pixelIR, &pixelSamplerSpecInfo);
    if (vertexModuleIR.empty() || (pixelModuleIR.empty() && !pixelIR.empty()))
    {
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo vertexShaderModuleCreateInfo = {};
    vertexShaderModuleCreateInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vertexShaderModuleCreateInfo.codeSize = vertexModuleIR.size();
    vertexShaderModuleCreateInfo.pCode = reinterpret_cast<const uint32_t*>(vertexModuleIR.data());
    VkShaderModule vertexShaderModule = VK_NULL_HANDLE;
    VkResult result = vulkanDevice->dispatchTable.createShaderModule(&vertexShaderModuleCreateInfo, nullptr, &vertexShaderModule);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a graphics pipeline", result);
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo pixelShaderModuleCreateInfo = {};
    pixelShaderModuleCreateInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    pixelShaderModuleCreateInfo.codeSize = pixelModuleIR.size();
    pixelShaderModuleCreateInfo.pCode = reinterpret_cast<const uint32_t*>(pixelModuleIR.data());
    VkShaderModule pixelShaderModule = VK_NULL_HANDLE;
    if (!pixelIR.empty())
    {
        result = vulkanDevice->dispatchTable.createShaderModule(&pixelShaderModuleCreateInfo, nullptr, &pixelShaderModule);
    }
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a graphics pipeline", result);
        vulkanDevice->dispatchTable.destroyShaderModule(vertexShaderModule, nullptr);
        return VK_NULL_HANDLE;
    }

    VkPipelineShaderStageCreateInfo shaderStages[2] = {};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = vertex ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_MESH_BIT_NV;
    shaderStages[0].module = vertexShaderModule;
    shaderStages[0].pName = "main";
    shaderStages[0].pSpecializationInfo = vertexSamplerSpecInfo;

    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = pixelShaderModule;
    shaderStages[1].pName = "main";
    shaderStages[1].pSpecializationInfo = pixelSamplerSpecInfo;

    std::vector<VkFormat> colorFormats;
    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments;

    for (auto& target : desc.colorTargets)
    {
        colorFormats.push_back(gpuFormatToVkFormat(target.format));
        blendAttachments.push_back(blendAttachment(vulkanDevice, target, desc.blendState));
    }

    VkPipelineRenderingCreateInfo pipelineRenderingInfo = {};
    pipelineRenderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pipelineRenderingInfo.colorAttachmentCount = desc.colorTargets.size();
    pipelineRenderingInfo.pColorAttachmentFormats = colorFormats.data();
    pipelineRenderingInfo.depthAttachmentFormat = gpuFormatToVkFormat(desc.depthFormat);
    pipelineRenderingInfo.stencilAttachmentFormat = hasStencil(desc.depthFormat) ? pipelineRenderingInfo.depthAttachmentFormat : VK_FORMAT_UNDEFINED;

    VkPipelineColorBlendStateCreateInfo blendState = {};
    blendState.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blendState.attachmentCount = blendAttachments.size();
    blendState.pAttachments = blendAttachments.data();

    VkPipelineVertexInputStateCreateInfo vertexInputInfo = {};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssemblyInfo = {};
    inputAssemblyInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssemblyInfo.topology = desc.topology == TOPOLOGY_TRIANGLE_LIST ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST : desc.topology == TOPOLOGY_TRIANGLE_STRIP ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                                                                                             : desc.topology == TOPOLOGY_TRIANGLE_FAN     ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN
                                                                                                                                                          : VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;

    VkPipelineViewportStateCreateInfo viewportState = {};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;
    viewportState.pViewports = nullptr;
    viewportState.pScissors = nullptr;

    VkPipelineMultisampleStateCreateInfo multisampleState = {};
    multisampleState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampleState.rasterizationSamples = static_cast<VkSampleCountFlagBits>(desc.sampleCount);
    multisampleState.alphaToCoverageEnable = desc.alphaToCoverage ? VK_TRUE : VK_FALSE;

    VkPipelineRasterizationStateCreateInfo rasterizationState = {};
    rasterizationState.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizationState.cullMode = desc.cull == CULL_NONE  ? VK_CULL_MODE_NONE
                                  : desc.cull == CULL_ALL ? VK_CULL_MODE_FRONT_AND_BACK
                                                          : VK_CULL_MODE_BACK_BIT;
    // The back is culled, so the front is the side that CULL doesn't name.
    rasterizationState.frontFace = desc.cull == CULL_CCW ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizationState.lineWidth = 1.0f;
    rasterizationState.depthClampEnable = VK_FALSE;
    rasterizationState.rasterizerDiscardEnable = VK_FALSE;
    rasterizationState.depthBiasEnable = VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo depthStencilState = {};
    depthStencilState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencilState.depthTestEnable = (desc.depthFormat != FORMAT_NONE) ? VK_TRUE : VK_FALSE;
    depthStencilState.depthWriteEnable = (desc.depthFormat != FORMAT_NONE) ? VK_TRUE : VK_FALSE;
    depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
    depthStencilState.depthBoundsTestEnable = VK_FALSE;
    depthStencilState.stencilTestEnable = VK_FALSE; // dynamic, like the rest
    depthStencilState.minDepthBounds = 0.0f;
    depthStencilState.maxDepthBounds = 1.0f;

    VkPipelineDynamicStateCreateInfo dynamicState = {};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    std::vector<VkDynamicState> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    if (blendsDynamically(vulkanDevice, desc))
    {
        dynamicStates.push_back(VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT);
        dynamicStates.push_back(VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT);
        dynamicStates.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT);
    }
    dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamicState.pDynamicStates = dynamicStates.data();

    VkGraphicsPipelineCreateInfo pipelineCreateInfo = {};
    pipelineCreateInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineCreateInfo.pNext = &pipelineRenderingInfo;
    pipelineCreateInfo.layout = vulkanDevice->layout[VK_PIPELINE_BIND_POINT_GRAPHICS];
    pipelineCreateInfo.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    pipelineCreateInfo.pStages = shaderStages;
    pipelineCreateInfo.pVertexInputState = &vertexInputInfo;
    pipelineCreateInfo.pInputAssemblyState = &inputAssemblyInfo;
    pipelineCreateInfo.pColorBlendState = &blendState;
    pipelineCreateInfo.pViewportState = &viewportState;
    pipelineCreateInfo.pRasterizationState = &rasterizationState;
    pipelineCreateInfo.pDepthStencilState = &depthStencilState;
    pipelineCreateInfo.pMultisampleState = &multisampleState;
    pipelineCreateInfo.pDynamicState = &dynamicState;
    pipelineCreateInfo.stageCount = pixelIR.empty() ? 1 : 2;

    VkPipeline pipeline = VK_NULL_HANDLE;
    result = vulkanDevice->dispatchTable.createGraphicsPipelines(VK_NULL_HANDLE, 1, &pipelineCreateInfo, nullptr, &pipeline);
    vulkanDevice->dispatchTable.destroyShaderModule(vertexShaderModule, nullptr);
    vulkanDevice->dispatchTable.destroyShaderModule(pixelShaderModule, nullptr);

    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a graphics pipeline", result);
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

static GpuPipeline newGraphicsPipeline(GpuDevice device, VkPipeline pipeline, const GpuRasterDesc& desc)
{
    if (pipeline == VK_NULL_HANDLE)
    {
        return nullptr;
    }
    std::vector<ColorTarget> blendTargets;
    if (blendsDynamically(device->vulkanDevice, desc))
    {
        blendTargets.assign(desc.colorTargets.begin(), desc.colorTargets.end());
    }
    return new GpuPipeline_T{ pipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, device, std::move(blendTargets) };
}

GpuPipeline gpuCreateGraphicsPipeline(GpuDevice device, ByteSpan vertexIR, ByteSpan pixelIR, GpuRasterDesc desc)
{
    NGAPI_PROFILE("gpu.create_graphics_pipeline");
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    return newGraphicsPipeline(device, gpuCreateGraphicsPipelineInternal(vulkanDevice, vertexIR, ByteSpan{}, pixelIR, desc), desc);
}

GpuPipeline gpuCreateGraphicsMeshletPipeline(GpuDevice device, ByteSpan meshletIR, ByteSpan pixelIR, GpuRasterDesc desc)
{
    NGAPI_PROFILE("gpu.create_meshlet_pipeline");
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    return newGraphicsPipeline(device, gpuCreateGraphicsPipelineInternal(vulkanDevice, ByteSpan{}, meshletIR, pixelIR, desc), desc);
}

void gpuFreePipeline(GpuPipeline pipeline)
{
    NGAPI_PROFILE("gpu.free_pipeline");
    if (pipeline == nullptr)
    {
        return;
    }

    VulkanDevice* vulkanDevice = pipeline->device->vulkanDevice;
    vulkanDevice->dispatchTable.destroyPipeline(pipeline->pipeline, nullptr);
    delete pipeline;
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
    if (state != nullptr)
    {
        delete state;
    }
}

void gpuFreeBlendState(GpuBlendState state)
{
    if (state != nullptr)
    {
        delete state;
    }
}

GpuQueue gpuCreateQueue(GpuDevice device, QUEUE kind)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    DeviceQueue* queue = vulkanDevice->queueOf[kind];
    if (kind != QUEUE_TRANSFER && vulkanDevice->descriptorsNeedPatching())
    {
        std::lock_guard lock(vulkanDevice->submitMutex);
        const auto& props = vulkanDevice->descriptorBufferProperties;
        if (queue->patchedDescriptors == nullptr)
        {
            queue->patchedDescriptors =
                gpuMallocHidden(vulkanDevice, props.sampledImageDescriptorSize * vulkanDevice->descriptorCount, props.descriptorBufferOffsetAlignment, MEMORY_DESCRIPTOR, librarysHeap);
        }
        if (queue->patchedDescriptors != nullptr && queue->rwPatchedDescriptors == nullptr)
        {
            queue->rwPatchedDescriptors =
                gpuMallocHidden(vulkanDevice, props.storageImageDescriptorSize * vulkanDevice->descriptorCount, props.descriptorBufferOffsetAlignment, MEMORY_DESCRIPTOR, librarysHeap);
        }
        if (queue->rwPatchedDescriptors == nullptr)
        {
            return nullptr; // which gpuMallocHidden explained
        }
    }
    return new GpuQueue_T{ queue, device, kind };
}

void gpuDestroyQueue(GpuQueue queue)
{
    delete queue;
}

static void setDepthStencil(GpuCommandBuffer cb, const GpuDepthStencilDesc& desc)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkCommandBuffer cmd = cb->commandBuffer;

    // Depth state
    // Vulkan writes no depth without the test, so only writing it is a test that
    // always passes.
    vulkanDevice->dispatchTable.cmdSetDepthTestEnable(cmd, desc.depthMode != DEPTH_UNDEFINED ? VK_TRUE : VK_FALSE);
    vulkanDevice->dispatchTable.cmdSetDepthWriteEnable(cmd, (desc.depthMode & DEPTH_WRITE) ? VK_TRUE : VK_FALSE);
    vulkanDevice->dispatchTable.cmdSetDepthCompareOp(cmd, (desc.depthMode & DEPTH_READ) ? gpuOpToVkCompareOp(desc.depthTest) : VK_COMPARE_OP_ALWAYS);
    vulkanDevice->dispatchTable.cmdSetDepthBoundsTestEnable(cmd, VK_FALSE);

    // Depth bias
    bool depthBiasEnabled = desc.depthBias != 0.0f || desc.depthBiasSlopeFactor != 0.0f;
    vulkanDevice->dispatchTable.cmdSetDepthBiasEnable(cmd, depthBiasEnabled ? VK_TRUE : VK_FALSE);
    if (depthBiasEnabled)
    {
        vulkanDevice->dispatchTable.cmdSetDepthBias(cmd, desc.depthBias, desc.depthBiasClamp, desc.depthBiasSlopeFactor);
    }

    // Stencil state
    vulkanDevice->dispatchTable.cmdSetStencilTestEnable(cmd, desc.stencilTest ? VK_TRUE : VK_FALSE);

    if (desc.stencilTest)
    {
        vulkanDevice->dispatchTable.cmdSetStencilOp(
            cmd, VK_STENCIL_FACE_FRONT_BIT,
            gpuOpToVkStencilOp(desc.stencilFront.failOp),
            gpuOpToVkStencilOp(desc.stencilFront.passOp),
            gpuOpToVkStencilOp(desc.stencilFront.depthFailOp),
            gpuOpToVkCompareOp(desc.stencilFront.test));
        vulkanDevice->dispatchTable.cmdSetStencilOp(
            cmd, VK_STENCIL_FACE_BACK_BIT,
            gpuOpToVkStencilOp(desc.stencilBack.failOp),
            gpuOpToVkStencilOp(desc.stencilBack.passOp),
            gpuOpToVkStencilOp(desc.stencilBack.depthFailOp),
            gpuOpToVkCompareOp(desc.stencilBack.test));
        vulkanDevice->dispatchTable.cmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, desc.stencilReadMask);
        vulkanDevice->dispatchTable.cmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, desc.stencilWriteMask);
        vulkanDevice->dispatchTable.cmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, desc.stencilFront.reference);
        vulkanDevice->dispatchTable.cmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, desc.stencilBack.reference);
    }
}

// For pools whose command buffers the GPU is done with, or never got.
static void recycleCommandPools(VulkanDevice* vulkanDevice, DeviceQueue* queue, std::vector<CommandPool> pools)
{
    // Reset outside the lock, and without releasing resources: that keeps the
    // pool's memory warm.
    for (CommandPool& pool : pools)
    {
        vulkanDevice->dispatchTable.resetCommandPool(pool.pool, 0);
        pool.setsEnd = false;
        pool.heaps.clear();
        pool.partCount = 0;
        pool.steps.clear();
    }
    std::lock_guard lock(vulkanDevice->poolFreeListMutex);
    std::move(pools.begin(), pools.end(), std::back_inserter(queue->freePools));
}

// A command buffer that has begun, with a pool of its own: one that was used before if
// there is any, which takes the lock once per command buffer and never per command.
static VkResult beginCommandPool(VulkanDevice* vulkanDevice, DeviceQueue* queue, CommandPool* out)
{
    CommandPool pool;
    {
        std::lock_guard lock(vulkanDevice->poolFreeListMutex);
        if (!queue->freePools.empty())
        {
            pool = std::move(queue->freePools.back());
            queue->freePools.pop_back();
        }
    }

    if (pool.pool == VK_NULL_HANDLE)
    {
        VkCommandPoolCreateInfo poolInfo = {};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queue->family;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        VkResult result = vulkanDevice->dispatchTable.createCommandPool(&poolInfo, nullptr, &pool.pool);
        if (result != VK_SUCCESS)
        {
            return result;
        }

        VkCommandBufferAllocateInfo allocInfo = {};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = pool.pool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        result = vulkanDevice->dispatchTable.allocateCommandBuffers(&allocInfo, &pool.commandBuffer);
        if (result != VK_SUCCESS)
        {
            vulkanDevice->dispatchTable.destroyCommandPool(pool.pool, nullptr);
            return result;
        }
    }

    VkCommandBufferBeginInfo beginInfo = {};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult result = vulkanDevice->dispatchTable.beginCommandBuffer(pool.commandBuffer, &beginInfo);
    if (result != VK_SUCCESS)
    {
        recycleCommandPools(vulkanDevice, queue, { std::move(pool) });
        return result;
    }
    *out = std::move(pool);
    return VK_SUCCESS;
}

GpuCommandBuffer gpuStartCommandRecording(GpuQueue queue)
{
    VulkanDevice* vulkanDevice = queue->device->vulkanDevice;
    CommandPool pool;
    const VkResult result = beginCommandPool(vulkanDevice, queue->queue, &pool);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't start a command buffer", result);
        return nullptr;
    }
    const VkCommandBuffer commandBuffer = pool.commandBuffer;
    auto cb = new GpuCommandBuffer_T{ commandBuffer, queue->device, queue->queue, queue->kind, std::move(pool) };
    if (queue->kind == QUEUE_GRAPHICS)
    {
        setDepthStencil(cb, {}); // dynamic in every pipeline, so it must be set to draw
    }
    return cb;
}

// Whether the command buffer's queue does what `needed` does; says so if not. By the kind
// of queue that was asked for, so that a mistake shows on every GPU, also when the queue
// is the graphics one for want of another.
static bool runsOn(GpuCommandBuffer cb, QUEUE needed, const char* function)
{
    if (cb->kind <= needed)
    {
        return true;
    }
    report("%s does nothing: a %s queue can't do that", function, cb->kind == QUEUE_COMPUTE ? "compute" : "transfer");
    return false;
}

static VkSemaphoreSubmitInfo semaphoreSubmitInfo(VkSemaphore semaphore, uint64_t value = 0)
{
    VkSemaphoreSubmitInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    info.semaphore = semaphore;
    info.value = value; // ignored for binary semaphores
    info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return info;
}

static void haveDriverNotice(VulkanDevice* vulkanDevice, DeviceQueue* queue);

// Takes back what the queue's submissions that are done used, and returns their pools
// (recycleCommandPools). With submitMutex held.
//
// Work also counts as done if the GPU crashed in it: the driver resets the GPU then, and Vulkan
// lets it say nothing. But then the GPU never got to the command buffer's end, so the device is lost.
static std::vector<CommandPool> takeFinished(VulkanDevice* vulkanDevice, DeviceQueue* queue)
{
    std::vector<CommandPool> pools;
    bool cutShort = false;
    uint64_t done = 0;
    if (queue->inUse.empty() || vulkanDevice->dispatchTable.getSemaphoreCounterValue(queue->progress, &done) != VK_SUCCESS)
    {
        return pools;
    }
    while (!queue->inUse.empty() && queue->inUse.front().until <= done)
    {
        DeviceQueue::InUse& used = queue->inUse.front();
        if (used.pool.pool != VK_NULL_HANDLE)
        {
            cutShort = cutShort || (used.pool.setsEnd && vulkanDevice->dispatchTable.getEventStatus(used.pool.end) == VK_EVENT_RESET);
            used.pool.heaps.clear(); // already here, so that no other thread sees them in use
            pools.push_back(std::move(used.pool));
        }
        if (used.acquire != VK_NULL_HANDLE)
        {
            vulkanDevice->acquireFreeList.push_back(used.acquire);
        }
        queue->inUse.pop_front();
    }
    if (cutShort && !vulkanDevice->lost)
    {
        // As in reportFailure. Before the driver notices: one that knows of the loss doesn't wait.
        vulkanDevice->dispatchTable.deviceWaitIdle();
        if (vulkanDevice->tellsFaults)
        {
            haveDriverNotice(vulkanDevice, queue);
        }
        vulkanDevice->whereLost = whereLost(vulkanDevice, pools);
        vulkanDevice->lost = true;
    }
    return pools;
}

// For all queues, to use it again.
static void takeBackFinished(VulkanDevice* vulkanDevice)
{
    for (DeviceQueue& queue : vulkanDevice->queues)
    {
        std::vector<CommandPool> pools;
        {
            std::lock_guard lock(vulkanDevice->submitMutex);
            pools = takeFinished(vulkanDevice, &queue);
        }
        recycleCommandPools(vulkanDevice, &queue, std::move(pools));
    }
}

// Whether a command buffer uses the texture heap that the GPU isn't done with, or hasn't got yet;
// says so if one does. Other memory stays in its pool when it is freed, but a heap is gone then and
// the GPU crashes, which not every driver notices. A lost device does nothing any more.
static bool isHeapInUse(VulkanDevice* vulkanDevice, VkDeviceAddress address)
{
    takeBackFinished(vulkanDevice);
    std::string name;
    {
        std::shared_lock lock(vulkanDevice->allocationsMutex);
        const auto heap = vulkanDevice->liveDescriptors.find(address);
        if (vulkanDevice->lost || heap == vulkanDevice->liveDescriptors.end() || heap->second.use_count() == 1)
        {
            return false;
        }
        name = heap->second->name;
    }
    report("gpuFree does nothing: the GPU isn't done with a command buffer that uses the texture heap%s", name.empty() ? "" : (" \"" + name + "\"").c_str());
    return true;
}

struct Submission
{
    std::vector<VkCommandBuffer> commandBuffers;
    std::vector<VkSemaphoreSubmitInfo> waits;
    std::vector<VkSemaphoreSubmitInfo> signals;
    std::vector<CommandPool> pools;           // the command buffers', taken back when it is done
    std::vector<GpuTexture> newTextures;      // to set up first
    std::map<DeviceQueue*, uint64_t> setUpOn; // where other queues' progress is when they have set up the rest
    std::vector<VkSemaphore> acquires;        // of swapchain images it has to wait for
};

static std::vector<GpuTexture> takeNewTextures(VulkanDevice* vulkanDevice)
{
    std::lock_guard lock(vulkanDevice->newTexturesMutex);
    std::vector<GpuTexture> textures(vulkanDevice->newTextures.begin(), vulkanDevice->newTextures.end());
    vulkanDevice->newTextures.clear();
    return textures;
}

// The one place that submits, with submitMutex held. If it fails nothing was submitted,
// and what the library had to do is left for the next submission.
static VkResult submitToQueue(VulkanDevice* vulkanDevice, DeviceQueue* queue, Submission submission)
{
    VkResult result = VK_SUCCESS;
    CommandPool setUp;
    if (!submission.newTextures.empty())
    {
        result = beginCommandPool(vulkanDevice, queue, &setUp);
    }
    if (setUp.commandBuffer != VK_NULL_HANDLE)
    {
        // Moved to the layout they are used in, which holds for everything
        // submitted to this queue later too.
        std::vector<VkImageMemoryBarrier> barriers;
        barriers.reserve(submission.newTextures.size());
        for (GpuTexture texture : submission.newTextures)
        {
            barriers.push_back(layoutBarrier(texture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL));
            barriers.back().srcAccessMask = 0; // there is nothing in them to wait for
        }
        const VkCommandBuffer commandBuffer = setUp.commandBuffer;
        submission.pools.push_back(std::move(setUp));
        vulkanDevice->dispatchTable.cmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0,
            0, nullptr,
            0, nullptr,
            static_cast<uint32_t>(barriers.size()), barriers.data());
        result = vulkanDevice->dispatchTable.endCommandBuffer(commandBuffer);
        submission.commandBuffers.insert(submission.commandBuffers.begin(), commandBuffer);
    }

    for (VkSemaphore acquire : submission.acquires)
    {
        submission.waits.push_back(semaphoreSubmitInfo(acquire));
    }
    for (const auto& [other, at] : submission.setUpOn)
    {
        submission.waits.push_back(semaphoreSubmitInfo(other->progress, at));
    }
    const uint64_t progress = queue->submitted + 1;
    const VkSemaphoreSubmitInfo progressInfo = semaphoreSubmitInfo(queue->progress, progress);

    std::vector<VkCommandBufferSubmitInfo> commandBufferInfos;
    commandBufferInfos.reserve(submission.commandBuffers.size());
    for (VkCommandBuffer commandBuffer : submission.commandBuffers)
    {
        commandBufferInfos.push_back({ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = commandBuffer });
    }
    // Who waits for one of the submission's signals has to find the work done (takeFinished), so
    // `progress` comes before them. Vulkan orders the signals of two batches, but not those of one.
    VkSubmitInfo2 batches[2] = {};
    batches[0].sType = batches[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    batches[0].waitSemaphoreInfoCount = static_cast<uint32_t>(submission.waits.size());
    batches[0].pWaitSemaphoreInfos = submission.waits.data();
    batches[0].commandBufferInfoCount = static_cast<uint32_t>(commandBufferInfos.size());
    batches[0].pCommandBufferInfos = commandBufferInfos.data();
    batches[0].signalSemaphoreInfoCount = 1;
    batches[0].pSignalSemaphoreInfos = &progressInfo;
    batches[1].signalSemaphoreInfoCount = static_cast<uint32_t>(submission.signals.size());
    batches[1].pSignalSemaphoreInfos = submission.signals.data();
    if (result == VK_SUCCESS)
    {
        // Nothing is given to a lost device, which leaves what it had been given undefined.
        result = vulkanDevice->lost ? VK_ERROR_DEVICE_LOST : vulkanDevice->dispatchTable.queueSubmit2(queue->queue, submission.signals.empty() ? 1 : 2, batches, VK_NULL_HANDLE);
    }

    if (result != VK_SUCCESS)
    {
        {
            std::lock_guard lock(vulkanDevice->newTexturesMutex);
            vulkanDevice->newTextures.insert(submission.newTextures.begin(), submission.newTextures.end());
        }
        if (result == VK_ERROR_DEVICE_LOST)
        {
            // It may have started on them all the same: they are left alone.
            for (CommandPool& pool : submission.pools)
            {
                queue->inUse.push_back({ queue->submitted + 1, std::move(pool), VK_NULL_HANDLE });
            }
            return result;
        }
        recycleCommandPools(vulkanDevice, queue, std::move(submission.pools));
        return result;
    }

    queue->submitted = progress;
    for (GpuTexture texture : submission.newTextures)
    {
        texture->setUpOn = queue;
        texture->setUpAt.store(progress, std::memory_order_release);
        queue->setUp = progress;
    }
    for (const auto& [other, at] : submission.setUpOn)
    {
        queue->waitedForSetUp[other] = at;
    }
    for (CommandPool& pool : submission.pools)
    {
        queue->inUse.push_back({ progress, std::move(pool), VK_NULL_HANDLE });
    }
    for (VkSemaphore acquire : submission.acquires)
    {
        queue->inUse.push_back({ progress, {}, acquire });
        std::erase(vulkanDevice->acquires, acquire);
    }
    return VK_SUCCESS;
}

// Has the driver notice that it reset the GPU, as with VK_EXT_device_fault it only says why once it
// told us that the device is lost. RADV tells the next submission, so this makes one, of nothing.
static void haveDriverNotice(VulkanDevice* vulkanDevice, DeviceQueue* queue)
{
    CommandPool pool;
    VkResult result = beginCommandPool(vulkanDevice, queue, &pool);
    if (result == VK_SUCCESS)
    {
        vulkanDevice->dispatchTable.endCommandBuffer(pool.commandBuffer);
        Submission nothing;
        nothing.commandBuffers.push_back(pool.commandBuffer);
        nothing.pools.push_back(std::move(pool));
        result = submitToQueue(vulkanDevice, queue, std::move(nothing));
    }
    vulkanDevice->driverNoticed = result == VK_ERROR_DEVICE_LOST;
}

// Has the submission set up new textures, or wait until another queue has set up those
// that it uses. The graphics queue sets up all there are, as that holds for everything
// submitted to it later too. Another queue does so for textures it is told the names of,
// in copies. But a texture heap can have any: then the graphics queue sets them up first,
// so that it never has to wait for the other queues itself because of this.
static VkResult setUpTextures(VulkanDevice* vulkanDevice, DeviceQueue* queue, bool usesTextureHeap, const std::vector<GpuTexture>& textures, Submission* submission)
{
    DeviceQueue* graphics = vulkanDevice->queueOf[QUEUE_GRAPHICS];
    if (queue == graphics)
    {
        submission->newTextures = takeNewTextures(vulkanDevice);
    }
    else if (usesTextureHeap)
    {
        std::vector<GpuTexture> newTextures = takeNewTextures(vulkanDevice);
        if (!newTextures.empty())
        {
            const VkResult result = submitToQueue(vulkanDevice, graphics, { .newTextures = std::move(newTextures) });
            if (result != VK_SUCCESS)
            {
                return result;
            }
        }
        submission->setUpOn[graphics] = graphics->setUp;
    }
    for (GpuTexture texture : textures)
    {
        std::lock_guard lock(vulkanDevice->newTexturesMutex);
        if (vulkanDevice->newTextures.erase(texture) != 0)
        {
            submission->newTextures.push_back(texture);
        }
        else if (texture->setUpOn != nullptr && texture->setUpOn != queue)
        {
            uint64_t& at = submission->setUpOn[texture->setUpOn];
            at = std::max(at, texture->setUpAt.load(std::memory_order_acquire));
        }
    }
    std::erase_if(submission->setUpOn, [&](const auto& setUp)
                  { return setUp.second <= queue->waitedForSetUp[setUp.first]; }); // once is enough
    return VK_SUCCESS;
}

// Has the GPU write the next mark once all before it is done. Each has a place of its own: validation
// doesn't know that they are written in order.
static void mark(GpuCommandBuffer cb)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    CommandPool& pool = cb->pool;
    const size_t at = pool.steps.size() % Marks::COUNT;
    if (pool.steps.size() / Marks::COUNT == pool.marks.size())
    {
        pool.marks.emplace_back();
    }
    Marks& some = pool.marks[pool.steps.size() / Marks::COUNT];
    if (at == 0 && some.marks == nullptr)
    {
        // The CPU's memory: what is in the GPU's own can be gone after a crash.
        some.marks = static_cast<uint32_t*>(gpuMallocHidden(vulkanDevice, Marks::COUNT * sizeof(uint32_t), alignof(uint32_t), MEMORY_READBACK));
        const Allocation memory = vulkanDevice->findAllocation(some.marks);
        some.buffer = memory.buffer;
        some.offset = reinterpret_cast<uint8_t*>(some.marks) - static_cast<uint8_t*>(memory.ptr);
    }
    if (some.marks != nullptr)
    {
        if (at == 0)
        {
            std::fill_n(some.marks, Marks::COUNT, 0u); // those of the last use
        }
        vulkanDevice->dispatchTable.cmdWriteBufferMarker2AMD(
            cb->commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, some.buffer, some.offset + at * sizeof(uint32_t), 1);
    }
    cb->worked = false;
}

// Before what is recorded next belongs to another part.
static void endStep(GpuCommandBuffer cb)
{
    if (cb->worked)
    {
        cb->pool.steps.push_back({ cb->part, cb->targetSize.x != 0 });
        mark(cb);
    }
}

static void beginPart(GpuCommandBuffer cb, const char* name)
{
    CommandPool& pool = cb->pool;
    if (pool.partCount == 0)
    {
        mark(cb);
    }
    endStep(cb);
    if (pool.partCount == pool.parts.size())
    {
        pool.parts.emplace_back();
    }
    pool.parts[pool.partCount].name = name != nullptr ? name : "";
    pool.parts[pool.partCount].outer = cb->part;
    cb->part = pool.partCount++;
}

static void endPart(GpuCommandBuffer cb)
{
    if (cb->part != noPart)
    {
        endStep(cb);
        cb->part = cb->pool.parts[cb->part].outer;
    }
}

// What comes after the last command: gpuSignalAfter's events are reset, to be used again,
// gpuWriteTimestamp's times written where they go, and the event set that says the GPU got here.
static VkResult endRecording(GpuCommandBuffer cb)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    while (cb->part != noPart) // that the app didn't end, or does in the next command buffer
    {
        endPart(cb);
    }
    for (const auto& signal : cb->signals)
    {
        if (signal.event != VK_NULL_HANDLE)
        {
            vulkanDevice->dispatchTable.cmdResetEvent(cb->commandBuffer, signal.event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
    }
    for (uint32_t i = 0; i < cb->timestamps.size(); i++)
    {
        const VkDeviceAddress address = reinterpret_cast<VkDeviceAddress>(cb->timestamps[i]);
        const Allocation to = vulkanDevice->findAllocation(address);
        vulkanDevice->dispatchTable.cmdCopyQueryPoolResults(
            cb->commandBuffer, cb->pool.timestamps[i / timestampsPerPool], i % timestampsPerPool, 1,
            to.buffer, address - to.address, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    if (cb->kind != QUEUE_TRANSFER) // which has no events
    {
        CommandPool& pool = cb->pool;
        VkEventCreateInfo eventInfo = {};
        eventInfo.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        pool.setsEnd = pool.end != VK_NULL_HANDLE ? vulkanDevice->dispatchTable.resetEvent(pool.end) == VK_SUCCESS
                                                  : vulkanDevice->dispatchTable.createEvent(&eventInfo, nullptr, &pool.end) == VK_SUCCESS;
        if (pool.setsEnd)
        {
            vulkanDevice->dispatchTable.cmdSetEvent(cb->commandBuffer, pool.end, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
    }
    // Running out of memory while recording is only told here.
    return vulkanDevice->dispatchTable.endCommandBuffer(cb->commandBuffer);
}

RESULT gpuSubmit(GpuQueue gpuQueue, Span<GpuCommandBuffer> commandBuffers, GpuSemaphore semaphore, uint64_t value)
{
    NGAPI_PROFILE("gpu.submit");
    VulkanDevice* vulkanDevice = gpuQueue->device->vulkanDevice;
    DeviceQueue* queue = gpuQueue->queue;
    if (std::any_of(commandBuffers.begin(), commandBuffers.end(), [&](GpuCommandBuffer cb)
                    { return cb->kind != gpuQueue->kind; }))
    {
        for (auto cb : commandBuffers)
        {
            vulkanDevice->dispatchTable.endCommandBuffer(cb->commandBuffer);
            recycleCommandPools(vulkanDevice, cb->queue, { std::move(cb->pool) });
            delete cb;
        }
        report("work not submitted: a command buffer was started on another kind of queue");
        return RESULT_FAILURE;
    }

    VkResult result = VK_SUCCESS;
    bool usesTextureHeap = false;
    std::vector<GpuTexture> textures;
    Submission submission;
    for (auto cb : commandBuffers)
    {
        const VkResult ended = endRecording(cb);
        result = result == VK_SUCCESS ? ended : result;
        submission.commandBuffers.push_back(cb->commandBuffer);
        submission.pools.push_back(std::move(cb->pool));
        usesTextureHeap = usesTextureHeap || cb->usesTextureHeap;
        textures.insert(textures.end(), cb->textures.begin(), cb->textures.end());
        delete cb; // Frees the wrapper; the pool lives until the submission is done
    }
    submission.signals.push_back(semaphoreSubmitInfo(semaphore->semaphore, value));

    std::unique_lock lock(vulkanDevice->submitMutex);
    std::vector<CommandPool> finished = takeFinished(vulkanDevice, queue);
    if (result == VK_SUCCESS)
    {
        result = setUpTextures(vulkanDevice, queue, usesTextureHeap, textures, &submission);
    }
    if (result == VK_SUCCESS)
    {
        submission.waits = queue->waits;
        if (queue == vulkanDevice->queueOf[QUEUE_GRAPHICS])
        {
            submission.acquires = vulkanDevice->acquires; // whoever's submission it is
        }
        result = submitToQueue(vulkanDevice, queue, std::move(submission));
    }
    else
    {
        recycleCommandPools(vulkanDevice, queue, std::move(submission.pools));
    }
    if (result == VK_SUCCESS)
    {
        queue->waits.clear();
        semaphore->submitted = std::max(semaphore->submitted, value);
    }
    lock.unlock();
    recycleCommandPools(vulkanDevice, queue, std::move(finished));

    if (result == VK_SUCCESS)
    {
        return RESULT_SUCCESS;
    }
    reportFailure(vulkanDevice, "work not submitted", result);
    return RESULT_FAILURE;
}

GpuSemaphore gpuCreateSemaphore(GpuDevice device, uint64_t initValue)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    VkSemaphoreTypeCreateInfo semaphoreTypeInfo = {};
    semaphoreTypeInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    semaphoreTypeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    semaphoreTypeInfo.initialValue = initValue;

    VkSemaphoreCreateInfo semaphoreInfo = {};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphoreInfo.pNext = &semaphoreTypeInfo;

    VkSemaphore semaphore;
    const VkResult result = vulkanDevice->dispatchTable.createSemaphore(&semaphoreInfo, nullptr, &semaphore);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a semaphore", result);
        return nullptr;
    }

    return new GpuSemaphore_T{ semaphore, device, initValue };
}

RESULT gpuWaitSemaphore(GpuSemaphore sema, uint64_t value, uint64_t timeout)
{
    NGAPI_PROFILE("gpu.wait");
    VulkanDevice* vulkanDevice = sema->device->vulkanDevice;
    VkSemaphoreWaitInfo waitInfo = {};
    waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    waitInfo.semaphoreCount = 1;
    waitInfo.pSemaphores = &sema->semaphore;
    waitInfo.pValues = &value;

    // A lost device gets nothing to do, so there may be nothing that ever gets the semaphore there.
    const VkResult result = vulkanDevice->lost ? VK_ERROR_DEVICE_LOST : vulkanDevice->dispatchTable.waitSemaphores(&waitInfo, timeout);
    if (result != VK_SUCCESS)
    {
        if (result != VK_TIMEOUT)
        {
            reportFailure(vulkanDevice, "not waited", result);
        }
        return RESULT_FAILURE;
    }

    takeBackFinished(vulkanDevice); // as something is done
    if (vulkanDevice->lost)
    {
        reportFailure(vulkanDevice, "not waited", VK_ERROR_DEVICE_LOST); // so what it waited for isn't there
        return RESULT_FAILURE;
    }
    return RESULT_SUCCESS;
}

RESULT gpuWaitSemaphore(GpuQueue queue, GpuSemaphore sema, uint64_t value)
{
    std::lock_guard lock(sema->device->vulkanDevice->submitMutex);
    // Waiting for what is still to be submitted would work between two queues, but where
    // both are the same one it would never end.
    if (sema->submitted < value)
    {
        report("the queue doesn't wait: nothing submitted so far gets the semaphore to %llu, only to %llu",
               static_cast<unsigned long long>(value), static_cast<unsigned long long>(sema->submitted));
        return RESULT_FAILURE;
    }
    queue->queue->waits.push_back(semaphoreSubmitInfo(sema->semaphore, value));
    return RESULT_SUCCESS;
}

void gpuDestroySemaphore(GpuSemaphore sema)
{
    VulkanDevice* vulkanDevice = sema->device->vulkanDevice;
    {
        std::lock_guard lock(vulkanDevice->submitMutex);
        for (DeviceQueue& queue : vulkanDevice->queues)
        {
            // Of a queue that nothing was submitted to since.
            std::erase_if(queue.waits, [&](const VkSemaphoreSubmitInfo& wait)
                          { return wait.semaphore == sema->semaphore; });
        }
    }
    vulkanDevice->dispatchTable.destroySemaphore(sema->semaphore, nullptr);
    delete sema;
}

// Before every command that uses memory. With NGAPI_FULL_BARRIERS it then waits for all that came
// before it on the queue, to find out whether the app lacks a barrier: validation only sees some
// of those (docs/synchronization.md). Not draws, as a render pass can't have such barriers.
static void beforeWork(GpuCommandBuffer cb)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    cb->worked = true;
    if (!vulkanDevice->fullBarriers || cb->targetSize.x != 0)
    {
        return;
    }
    VkMemoryBarrier2 barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependencyInfo = {};
    dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependencyInfo.memoryBarrierCount = 1;
    dependencyInfo.pMemoryBarriers = &barrier;
    vulkanDevice->dispatchTable.cmdPipelineBarrier2(cb->commandBuffer, &dependencyInfo);
}

void gpuMemCpy(GpuCommandBuffer cb, void* destGpu, void* srcGpu, uint64_t size)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    Allocation src = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(srcGpu));
    Allocation dst = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(destGpu));

    VkBufferCopy copyRegion = {};
    copyRegion.srcOffset = reinterpret_cast<VkDeviceAddress>(srcGpu) - src.address;
    copyRegion.dstOffset = reinterpret_cast<VkDeviceAddress>(destGpu) - dst.address;
    copyRegion.size = size;

    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdCopyBuffer(cb->commandBuffer, src.buffer, dst.buffer, 1, &copyRegion);
}

// The Vulkan copy between a texture's region and memory at `bufferOffset` in its
// buffer; false, having said why, if there is none.
static bool textureCopy(GpuTexture texture, GpuTextureRegion region, GpuTextureLayout layout, VkDeviceSize bufferOffset, VkBufferImageCopy* copy)
{
    const GpuTextureDesc& desc = texture->desc;
    const FormatInfo& format = formatInfo(desc.format);
    if (!completeRegion(desc, &region))
    {
        const uint3 size = gpuMipDimensions(desc.dimensions, region.mip);
        report("texture not copied: the region isn't inside the texture (mip %u of %u is %u x %u x %u, in %u layers)",
               region.mip, desc.mipCount, size.x, size.y, size.z, desc.layerCount);
        return false;
    }

    // Vulkan has the pitches in texels and rows.
    const uint32_t row = blockCount(region.size.x, format) * format.blockBytes;
    const uint32_t rowPitch = layout.rowPitch != 0 ? layout.rowPitch : row;
    const uint32_t slice = blockCount(region.size.y, format) * rowPitch;
    const uint32_t slicePitch = layout.slicePitch != 0 ? layout.slicePitch : slice;
    if (rowPitch < row || rowPitch % format.blockBytes != 0 || slicePitch < slice || slicePitch % rowPitch != 0)
    {
        report("texture not copied: with this region and format, rowPitch must be a multiple of %u bytes, at least %u, and slicePitch a multiple of rowPitch, at least %u",
               format.blockBytes, row, slice);
        return false;
    }

    *copy = {};
    copy->bufferOffset = bufferOffset;
    copy->bufferRowLength = rowPitch / format.blockBytes * format.blockSize;
    copy->bufferImageHeight = slicePitch / rowPitch * format.blockSize;
    copy->imageSubresource = { formatAspect(desc.format), region.mip, region.baseLayer, region.layerCount };
    copy->imageOffset = { static_cast<int32_t>(region.offset.x), static_cast<int32_t>(region.offset.y), static_cast<int32_t>(region.offset.z) };
    copy->imageExtent = { region.size.x, region.size.y, region.size.z };
    return true;
}

// Before commands that use a texture they are told the name of.
static void useTexture(GpuCommandBuffer cb, GpuTexture texture)
{
    transitionImageLayout(cb->device->vulkanDevice, cb->commandBuffer, texture, VK_IMAGE_LAYOUT_GENERAL);
    cb->textures.push_back(texture);
}

// Whether the command buffer's queue can copy the texture; says so if not.
static bool copiesOn(GpuCommandBuffer cb, GpuTexture texture, void* ptrGpu)
{
    if (cb->kind == QUEUE_GRAPHICS)
    {
        return true;
    }
    if (texture->swapchain || imageAspects(texture->desc.format) != VK_IMAGE_ASPECT_COLOR_BIT)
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

void gpuCopyToTexture(GpuCommandBuffer cb, void* srcGpu, GpuTexture texture, GpuTextureRegion region, GpuTextureLayout layout)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    Allocation src = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(srcGpu));
    VkBufferImageCopy copy;
    if (textureCopy(texture, region, layout, reinterpret_cast<VkDeviceAddress>(srcGpu) - src.address, &copy) && copiesOn(cb, texture, srcGpu))
    {
        useTexture(cb, texture);
        beforeWork(cb);
        vulkanDevice->dispatchTable.cmdCopyBufferToImage(cb->commandBuffer, src.buffer, texture->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    }
}

void gpuCopyFromTexture(GpuCommandBuffer cb, void* destGpu, GpuTexture texture, GpuTextureRegion region, GpuTextureLayout layout)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    Allocation dst = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(destGpu));
    VkBufferImageCopy copy;
    if (textureCopy(texture, region, layout, reinterpret_cast<VkDeviceAddress>(destGpu) - dst.address, &copy) && copiesOn(cb, texture, destGpu))
    {
        useTexture(cb, texture);
        std::vector<VkBufferImageCopy> copies(1, copy);
        if (texture->desc.type == TEXTURE_1D_ARRAY && copy.bufferImageHeight > 1)
        {
            // Layer by layer: RADV (Mesa 26.2) leaves out the padding between them.
            const FormatInfo& format = formatInfo(texture->desc.format);
            const VkDeviceSize slicePitch = VkDeviceSize(copy.bufferRowLength / format.blockSize) * (copy.bufferImageHeight / format.blockSize) * format.blockBytes;
            copies.assign(copy.imageSubresource.layerCount, copy);
            for (uint32_t layer = 0; layer < copies.size(); layer++)
            {
                copies[layer].bufferOffset += layer * slicePitch;
                copies[layer].imageSubresource.baseArrayLayer += layer;
                copies[layer].imageSubresource.layerCount = 1;
            }
        }
        beforeWork(cb);
        vulkanDevice->dispatchTable.cmdCopyImageToBuffer(cb->commandBuffer, texture->image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer, static_cast<uint32_t>(copies.size()), copies.data());
    }
}

void gpuBlitTexture(GpuCommandBuffer cb, GpuTexture destTexture, GpuTexture srcTexture, GpuTextureRegion destRegion, GpuTextureRegion srcRegion, FILTER filter)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuBlitTexture"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    const VkFormatFeatureFlags2 srcFeatures = vulkanDevice->formatFeatures[formatInfo(srcTexture->desc.format).format];
    const VkFormatFeatureFlags2 destFeatures = vulkanDevice->formatFeatures[formatInfo(destTexture->desc.format).format];
    if (!(srcFeatures & VK_FORMAT_FEATURE_2_BLIT_SRC_BIT) || !(destFeatures & VK_FORMAT_FEATURE_2_BLIT_DST_BIT))
    {
        report("texture not blitted: the device can't blit from %s to %s", formatInfo(srcTexture->desc.format).name, formatInfo(destTexture->desc.format).name);
        return;
    }

    if (srcTexture->desc.format != destTexture->desc.format &&
        (imageAspects(srcTexture->desc.format) | imageAspects(destTexture->desc.format)) != VK_IMAGE_ASPECT_COLOR_BIT)
    {
        report("texture not blitted: depth can only be blitted to the same format, not from %s to %s", formatInfo(srcTexture->desc.format).name, formatInfo(destTexture->desc.format).name);
        return;
    }

    // Left out, the layers are as many as both have.
    const bool matchLayers = srcRegion.layerCount == ALL_LAYERS || destRegion.layerCount == ALL_LAYERS;
    if (!completeRegion(srcTexture->desc, &srcRegion) || !completeRegion(destTexture->desc, &destRegion))
    {
        report("texture not blitted: a region isn't inside its texture");
        return;
    }
    if (matchLayers)
    {
        srcRegion.layerCount = destRegion.layerCount = std::min(srcRegion.layerCount, destRegion.layerCount);
    }

    const auto corners = [](const GpuTextureRegion& region, VkOffset3D* offsets)
    {
        offsets[0] = { static_cast<int32_t>(region.offset.x), static_cast<int32_t>(region.offset.y), static_cast<int32_t>(region.offset.z) };
        offsets[1] = { static_cast<int32_t>(region.offset.x + region.size.x), static_cast<int32_t>(region.offset.y + region.size.y), static_cast<int32_t>(region.offset.z + region.size.z) };
    };
    VkImageBlit blit = {};
    blit.srcSubresource = { formatAspect(srcTexture->desc.format), srcRegion.mip, srcRegion.baseLayer, srcRegion.layerCount };
    blit.dstSubresource = { formatAspect(destTexture->desc.format), destRegion.mip, destRegion.baseLayer, destRegion.layerCount };
    corners(srcRegion, blit.srcOffsets);
    corners(destRegion, blit.dstOffsets);

    const bool linear = filter == FILTER_LINEAR && (srcFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                        formatAspect(srcTexture->desc.format) == VK_IMAGE_ASPECT_COLOR_BIT;
    useTexture(cb, srcTexture);
    useTexture(cb, destTexture);
    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdBlitImage(
        cb->commandBuffer,
        srcTexture->image,
        VK_IMAGE_LAYOUT_GENERAL,
        destTexture->image,
        VK_IMAGE_LAYOUT_GENERAL,
        1,
        &blit,
        linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
}

// Every stage that can read descriptors or acceleration structures.
static constexpr VkPipelineStageFlags2 allShaderStages =
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

// The stages a kind of queue has.
static VkPipelineStageFlags2 stagesOf(QUEUE kind)
{
    switch (kind)
    {
    case QUEUE_COMPUTE:
        return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
               VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    case QUEUE_TRANSFER:
        return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    default:
        return ~VkPipelineStageFlags2(0);
    }
}

void gpuSetActiveTextureHeapPtr(GpuCommandBuffer cb, void* ptrGpu)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuSetActiveTextureHeapPtr"))
    {
        return;
    }
    GpuDevice device = cb->device;
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    auto alloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(ptrGpu));
    // Where the heap is bound as it is, the GPU would hang otherwise, or read something
    // else, and nothing would say why. Also checked where it isn't, so that what works on
    // one GPU does on others.
    const VkDeviceSize alignment = vulkanDevice->descriptorBufferProperties.descriptorBufferOffsetAlignment;
    if (!(alloc.usage & VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT))
    {
        report("gpuSetActiveTextureHeapPtr does nothing: that isn't a device address in MEMORY_DESCRIPTOR");
        return;
    }
    if (reinterpret_cast<VkDeviceAddress>(ptrGpu) % alignment != 0)
    {
        report("gpuSetActiveTextureHeapPtr does nothing: the heap has to start at a multiple of %llu bytes", static_cast<unsigned long long>(alignment));
        return;
    }
    // Of the device's queue: draws on it may be using the patched heaps too, also
    // where this is a compute queue to the app.
    const bool draws = cb->queue == vulkanDevice->queueOf[QUEUE_GRAPHICS];
    const VkPipelineStageFlags2 shaderStages = draws ? allShaderStages : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    cb->usesTextureHeap = true;
    {
        std::shared_lock lock(vulkanDevice->allocationsMutex);
        const auto heap = vulkanDevice->liveDescriptors.find(alloc.address);
        if (heap != vulkanDevice->liveDescriptors.end() && std::find(cb->pool.heaps.begin(), cb->pool.heaps.end(), heap->second) == cb->pool.heaps.end())
        {
            cb->pool.heaps.push_back(heap->second);
        }
    }

    VkDeviceAddress address = reinterpret_cast<VkDeviceAddress>(ptrGpu);
    VkDeviceAddress rwAddress = address;

    if (vulkanDevice->descriptorsNeedPatching())
    {
        beforeWork(cb); // the GPU may have written the heap

        // Copy the user's 32-byte heap entries into device-sized descriptors
        // in the patched heaps, which are then bound instead of ptrGpu.
        //
        // The parameters travel as push constants, recorded into this command
        // buffer: a host-visible parameter block written here, at record time,
        // would be read at execution time, after a later heap bind in the same
        // submission had overwritten it with its own heap.
        auto patchedDescriptorDataGpu = gpuHostToDevicePointer(device, cb->queue->patchedDescriptors);
        auto rwPatchedDescriptorDataGpu = gpuHostToDevicePointer(device, cb->queue->rwPatchedDescriptors);

        PatchDescriptorsData patchData = {};
        patchData.numDescriptors = static_cast<uint32_t>(std::min<VkDeviceSize>((alloc.size - (address - alloc.address)) / sizeof(GpuTextureDescriptor), vulkanDevice->descriptorCount));
        patchData.descriptorSize = vulkanDevice->descriptorBufferProperties.sampledImageDescriptorSize;
        patchData.rwDescriptorSize = vulkanDevice->descriptorBufferProperties.storageImageDescriptorSize;
        patchData.descriptors = static_cast<Descriptor*>(ptrGpu);
        patchData.srcDescriptors = static_cast<uint8_t*>(gpuHostToDevicePointer(device, vulkanDevice->descriptorDataCpu));
        patchData.rwSrcDescriptors = static_cast<uint8_t*>(gpuHostToDevicePointer(device, vulkanDevice->rwDescriptorDataCpu));
        patchData.dstDescriptors = static_cast<uint8_t*>(patchedDescriptorDataGpu);
        patchData.rwDstDescriptors = static_cast<uint8_t*>(rwPatchedDescriptorDataGpu);

        // The patched heaps are shared by every heap bind on this queue: let
        // shader reads of their previous contents -- earlier in this command
        // buffer or in earlier submissions to the queue -- finish before
        // overwriting them.
        VkMemoryBarrier2 barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask = shaderStages;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkDependencyInfo dependencyInfo = {};
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependencyInfo.memoryBarrierCount = 1;
        dependencyInfo.pMemoryBarriers = &barrier;
        vulkanDevice->dispatchTable.cmdPipelineBarrier2(cb->commandBuffer, &dependencyInfo);

        const VkPipelineLayout computeLayout = vulkanDevice->layout[VK_PIPELINE_BIND_POINT_COMPUTE];
        vulkanDevice->dispatchTable.cmdBindPipeline(cb->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, vulkanDevice->patchDescriptorsPipeline->pipeline);
        vulkanDevice->dispatchTable.cmdPushConstants(cb->commandBuffer, computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(patchData), &patchData);

        vulkanDevice->dispatchTable.cmdDispatch(cb->commandBuffer, (patchData.numDescriptors + 15) / 16, 1, 1);

        // Make the patched descriptors visible to every shader stage that
        // reads them (not just compute: draws read them too).
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        barrier.dstStageMask = shaderStages;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
        vulkanDevice->dispatchTable.cmdPipelineBarrier2(cb->commandBuffer, &dependencyInfo);

        // Restore the compute pipeline the patch displaced.
        if (cb->computePipeline != nullptr)
        {
            vulkanDevice->dispatchTable.cmdBindPipeline(cb->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, cb->computePipeline->pipeline);
        }

        // Use patched descriptors instead of the ptrGpu
        address = reinterpret_cast<VkDeviceAddress>(patchedDescriptorDataGpu);
        rwAddress = reinterpret_cast<VkDeviceAddress>(rwPatchedDescriptorDataGpu);
    }

    VkDescriptorBufferBindingInfoEXT bufferBindingInfo[3] = {};
    bufferBindingInfo[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    bufferBindingInfo[0].address = address;
    bufferBindingInfo[0].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;

    bufferBindingInfo[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    bufferBindingInfo[1].address = rwAddress;
    bufferBindingInfo[1].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;

    bufferBindingInfo[2].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    bufferBindingInfo[2].address = vulkanDevice->samplerDescriptors.address;
    bufferBindingInfo[2].usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;

    vulkanDevice->dispatchTable.cmdBindDescriptorBuffersEXT(
        cb->commandBuffer,
        3,
        bufferBindingInfo);

    uint32_t indices[3] = { 0, 1, 2 }; // read, read/write, sampler
    VkDeviceSize offsets[3] = { 0, 0, 0 };

    // Both bind points, so the heap stays bound across graphics and compute
    // work and does not depend on (or need) a pipeline being bound first.
    for (VkPipelineBindPoint bindPoint : { VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE })
    {
        if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS && cb->kind != QUEUE_GRAPHICS)
        {
            continue;
        }
        vulkanDevice->dispatchTable.cmdSetDescriptorBufferOffsetsEXT(
            cb->commandBuffer,
            bindPoint,
            vulkanDevice->layout[bindPoint],
            0,
            3,
            indices,
            offsets);
    }
}

static VkAccessFlags2 stageWriteAccess(STAGE stage)
{
    switch (stage)
    {
    case STAGE_TRANSFER:
        return VK_ACCESS_2_TRANSFER_WRITE_BIT;
    case STAGE_COMPUTE:
    case STAGE_PIXEL_SHADER:
    case STAGE_VERTEX_SHADER:
    case STAGE_TASK_SHADER:
    case STAGE_MESH_SHADER:
        return VK_ACCESS_2_SHADER_WRITE_BIT;
    case STAGE_RASTER_COLOR_OUT:
        // Includes the fragment-test stages (see gpuStageToVkStage), so
        // depth writes are flushed along with color.
        return VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    case STAGE_ACCELERATION_STRUCTURE_BUILD:
        return VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    default:
        return VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
}

static VkAccessFlags2 stageReadWriteAccess(STAGE stage)
{
    switch (stage)
    {
    case STAGE_TRANSFER:
        return VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    case STAGE_COMPUTE:
    case STAGE_PIXEL_SHADER:
    case STAGE_VERTEX_SHADER:
    case STAGE_TASK_SHADER:
    case STAGE_MESH_SHADER:
        return VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
               VK_ACCESS_2_UNIFORM_READ_BIT;
    case STAGE_RASTER_COLOR_OUT:
        return VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    case STAGE_ACCELERATION_STRUCTURE_BUILD:
        // SHADER_READ: the build's geometry/instance inputs.
        return VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
               VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
               VK_ACCESS_2_SHADER_READ_BIT;
    default:
        return VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
}

static constexpr Accesses everythingWritten = { VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT };

// What a barrier waits for (`before`) or holds up. Everything, having said so, if the
// command buffer's queue has no such stage.
static Accesses stageAccesses(GpuCommandBuffer cb, STAGE stage, bool before, const char* function)
{
    const VkPipelineStageFlags2 stages = gpuStageToVkStage(stage);
    if (!(stages & stagesOf(cb->kind)))
    {
        report("%s: a %s queue has no such stage. To wait for another queue, use gpuWaitSemaphore", function, cb->kind == QUEUE_COMPUTE ? "compute" : "transfer");
        return { VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT };
    }
    return { stages, before ? stageWriteAccess(stage) : stageReadWriteAccess(stage) };
}

// The part of a barrier that is up to what comes after it, and `before`; for all of
// `events` if there are any, which then have to be of the stages in `before`.
static void recordBarrier(GpuCommandBuffer cb, const Accesses& before, const Accesses& after, HAZARD_FLAGS hazards, const std::vector<VkEvent>& events = {})
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    // One VkMemoryBarrier2 for the stage-to-stage dependency plus one per
    // hazard flag. Each carries its own stage masks, so every access type is
    // paired with a stage that performs it: a hazard's consumer is often not
    // `after` itself (indirect arguments are read in DRAW_INDIRECT, depth in
    // the fragment-test stages), and pairing its access with `after`'s stages
    // produces an invalid barrier (VUID-*-dstAccessMask-*) that orders nothing.
    // A fixed array keeps this hot, per-thread recording path free of heap
    // traffic (a per-call std::vector here was a malloc-lock convoy under
    // parallel recording).
    VkMemoryBarrier2 memoryBarriers[5];
    uint32_t memoryBarrierCount = 0;

    // A hazard in stages that the queue doesn't have can't happen there.
    auto addBarrier = [&](VkAccessFlags2 srcAccessMask, VkPipelineStageFlags2 dstStageMask, VkAccessFlags2 dstAccessMask)
    {
        dstStageMask &= stagesOf(cb->kind);
        if (dstStageMask == 0)
        {
            return;
        }
        VkMemoryBarrier2 memoryBarrier = {};
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        memoryBarrier.srcStageMask = before.stages;
        memoryBarrier.srcAccessMask = srcAccessMask;
        memoryBarrier.dstStageMask = dstStageMask;
        memoryBarrier.dstAccessMask = dstAccessMask;
        memoryBarriers[memoryBarrierCount++] = memoryBarrier;
    };

    addBarrier(before.access, after.stages, after.access);

    if (hazards & HAZARD_DRAW_ARGUMENTS)
    {
        addBarrier(before.access, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }

    if (hazards & HAZARD_DESCRIPTORS)
    {
        addBarrier(VK_ACCESS_2_MEMORY_WRITE_BIT,
                   allShaderStages, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT);
    }

    if (hazards & HAZARD_DEPTH_STENCIL)
    {
        addBarrier(before.access,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    }

    if (hazards & HAZARD_ACCELERATION_STRUCTURE)
    {
        addBarrier(before.access,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | allShaderStages,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    }

    if (events.empty())
    {
        VkDependencyInfo dependencyInfo = {};
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependencyInfo.memoryBarrierCount = memoryBarrierCount;
        dependencyInfo.pMemoryBarriers = memoryBarriers;
        vulkanDevice->dispatchTable.cmdPipelineBarrier2(cb->commandBuffer, &dependencyInfo);
        return;
    }

    // vkCmdWaitEvents2 has to be given the same barriers as the vkCmdSetEvent2 before
    // it, when it isn't known yet who will wait. The first version takes them only
    // here. Its flags are the same ones, without those that came later.
    VkMemoryBarrier barriers[std::size(memoryBarriers)];
    VkPipelineStageFlags dstStages = 0;
    const auto olderAccess = [](VkAccessFlags2 access) -> VkAccessFlags
    {
        return static_cast<VkAccessFlags>(access) | (access >> 32 != 0 ? VK_ACCESS_MEMORY_READ_BIT : 0);
    };
    for (uint32_t i = 0; i < memoryBarrierCount; i++)
    {
        barriers[i] = {};
        barriers[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barriers[i].srcAccessMask = olderAccess(memoryBarriers[i].srcAccessMask);
        barriers[i].dstAccessMask = olderAccess(memoryBarriers[i].dstAccessMask);
        dstStages |= static_cast<VkPipelineStageFlags>(memoryBarriers[i].dstStageMask);
    }
    vulkanDevice->dispatchTable.cmdWaitEvents(
        cb->commandBuffer,
        static_cast<uint32_t>(events.size()), events.data(),
        static_cast<VkPipelineStageFlags>(before.stages), dstStages,
        memoryBarrierCount, barriers,
        0, nullptr,
        0, nullptr);
}

void gpuBarrier(GpuCommandBuffer cb, STAGE before, STAGE after, HAZARD_FLAGS hazards)
{
    recordBarrier(cb, stageAccesses(cb, before, true, "gpuBarrier"), stageAccesses(cb, after, false, "gpuBarrier"), hazards);
}

// Vulkan can set and wait for events, but not wait for a number in memory. So a signal
// sets an event of its own, and a wait looks up which of them make its condition true.
// Nothing is written to ptrGpu, which only tells signals apart.
void gpuSignalAfter(GpuCommandBuffer cb, STAGE before, void* ptrGpu, uint64_t value, SIGNAL signal)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    const Accesses accesses = stageAccesses(cb, before, true, "gpuSignalAfter");
    VkEvent event = VK_NULL_HANDLE;
    if (cb->kind != QUEUE_TRANSFER) // which has no events
    {
        const size_t used = std::count_if(cb->signals.begin(), cb->signals.end(), [](const auto& other)
                                          { return other.event != VK_NULL_HANDLE; });
        if (used < cb->pool.events.size())
        {
            event = cb->pool.events[used];
        }
        else
        {
            VkEventCreateInfo eventInfo = {};
            eventInfo.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
            if (vulkanDevice->dispatchTable.createEvent(&eventInfo, nullptr, &event) == VK_SUCCESS)
            {
                cb->pool.events.push_back(event);
            }
        }
    }
    if (event != VK_NULL_HANDLE)
    {
        vulkanDevice->dispatchTable.cmdSetEvent(cb->commandBuffer, event, static_cast<VkPipelineStageFlags>(accesses.stages));
    }
    cb->signals.push_back({ event, accesses, ptrGpu, value, signal });
}

void gpuWaitBefore(GpuCommandBuffer cb, STAGE after, void* ptrGpu, uint64_t value, OP op, HAZARD_FLAGS hazards, uint64_t mask)
{
    const Accesses accesses = stageAccesses(cb, after, false, "gpuWaitBefore");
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
    Accesses before;
    std::vector<VkEvent> events;
    uint64_t memory = 0;
    for (const auto& signal : cb->signals)
    {
        if (signal.ptrGpu != ptrGpu)
        {
            continue;
        }
        if (signal.signal != SIGNAL_ATOMIC_OR)
        {
            before = {};
            events.clear();
        }
        if (signal.signal != SIGNAL_ATOMIC_OR || (signal.value & mask) != 0)
        {
            before.stages |= signal.before.stages;
            before.access |= signal.before.access;
            events.push_back(signal.event);
        }
        switch (signal.signal)
        {
        case SIGNAL_ATOMIC_OR:
            memory |= signal.value;
            break;
        case SIGNAL_ATOMIC_MAX:
            memory = std::max(memory, signal.value);
            break;
        default:
            memory = signal.value;
            break;
        }
        if (holds(memory))
        {
            if (std::find(events.begin(), events.end(), VK_NULL_HANDLE) != events.end())
            {
                break;
            }
            recordBarrier(cb, before, accesses, hazards, events);
            return;
        }
    }
    // The signal is in a command buffer that was submitted before this one, and a barrier
    // after everything until now includes it.
    recordBarrier(cb, everythingWritten, accesses, hazards);
}

void gpuWriteTimestamp(GpuCommandBuffer cb, void* ptrGpu)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuWriteTimestamp"))
    {
        return;
    }
    if (cb->targetSize.x != 0)
    {
        report("gpuWriteTimestamp does nothing inside a render pass");
        return;
    }
    if (!cb->queue->timestamps)
    {
        report("gpuWriteTimestamp does nothing: the device can't tell the time on this queue");
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    const uint32_t pool = static_cast<uint32_t>(cb->timestamps.size()) / timestampsPerPool;
    const uint32_t query = static_cast<uint32_t>(cb->timestamps.size()) % timestampsPerPool;
    if (pool == cb->pool.timestamps.size())
    {
        VkQueryPoolCreateInfo poolInfo = {};
        poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        poolInfo.queryCount = timestampsPerPool;
        VkQueryPool created = VK_NULL_HANDLE;
        if (vulkanDevice->dispatchTable.createQueryPool(&poolInfo, nullptr, &created) != VK_SUCCESS)
        {
            report("gpuWriteTimestamp does nothing: the driver is out of memory");
            return;
        }
        cb->pool.timestamps.push_back(created);
    }
    if (query == 0)
    {
        vulkanDevice->dispatchTable.cmdResetQueryPool(cb->commandBuffer, cb->pool.timestamps[pool], 0, timestampsPerPool);
    }
    vulkanDevice->dispatchTable.cmdWriteTimestamp2(cb->commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cb->pool.timestamps[pool], query);
    cb->timestamps.push_back(ptrGpu); // see endRecording
}

void gpuBeginMarker(GpuCommandBuffer cb, const char* name, float3 color)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    if (vulkanDevice->marksParts)
    {
        beginPart(cb, name);
    }
    if (vulkanDevice->cmdBeginDebugUtilsLabel == nullptr)
    {
        return;
    }

    VkDebugUtilsLabelEXT label = {};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    label.color[0] = color.x;
    label.color[1] = color.y;
    label.color[2] = color.z;
    label.color[3] = 1.f;

    vulkanDevice->cmdBeginDebugUtilsLabel(cb->commandBuffer, &label);
}

void gpuEndMarker(GpuCommandBuffer cb)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    endPart(cb);
    if (vulkanDevice->cmdEndDebugUtilsLabel == nullptr)
    {
        return;
    }

    vulkanDevice->cmdEndDebugUtilsLabel(cb->commandBuffer);
}

void gpuInsertMarker(GpuCommandBuffer cb, const char* name, float3 color)
{
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    if (vulkanDevice->cmdInsertDebugUtilsLabel == nullptr)
    {
        return;
    }

    VkDebugUtilsLabelEXT label = {};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    label.color[0] = color.x;
    label.color[1] = color.y;
    label.color[2] = color.z;
    label.color[3] = 1.f;

    vulkanDevice->cmdInsertDebugUtilsLabel(cb->commandBuffer, &label);
}

// Gives the bound pipeline gpuSetBlendState's blending, if it has none of its own.
static void setBlend(GpuCommandBuffer cb)
{
    if (cb->currentPipeline == nullptr || cb->currentPipeline->blendTargets.empty())
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    const std::vector<ColorTarget>& targets = cb->currentPipeline->blendTargets;
    VkBool32 enable[maxColorTargets];
    VkColorBlendEquationEXT equation[maxColorTargets];
    VkColorComponentFlags writeMask[maxColorTargets];
    for (size_t i = 0; i < targets.size(); i++)
    {
        const VkPipelineColorBlendAttachmentState blend = blendAttachment(vulkanDevice, targets[i], cb->blend ? &*cb->blend : nullptr);
        enable[i] = blend.blendEnable;
        equation[i] = { blend.srcColorBlendFactor, blend.dstColorBlendFactor, blend.colorBlendOp,
                        blend.srcAlphaBlendFactor, blend.dstAlphaBlendFactor, blend.alphaBlendOp };
        writeMask[i] = blend.colorWriteMask;
    }
    const uint32_t count = static_cast<uint32_t>(targets.size());
    vulkanDevice->dispatchTable.cmdSetColorBlendEnableEXT(cb->commandBuffer, 0, count, enable);
    vulkanDevice->dispatchTable.cmdSetColorBlendEquationEXT(cb->commandBuffer, 0, count, equation);
    vulkanDevice->dispatchTable.cmdSetColorWriteMaskEXT(cb->commandBuffer, 0, count, writeMask);
}

void gpuSetPipeline(GpuCommandBuffer cb, GpuPipeline pipeline)
{
    if (!runsOn(cb, pipeline->bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE ? QUEUE_COMPUTE : QUEUE_GRAPHICS, "gpuSetPipeline"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    vulkanDevice->dispatchTable.cmdBindPipeline(
        cb->commandBuffer,
        pipeline->bindPoint,
        pipeline->pipeline);

    cb->currentPipeline = pipeline;
    if (pipeline->bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
    {
        cb->computePipeline = pipeline;
    }
    setBlend(cb); // a pipeline with blending of its own may have been bound since it was last set
}

void gpuSetDepthStencilState(GpuCommandBuffer cb, GpuDepthStencilState state)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetDepthStencilState"))
    {
        return;
    }
    setDepthStencil(cb, state != nullptr ? state->desc : GpuDepthStencilDesc{});
}

void gpuSetBlendState(GpuCommandBuffer cb, GpuBlendState state)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetBlendState"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    if (state != nullptr && !vulkanDevice->dynamicBlend && !vulkanDevice->reportedNoDynamicBlend.exchange(true))
    {
        report("gpuSetBlendState does nothing: the device has no VK_EXT_extended_dynamic_state3. Use GpuRasterDesc::blendState");
    }
    cb->blend = state != nullptr ? std::optional(state->desc) : std::nullopt;
    setBlend(cb);
}

void gpuDispatch(GpuCommandBuffer cb, void* dataGpu, uint3 gridDimensions)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuDispatch"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress address = reinterpret_cast<VkDeviceAddress>(dataGpu);
    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(VkDeviceAddress),
        &address);

    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdDispatch(
        cb->commandBuffer,
        gridDimensions.x,
        gridDimensions.y,
        gridDimensions.z);
}

void gpuDispatchIndirect(GpuCommandBuffer cb, void* dataGpu, void* gridDimensionsGpu)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuDispatchIndirect"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress address = reinterpret_cast<VkDeviceAddress>(dataGpu);
    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(VkDeviceAddress),
        &address);

    Allocation grid = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(gridDimensionsGpu));

    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdDispatchIndirect(
        cb->commandBuffer,
        grid.buffer,
        reinterpret_cast<VkDeviceAddress>(gridDimensionsGpu) - grid.address);
}

// The view a render pass draws to; null, having said why, if it can't.
static VkImageView attachmentView(const GpuTextureSlice& slice, USAGE_FLAGS usage)
{
    GpuTexture texture = slice.texture;
    VulkanDevice* vulkanDevice = texture->device->vulkanDevice;
    const GpuTextureDesc& desc = texture->desc;
    if (!(desc.usage & usage))
    {
        report("a render pass can't draw to the %s texture (%s) as %s", textureTypeNames[desc.type], formatInfo(desc.format).name,
               usage == USAGE_COLOR_ATTACHMENT ? "a colour target: it needs USAGE_COLOR_ATTACHMENT" : "its depth target: it needs USAGE_DEPTH_STENCIL_ATTACHMENT");
        return VK_NULL_HANDLE;
    }
    // A 3D texture has fewer slices in each mip.
    const uint32_t layers = desc.type == TEXTURE_3D ? gpuMipDimensions(desc.dimensions, slice.mip).z : desc.layerCount;
    if (slice.mip >= desc.mipCount || slice.layer >= layers)
    {
        report("a render pass can't draw to layer %u of mip %u of the %s texture: it has %u mips, and %u layers there",
               slice.layer, slice.mip, textureTypeNames[desc.type], desc.mipCount, layers);
        return VK_NULL_HANDLE;
    }

    std::atomic<VkImageView>& made = texture->attachmentViews[size_t(slice.mip) * attachmentLayers(desc) + slice.layer];
    VkImageView view = made.load(std::memory_order_acquire);
    if (view != VK_NULL_HANDLE)
    {
        return view;
    }
    const TextureViewKey key = { .type = imageType(desc.type) == VK_IMAGE_TYPE_1D ? TEXTURE_1D : TEXTURE_2D,
                                 .format = desc.format,
                                 .baseMip = slice.mip,
                                 .mipCount = 1,
                                 .baseLayer = slice.layer,
                                 .layerCount = 1 };
    view = vulkanDevice->createView(texture->image, key, gpuGpuUsageToVkUsage(usage));
    if (view == VK_NULL_HANDLE)
    {
        report("a render pass can't draw to a texture: the driver is out of memory");
        return VK_NULL_HANDLE;
    }
    VkImageView other = VK_NULL_HANDLE;
    if (!made.compare_exchange_strong(other, view, std::memory_order_acq_rel))
    {
        // Another thread, recording a pass to the same place, made it first.
        vulkanDevice->dispatchTable.destroyImageView(view, nullptr);
        view = other;
    }
    return view;
}

static VkAttachmentLoadOp gpuLoadOpToVkLoadOp(LOAD_OP op)
{
    return op == LOAD_OP_LOAD    ? VK_ATTACHMENT_LOAD_OP_LOAD
           : op == LOAD_OP_CLEAR ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                 : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

static VkAttachmentStoreOp gpuStoreOpToVkStoreOp(STORE_OP op)
{
    return op == STORE_OP_STORE ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
}

static VkClearColorValue clearColorValue(FORMAT format, const float4& color)
{
    const float channels[4] = { color.x, color.y, color.z, color.w };
    VkClearColorValue value = {};
    for (int i = 0; i < 4; i++)
    {
        // Compared so that a NaN ends up as 0.
        const double rounded = std::round(static_cast<double>(channels[i]));
        if (isUnsignedInteger(format))
        {
            value.uint32[i] = rounded > 0 ? static_cast<uint32_t>(std::min<double>(rounded, UINT32_MAX)) : 0;
        }
        else if (isSignedInteger(format))
        {
            value.int32[i] = rounded == rounded ? static_cast<int32_t>(std::clamp<double>(rounded, INT32_MIN, INT32_MAX)) : 0;
        }
        else
        {
            value.float32[i] = channels[i];
        }
    }
    return value;
}

void gpuBeginRenderPass(GpuCommandBuffer cb, GpuRenderPassDesc desc)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuBeginRenderPass"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;

    // The pass covers what all of its targets have.
    uint2 size = { UINT32_MAX, UINT32_MAX };
    bool sameSize = true;
    const auto attach = [&](const GpuTextureSlice& slice, USAGE_FLAGS usage)
    {
        const VkImageView view = attachmentView(slice, usage);
        if (view != VK_NULL_HANDLE)
        {
            const uint3 own = gpuMipDimensions(slice.texture->desc.dimensions, slice.mip);
            sameSize = sameSize && (size.x == UINT32_MAX || (size.x == own.x && size.y == own.y));
            size = { std::min(size.x, own.x), std::min(size.y, own.y) };
            useTexture(cb, slice.texture);
        }
        return view;
    };

    VkRenderingAttachmentInfo colorAttachments[maxColorTargets] = {};
    uint32_t colorCount = 0;
    for (uint32_t i = 0; i < maxColorTargets; i++)
    {
        const GpuColorAttachment& target = desc.color[i];
        VkRenderingAttachmentInfo& attachment = colorAttachments[i];
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (target.texture == nullptr)
        {
            continue;
        }
        colorCount = i + 1;
        const GpuTextureDesc& texture = target.texture->desc;
        attachment.imageView = attach({ target.texture, target.mip, target.layer }, USAGE_COLOR_ATTACHMENT);
        attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        attachment.loadOp = gpuLoadOpToVkLoadOp(target.loadOp);
        attachment.storeOp = gpuStoreOpToVkStoreOp(target.storeOp);
        attachment.clearValue.color = clearColorValue(texture.format, target.clearColor);

        if (target.resolve.texture == nullptr || attachment.imageView == VK_NULL_HANDLE)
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
        attachment.resolveImageView = attach(target.resolve, USAGE_COLOR_ATTACHMENT);
        if (attachment.resolveImageView != VK_NULL_HANDLE)
        {
            attachment.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            attachment.resolveMode = isUnsignedInteger(texture.format) || isSignedInteger(texture.format) ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_AVERAGE_BIT;
        }
    }

    VkRenderingAttachmentInfo depthAttachment = {};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    if (desc.depth.texture != nullptr)
    {
        depthAttachment.imageView = attach({ desc.depth.texture, desc.depth.mip, desc.depth.layer }, USAGE_DEPTH_STENCIL_ATTACHMENT);
        depthAttachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        depthAttachment.loadOp = gpuLoadOpToVkLoadOp(desc.depth.loadOp);
        depthAttachment.storeOp = gpuStoreOpToVkStoreOp(desc.depth.storeOp);
        depthAttachment.clearValue.depthStencil = { desc.depth.clearDepth, desc.depth.clearStencil };
    }

    if (!sameSize)
    {
        report("a render pass's targets differ in size: it only draws to the %u x %u they all have", size.x, size.y);
    }
    if (colorCount == 0 && desc.depth.texture == nullptr)
    {
        report("a render pass needs a target");
    }
    if (size.x == UINT32_MAX)
    {
        size = { 1, 1 }; // nothing to draw to, and said so
    }

    VkRenderingInfo renderingInfo = {};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea.extent = { size.x, size.y };
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = colorCount;
    renderingInfo.pColorAttachments = colorAttachments;
    renderingInfo.pDepthAttachment = desc.depth.texture != nullptr ? &depthAttachment : nullptr;
    renderingInfo.pStencilAttachment = desc.depth.texture != nullptr && hasStencil(desc.depth.texture->desc.format) ? &depthAttachment : nullptr;
    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdBeginRendering(cb->commandBuffer, &renderingInfo);

    cb->targetSize = size;
    gpuSetViewport(cb, {});
    gpuSetScissor(cb, {});
}

void gpuEndRenderPass(GpuCommandBuffer cb)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuEndRenderPass"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    vulkanDevice->dispatchTable.cmdEndRendering(cb->commandBuffer);
    cb->targetSize = { 0, 0 };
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
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetViewport"))
    {
        return;
    }
    if (!insideRenderPass(cb, "gpuSetViewport"))
    {
        return;
    }
    VkViewport vkViewport = {};
    vkViewport.x = viewport.offset.x;
    vkViewport.y = viewport.offset.y;
    vkViewport.width = viewport.size.x != 0.0f ? viewport.size.x : static_cast<float>(cb->targetSize.x) - viewport.offset.x;
    vkViewport.height = viewport.size.y != 0.0f ? viewport.size.y : static_cast<float>(cb->targetSize.y) - viewport.offset.y;
    vkViewport.minDepth = viewport.minDepth;
    vkViewport.maxDepth = viewport.maxDepth;
    if (!(vkViewport.width > 0.0f))
    {
        report("viewport not set: it starts past the target's right edge, or its width is negative");
        return;
    }
    cb->device->vulkanDevice->dispatchTable.cmdSetViewport(cb->commandBuffer, 0, 1, &vkViewport);
}

void gpuSetScissor(GpuCommandBuffer cb, GpuScissor scissor)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuSetScissor"))
    {
        return;
    }
    if (!insideRenderPass(cb, "gpuSetScissor"))
    {
        return;
    }
    const uint2 target = cb->targetSize;
    const uint2 offset = { std::min(scissor.offset.x, target.x), std::min(scissor.offset.y, target.y) };
    VkRect2D vkScissor = {};
    vkScissor.offset = { static_cast<int32_t>(offset.x), static_cast<int32_t>(offset.y) };
    vkScissor.extent = { std::min(scissor.size.x, target.x - offset.x), std::min(scissor.size.y, target.y - offset.y) };
    cb->device->vulkanDevice->dispatchTable.cmdSetScissor(cb->commandBuffer, 0, 1, &vkScissor);
}

void gpuDrawIndexedInstanced(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, uint32_t indexCount, uint32_t instanceCount, INDEX_TYPE indexType)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuDrawIndexedInstanced"))
    {
        return;
    }
    beforeWork(cb);
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress pushConstants[3] = {
        reinterpret_cast<VkDeviceAddress>(vertexDataGpu),
        reinterpret_cast<VkDeviceAddress>(pixelDataGpu),
        0 // unused
    };

    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(VkDeviceAddress) * 2,
        pushConstants);

    Allocation indexAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(indicesGpu));

    vulkanDevice->dispatchTable.cmdBindIndexBuffer(
        cb->commandBuffer,
        indexAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(indicesGpu) - indexAlloc.address,
        gpuIndexTypeToVkIndexType(indexType));

    vulkanDevice->dispatchTable.cmdDrawIndexed(
        cb->commandBuffer,
        indexCount,
        instanceCount,
        0,
        0,
        0);
}

void gpuDrawIndexedInstancedIndirect(GpuCommandBuffer cb, void* vertexDataGpu, void* pixelDataGpu, void* indicesGpu, void* argsGpu, INDEX_TYPE indexType)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuDrawIndexedInstancedIndirect"))
    {
        return;
    }
    beforeWork(cb);
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress pushConstants[3] = {
        reinterpret_cast<VkDeviceAddress>(vertexDataGpu),
        reinterpret_cast<VkDeviceAddress>(pixelDataGpu),
        0 // unused
    };

    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(VkDeviceAddress) * 2,
        pushConstants);

    Allocation indexAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(indicesGpu));

    vulkanDevice->dispatchTable.cmdBindIndexBuffer(
        cb->commandBuffer,
        indexAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(indicesGpu) - indexAlloc.address,
        gpuIndexTypeToVkIndexType(indexType));

    Allocation argsAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(argsGpu));

    vulkanDevice->dispatchTable.cmdDrawIndexedIndirect(
        cb->commandBuffer,
        argsAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(argsGpu) - argsAlloc.address,
        1,
        0);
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
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuDrawIndexedInstancedIndirectMulti"))
    {
        return;
    }
    beforeWork(cb);
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress pushConstants[3] = {
        reinterpret_cast<VkDeviceAddress>(dataVxGpu),
        reinterpret_cast<VkDeviceAddress>(dataPxGpu),
        static_cast<VkDeviceAddress>(vxStride | (static_cast<uint64_t>(pxStride) << 32)) // pack strides into a single 64-bit value
    };

    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(VkDeviceAddress) * 3,
        pushConstants);

    Allocation indexAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(indicesGpu));

    vulkanDevice->dispatchTable.cmdBindIndexBuffer(
        cb->commandBuffer,
        indexAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(indicesGpu) - indexAlloc.address,
        gpuIndexTypeToVkIndexType(indexType));

    Allocation argsAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(argsGpu));

    // The draws Vulkan is told it may read must all lie inside the arguments'
    // buffer.
    const VkDeviceSize argsOffset = reinterpret_cast<VkDeviceAddress>(argsGpu) - argsAlloc.address;
    const VkDeviceSize argsRoom = (argsAlloc.size - argsOffset) / sizeof(VkDrawIndexedIndirectCommand);
    maxDrawCount = static_cast<uint32_t>(std::min<VkDeviceSize>(
        { maxDrawCount, argsRoom, vulkanDevice->physicalDeviceProperties2.properties.limits.maxDrawIndirectCount }));

    if (drawCountGpu == nullptr)
    {
        vulkanDevice->dispatchTable.cmdDrawIndexedIndirect(cb->commandBuffer, argsAlloc.buffer, argsOffset, maxDrawCount, sizeof(VkDrawIndexedIndirectCommand));
        return;
    }

    Allocation countAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(drawCountGpu));
    vulkanDevice->dispatchTable.cmdDrawIndexedIndirectCount(
        cb->commandBuffer,
        argsAlloc.buffer,
        argsOffset,
        countAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(drawCountGpu) - countAlloc.address,
        maxDrawCount,
        sizeof(VkDrawIndexedIndirectCommand));
}

void gpuDrawMeshlets(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, uint3 dim)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuDrawMeshlets"))
    {
        return;
    }
    beforeWork(cb);
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress pushConstants[2] = {
        reinterpret_cast<VkDeviceAddress>(meshletDataGpu),
        reinterpret_cast<VkDeviceAddress>(pixelDataGpu)
    };

    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(VkDeviceAddress) * 2,
        pushConstants);

    vulkanDevice->dispatchTable.cmdDrawMeshTasksEXT(
        cb->commandBuffer,
        dim.x,
        dim.y,
        dim.z);
}

void gpuDrawMeshletsIndirect(GpuCommandBuffer cb, void* meshletDataGpu, void* pixelDataGpu, void* dimGpu)
{
    if (!runsOn(cb, QUEUE_GRAPHICS, "gpuDrawMeshletsIndirect"))
    {
        return;
    }
    beforeWork(cb);
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    VkDeviceAddress pushConstants[2] = {
        reinterpret_cast<VkDeviceAddress>(meshletDataGpu),
        reinterpret_cast<VkDeviceAddress>(pixelDataGpu)
    };

    vulkanDevice->dispatchTable.cmdPushConstants(
        cb->commandBuffer,
        vulkanDevice->layout[cb->currentPipeline->bindPoint],
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        sizeof(VkDeviceAddress) * 2,
        pushConstants);

    Allocation dimAlloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(dimGpu));

    vulkanDevice->dispatchTable.cmdDrawMeshTasksIndirectEXT(
        cb->commandBuffer,
        dimAlloc.buffer,
        reinterpret_cast<VkDeviceAddress>(dimGpu) - dimAlloc.address,
        1,
        0);
}

#ifdef GPU_SURFACE_EXTENSION
Span<FORMAT> gpuSurfaceFormats(GpuDevice device, GpuSurface surface)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    if (surface == nullptr)
    {
        return Span<FORMAT>();
    }

    if (surface->formats.empty())
    {
        uint32_t formatCount = 0;
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceSurfaceFormatsKHR(
            vulkanDevice->physicalDevice,
            surface->surface,
            &formatCount,
            nullptr);

        std::vector<VkSurfaceFormatKHR> vkFormats(formatCount);
        vulkanInstance->instanceDispatchTable.getPhysicalDeviceSurfaceFormatsKHR(
            vulkanDevice->physicalDevice,
            surface->surface,
            &formatCount,
            vkFormats.data());

        for (const auto& vkFormat : vkFormats)
        {
            surface->formats.push_back(gpuVkFormatToGpuFormat(vkFormat.format));
        }
    }

    return Span<FORMAT>(surface->formats);
}

// Frees the per-image resources (image wrappers/views, present semaphores)
// but not the VkSwapchainKHR itself:
// recreateSwapchain hands the old chain to the builder as oldSwapchain before
// destroying it, and gpuDestroySwapchain destroys it after.
static void destroySwapchainResources(GpuSwapchain swapchain)
{
    VulkanDevice* vulkanDevice = swapchain->device->vulkanDevice;
    for (auto image : swapchain->images)
    {
        destroyViews(vulkanDevice, image);
        delete image;
    }
    swapchain->images.clear();
    for (auto sema : swapchain->presentSemaphores)
    {
        vulkanDevice->dispatchTable.destroySemaphore(sema, nullptr);
    }
    swapchain->presentSemaphores.clear();
}

// Whether the window has no size, as a minimized one on Windows. There can't be a
// swapchain for it then.
static bool isMinimized(GpuSwapchain swapchain)
{
    VkSurfaceCapabilitiesKHR capabilities = {};
    const VkResult result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
        swapchain->device->vulkanDevice->physicalDevice, swapchain->surface->surface, &capabilities);
    // On Wayland the window is as large as what is presented to it.
    swapchain->sizeIsOurs = result == VK_SUCCESS && capabilities.currentExtent.width == UINT32_MAX;
    return result == VK_SUCCESS && (capabilities.currentExtent.width == 0 || capabilities.currentExtent.height == 0);
}

// Whether the window's size changed without anything being OUT_OF_DATE.
static bool isResized(GpuSwapchain swapchain)
{
    const VkExtent2D size = swapchain->surface->size;
    return swapchain->sizeIsOurs && size.width != 0 && size.height != 0 &&
           (size.width != swapchain->builtSize.width || size.height != swapchain->builtSize.height);
}

// Builds (or rebuilds) the VkSwapchainKHR and its per-image resources into
// `swapchain`. An existing chain is passed as oldSwapchain so the presentation
// engine can carry resources over, then destroyed, also if this fails: it is of
// no more use either way. VK_NOT_READY if the window is minimized.
static VkResult buildSwapchainResources(GpuSwapchain swapchain)
{
    VulkanDevice* vulkanDevice = swapchain->device->vulkanDevice;
    if (isMinimized(swapchain))
    {
        return VK_NOT_READY;
    }

    vkb::SwapchainBuilder builder{ vulkanDevice->physicalDevice, vulkanDevice->device, swapchain->surface->surface,
                                   vulkanDevice->queueOf[QUEUE_GRAPHICS]->family, swapchain->presentFamily };
    builder.add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        .set_old_swapchain(swapchain->swapchain);
    // A UNORM swapchain: the app renders display-ready (sRGB-encoded) values and blits them in.
    // vk-bootstrap's default prefers *_SRGB, where the blit encodes them a second time and every
    // dark colour comes out lifted (#0c showed as #3d on a real GPU; Xvfb only offers UNORM,
    // so the two looked different).
    builder.set_desired_format({ VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR })
        .add_fallback_format({ VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR });
    // vk-bootstrap clamps the count to the surface's limits, and takes 0 as one
    // more than its minimum. Present modes are in order of preference; FIFO is
    // the one every surface has.
    builder.set_desired_min_image_count(swapchain->minImages);
    if (swapchain->presentMode == PRESENT_MODE_IMMEDIATE)
    {
        builder.add_fallback_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR);
    }
    if (swapchain->presentMode != PRESENT_MODE_FIFO)
    {
        builder.add_fallback_present_mode(VK_PRESENT_MODE_MAILBOX_KHR);
    }
    builder.add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    // When the surface dictates its own size (e.g. X11) vk-bootstrap uses
    // currentExtent and ignores this; when it does not (e.g. Wayland reports
    // currentExtent = 0xFFFFFFFF) vk-bootstrap would otherwise fall back to its
    // 256x256 default, so steer it to the window's framebuffer size instead.
    swapchain->builtSize = swapchain->surface->size;
    if (swapchain->builtSize.width != 0 && swapchain->builtSize.height != 0)
    {
        builder.set_desired_extent(swapchain->builtSize.width, swapchain->builtSize.height);
    }
    auto built = builder.build();
    vulkanDevice->dispatchTable.destroySwapchainKHR(swapchain->swapchain, nullptr);
    swapchain->swapchain = VK_NULL_HANDLE;
    if (!built)
    {
        const VkResult result = built.full_error().vk_result;
        return result != VK_SUCCESS ? result : VK_ERROR_INITIALIZATION_FAILED;
    }
    auto vkbSwapchain = built.value();
    swapchain->swapchain = vkbSwapchain.swapchain;
    if (vkbSwapchain.extent.width == 0 || vkbSwapchain.extent.height == 0)
    {
        return VK_NOT_READY; // minimized since that was checked
    }

    swapchain->desc.dimensions = uint3{ vkbSwapchain.extent.width, vkbSwapchain.extent.height, 1 };
    swapchain->desc.format = gpuVkFormatToGpuFormat(vkbSwapchain.image_format);
    swapchain->desc.usage = gpuVkUsageToGpuUsage(vkbSwapchain.image_usage_flags);

    const auto images = vkbSwapchain.get_images();
    if (!images)
    {
        return images.full_error().vk_result;
    }
    for (const auto& image : images.value())
    {
        swapchain->images.push_back(newTexture(swapchain->desc, image, swapchain->device));
        swapchain->images.back()->swapchain = true;
    }

    for (size_t i = 0; i < swapchain->images.size(); i++)
    {
        VkSemaphoreCreateInfo semaphoreInfo = {};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore presentSemaphore;
        const VkResult result = vulkanDevice->dispatchTable.createSemaphore(&semaphoreInfo, nullptr, &presentSemaphore);
        if (result != VK_SUCCESS)
        {
            return result;
        }
        swapchain->presentSemaphores.push_back(presentSemaphore);
    }
    return VK_SUCCESS;
}

// Waits for everything on every queue, and for images that were acquired but not
// drawn to or presented.
static void waitForDevice(VulkanDevice* vulkanDevice)
{
    std::lock_guard lock(vulkanDevice->submitMutex);
    if (!vulkanDevice->acquires.empty())
    {
        submitToQueue(vulkanDevice, vulkanDevice->queueOf[QUEUE_GRAPHICS], { .acquires = vulkanDevice->acquires });
    }
    vulkanDevice->dispatchTable.deviceWaitIdle();
}

// The window system can retire a swapchain at any time (window resize, scale
// change, ...): acquire/present then report OUT_OF_DATE and the chain must be
// rebuilt before it can be used again. Rebuilds in place so the GpuSwapchain
// handle the app holds stays valid. A size change is transparent to the app:
// the per-frame blit into the swapchain image scales, and render passes take
// their render area from the new image wrappers.
//
// If that fails, or can't be done yet as the window is minimized (VK_NOT_READY),
// it is still to be done.
static VkResult recreateSwapchain(GpuSwapchain swapchain)
{
    swapchain->rebuild = true;
    if (isMinimized(swapchain))
    {
        return VK_NOT_READY; // without waiting in each frame
    }
    // The per-image resources may still be referenced by in-flight frames.
    waitForDevice(swapchain->device->vulkanDevice);
    destroySwapchainResources(swapchain);
    const VkResult result = buildSwapchainResources(swapchain);
    swapchain->rebuild = result != VK_SUCCESS;
    return result;
}

// What buildSwapchainResources will pick.
static FORMAT swapchainFormat(GpuDevice device, GpuSurface surface)
{
    const Span<FORMAT> formats = gpuSurfaceFormats(device, surface);
    for (FORMAT format : { FORMAT_BGRA8_UNORM, FORMAT_RGBA8_UNORM })
    {
        if (std::find(formats.begin(), formats.end(), format) != formats.end())
        {
            return format;
        }
    }
    return formats.empty() ? FORMAT_BGRA8_UNORM : formats[0];
}

GpuSwapchain gpuCreateSwapchain(GpuDevice device, GpuSurface surface, uint32_t images, PRESENT_MODE presentMode)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    if (surface == nullptr || surface->surface == VK_NULL_HANDLE)
    {
        report("can't create a swapchain: there is no surface to draw to");
        return nullptr;
    }

    auto swapchain = new GpuSwapchain_T{};
    swapchain->surface = surface;
    swapchain->minImages = images;
    swapchain->presentMode = presentMode;
    // The graphics queue nearly always can present. If not, the first that can.
    swapchain->presentFamily = vulkanDevice->queueOf[QUEUE_GRAPHICS]->family;
    VkBool32 presents = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(vulkanDevice->physicalDevice, swapchain->presentFamily, surface->surface, &presents);
    if (!presents)
    {
        vulkanDevice->device.surface = surface->surface; // which get_queue_index looks at
        const auto family = vulkanDevice->device.get_queue_index(vkb::QueueType::present);
        if (!family)
        {
            report("can't create a swapchain: the device can't present to this window");
            delete swapchain;
            return nullptr;
        }
        swapchain->presentFamily = family.value();
    }
    vulkanDevice->dispatchTable.getDeviceQueue(swapchain->presentFamily, 0, &swapchain->presentQueue);
    swapchain->device = device;

    const VkResult result = buildSwapchainResources(swapchain);
    if (result == VK_NOT_READY)
    {
        // Built when the window is back. The format it will have, to create pipelines
        // with, is known now; its size isn't.
        swapchain->rebuild = true;
        swapchain->desc.format = swapchainFormat(device, surface);
        swapchain->desc.dimensions = { 0, 0, 1 };
        return swapchain;
    }
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create a swapchain", result);
        destroySwapchainResources(swapchain);
        vulkanDevice->dispatchTable.destroySwapchainKHR(swapchain->swapchain, nullptr);
        delete swapchain;
        return nullptr;
    }
    return swapchain;
}

void gpuDestroySwapchain(GpuSwapchain swapchain)
{
    VulkanDevice* vulkanDevice = swapchain->device->vulkanDevice;
    // Drain all queues (including the present queue) before freeing the
    // swapchain's images and present semaphores, which may still be referenced
    // by in-flight presentation work.
    waitForDevice(vulkanDevice);
    destroySwapchainResources(swapchain);
    vulkanDevice->dispatchTable.destroySwapchainKHR(swapchain->swapchain, nullptr);
    delete swapchain;
}

GpuTextureDesc gpuSwapchainDesc(GpuSwapchain swapchain)
{
    return swapchain->desc;
}

GpuTexture gpuSwapchainImage(GpuSwapchain swapchain)
{
    NGAPI_PROFILE("gpu.swapchain_image");
    VulkanDevice* vulkanDevice = swapchain->device->vulkanDevice;

    // Signaled when the image can be drawn to, which may be after this returns.
    // The next submission to the graphics queue waits for it, on the GPU.
    VkSemaphore acquired = VK_NULL_HANDLE;
    {
        std::lock_guard lock(vulkanDevice->submitMutex);
        DeviceQueue* graphics = vulkanDevice->queueOf[QUEUE_GRAPHICS];
        recycleCommandPools(vulkanDevice, graphics, takeFinished(vulkanDevice, graphics));
        if (!vulkanDevice->acquireFreeList.empty())
        {
            acquired = vulkanDevice->acquireFreeList.back();
            vulkanDevice->acquireFreeList.pop_back();
        }
    }
    VkResult result = VK_SUCCESS;
    if (acquired == VK_NULL_HANDLE)
    {
        VkSemaphoreCreateInfo semaphoreInfo = {};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        result = vulkanDevice->dispatchTable.createSemaphore(&semaphoreInfo, nullptr, &acquired);
    }
    if (vulkanDevice->lost)
    {
        result = VK_ERROR_DEVICE_LOST;
    }
    swapchain->rebuild = swapchain->rebuild || isResized(swapchain);

    // The acquire result must be checked before imageIndex is used: once the
    // window system has retired the chain, acquire fails with OUT_OF_DATE and
    // leaves imageIndex undefined, so indexing images[] with it reads garbage
    // (this was an intermittent invalid-VkImage crash on RADV/Wayland).
    // Recreate and retry instead. SUBOPTIMAL still acquires a presentable
    // image; the recreate then happens after the present.
    for (int attempt = 0; attempt < 4 && result == VK_SUCCESS; attempt++)
    {
        if (swapchain->rebuild)
        {
            result = recreateSwapchain(swapchain);
            if (result != VK_SUCCESS)
            {
                break;
            }
        }
        uint32_t imageIndex = 0;
        result = vulkanDevice->dispatchTable.acquireNextImageKHR(swapchain->swapchain, UINT64_MAX, acquired, VK_NULL_HANDLE, &imageIndex);
        if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)
        {
            swapchain->imageIndex = imageIndex;
            swapchain->saidWhy = false;
            std::lock_guard lock(vulkanDevice->submitMutex);
            vulkanDevice->acquires.push_back(acquired);
            return swapchain->images[imageIndex];
        }
        swapchain->rebuild = true; // the semaphore was left alone
        if (result == VK_ERROR_OUT_OF_DATE_KHR && attempt < 3)
        {
            result = VK_SUCCESS;
        }
    }

    // There is none now. The next call tries again. Not at once, as there may be nothing
    // else to keep the app's loop from going round as fast as it can.
    swapchain->imageIndex = GpuSwapchain_T::noImage;
    if (acquired != VK_NULL_HANDLE)
    {
        std::lock_guard lock(vulkanDevice->submitMutex);
        vulkanDevice->acquireFreeList.push_back(acquired);
    }
    if (result != VK_NOT_READY && !swapchain->saidWhy)
    {
        swapchain->saidWhy = true;
        reportFailure(vulkanDevice, "no image to draw to", result);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return nullptr;
}

void gpuPresent(GpuSwapchain swapchain, GpuSemaphore sema, uint64_t value)
{
    NGAPI_PROFILE("gpu.present");
    VulkanDevice* vulkanDevice = swapchain->device->vulkanDevice;

    if (swapchain->imageIndex == GpuSwapchain_T::noImage)
    {
        return;
    }

    // The presentation engine requires the image in PRESENT_SRC. The transition
    // waits on the timeline value (the rendering work). It goes to the graphics
    // queue, NOT the present queue: the command buffer is of the graphics
    // family, and may only be submitted there. On hardware where present and
    // graphics are separate families this would otherwise be a spec violation.
    // The binary semaphore it signals is waited on by the present below —
    // signalling on one queue and waiting on another is valid.
    DeviceQueue* graphics = vulkanDevice->queueOf[QUEUE_GRAPHICS];
    CommandPool pool;
    VkResult result = beginCommandPool(vulkanDevice, graphics, &pool);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "image not presented", result);
        swapchain->rebuild = true;
        swapchain->imageIndex = GpuSwapchain_T::noImage;
        return;
    }
    transitionImageLayout(vulkanDevice, pool.commandBuffer, swapchain->images[swapchain->imageIndex], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    vulkanDevice->dispatchTable.endCommandBuffer(pool.commandBuffer);
    const VkSemaphore presentSemaphore = swapchain->presentSemaphores[swapchain->imageIndex];
    Submission transition;
    transition.commandBuffers.push_back(pool.commandBuffer);
    transition.pools.push_back(std::move(pool));
    transition.waits.push_back(semaphoreSubmitInfo(sema->semaphore, value));
    transition.signals.push_back(semaphoreSubmitInfo(presentSemaphore));

    VkPresentInfoKHR presentInfo = {};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchain->swapchain;
    presentInfo.pImageIndices = &swapchain->imageIndex;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &presentSemaphore;

    {
        // Both queues are externally synchronized; one lock covers them.
        std::lock_guard lock(vulkanDevice->submitMutex);
        recycleCommandPools(vulkanDevice, graphics, takeFinished(vulkanDevice, graphics));
        transition.newTextures = takeNewTextures(vulkanDevice);
        transition.acquires = vulkanDevice->acquires;
        result = submitToQueue(vulkanDevice, graphics, std::move(transition));
        if (result == VK_SUCCESS)
        {
            result = vulkanDevice->dispatchTable.queuePresentKHR(swapchain->presentQueue, &presentInfo);
        }
    }

    // OUT_OF_DATE rejects the present (its semaphore wait still executes, so
    // nothing is left pending); SUBOPTIMAL presents but signals the chain no
    // longer matches the surface. Rebuild now in either case — waiting for the
    // next acquire to fail would render one more frame into a dead chain.
    // Note the rebuild deletes the image wrappers: the texture returned by
    // gpuSwapchainImage is valid until gpuPresent only.
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
    {
        recreateSwapchain(swapchain); // if it can't, gpuSwapchainImage says so
    }
    else if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "image not presented", result);
        swapchain->rebuild = true;
    }
    swapchain->imageIndex = GpuSwapchain_T::noImage;
}
#endif // GPU_SURFACE_EXTENSION

#ifdef GPU_RAY_TRACING_EXTENSION

VkAccelerationStructureBuildGeometryInfoKHR gpuBuildInfoToVkBuildInfo(GpuAccelerationStructureDesc desc, std::vector<VkAccelerationStructureGeometryKHR>& outGeometries)
{
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo = {};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

    outGeometries.clear();

    if (desc.type == TYPE_BOTTOM_LEVEL)
    {
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

        if (desc.blasDesc.type == GEOMETRY_TYPE_TRIANGLES)
        {
            for (const auto& triangleDesc : desc.blasDesc.triangles)
            {
                VkAccelerationStructureGeometryKHR geometry = {};
                geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

                auto& triangles = geometry.geometry.triangles;
                triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                triangles.vertexFormat = gpuFormatToVkFormat(triangleDesc.vertexFormat);
                triangles.vertexData.deviceAddress = reinterpret_cast<VkDeviceAddress>(triangleDesc.vertexDataGpu);
                triangles.vertexStride = triangleDesc.vertexStride;
                triangles.maxVertex = triangleDesc.vertexCount > 0 ? triangleDesc.vertexCount - 1 : 0;

                if (triangleDesc.indexDataGpu != nullptr)
                {
                    triangles.indexType = gpuIndexTypeToVkIndexType(triangleDesc.indexType);
                    triangles.indexData.deviceAddress = reinterpret_cast<VkDeviceAddress>(triangleDesc.indexDataGpu);
                }
                else
                {
                    triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
                    triangles.indexData.deviceAddress = 0;
                }

                if (triangleDesc.transformDataGpu != nullptr)
                {
                    triangles.transformData.deviceAddress = reinterpret_cast<VkDeviceAddress>(triangleDesc.transformDataGpu);
                }
                else
                {
                    triangles.transformData.deviceAddress = 0;
                }

                outGeometries.push_back(geometry);
            }
        }
        else // GEOMETRY_TYPE_AABBS
        {
            for (const auto& aabbDesc : desc.blasDesc.aabbs)
            {
                VkAccelerationStructureGeometryKHR geometry = {};
                geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

                auto& aabbs = geometry.geometry.aabbs;
                aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
                aabbs.data.deviceAddress = reinterpret_cast<VkDeviceAddress>(aabbDesc.aabbDataGpu);
                aabbs.stride = aabbDesc.stride;

                outGeometries.push_back(geometry);
            }
        }
    }
    else // TYPE_TOP_LEVEL
    {
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

        // For TLAS, we need to set up instance geometry
        // The instance data should be provided as a buffer of VkAccelerationStructureInstanceKHR
        VkAccelerationStructureGeometryKHR geometry = {};
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

        auto& instances = geometry.geometry.instances;
        instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instances.arrayOfPointers = desc.tlasDesc.arrayOfPointers ? VK_TRUE : VK_FALSE;
        instances.data.deviceAddress = reinterpret_cast<VkDeviceAddress>(desc.tlasDesc.instancesGpu);

        outGeometries.push_back(geometry);
    }

    buildInfo.geometryCount = static_cast<uint32_t>(outGeometries.size());
    buildInfo.pGeometries = outGeometries.data();

    return buildInfo;
}

GpuAccelerationStructureSizes gpuAccelerationStructureSizes(GpuDevice device, GpuAccelerationStructureDesc desc)
{
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo = gpuBuildInfoToVkBuildInfo(desc, geometries);
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo = {};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;

    std::vector<uint32_t> primitiveCounts;
    for (const auto& range : desc.buildRanges)
    {
        primitiveCounts.push_back(range.primitiveCount);
    }

    vulkanDevice->dispatchTable.getAccelerationStructureBuildSizesKHR(
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo,
        primitiveCounts.data(),
        &sizeInfo);

    // Whole multiples of the scratch alignment, so that structures built
    // together (gpuBuildAccelerationStructures) can have theirs end to end.
    const VkDeviceSize alignment = std::max<VkDeviceSize>(1, vulkanDevice->accelerationStructureProperties.minAccelerationStructureScratchOffsetAlignment);
    auto alignScratch = [alignment](VkDeviceSize size)
    {
        return (size + alignment - 1) & ~(alignment - 1);
    };

    return {
        sizeInfo.accelerationStructureSize,
        alignScratch(sizeInfo.updateScratchSize),
        alignScratch(sizeInfo.buildScratchSize)
    };
}

GpuAccelerationStructure gpuCreateAccelerationStructure(GpuDevice device, GpuAccelerationStructureDesc desc, void* ptrGpu, uint64_t size)
{
    NGAPI_PROFILE("gpu.create_acceleration_structure");
    VulkanDevice* vulkanDevice = device->vulkanDevice;
    auto alloc = vulkanDevice->findAllocation(reinterpret_cast<VkDeviceAddress>(ptrGpu));

    VkAccelerationStructureCreateInfoKHR createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = alloc.buffer;
    createInfo.offset = reinterpret_cast<VkDeviceAddress>(ptrGpu) - alloc.address;
    createInfo.size = size;
    createInfo.type = (desc.type == TYPE_BOTTOM_LEVEL) ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VkAccelerationStructureKHR vkAs;
    const VkResult result = vulkanDevice->dispatchTable.createAccelerationStructureKHR(&createInfo, nullptr, &vkAs);
    if (result != VK_SUCCESS)
    {
        reportFailure(vulkanDevice, "can't create an acceleration structure", result);
        return nullptr;
    }

    auto as = new GpuAccelerationStructure_T();
    as->device = device;
    as->sizes = gpuAccelerationStructureSizes(device, desc);

    as->buildInfo = gpuBuildInfoToVkBuildInfo(desc, as->geometries);
    as->buildInfo.dstAccelerationStructure = vkAs;

    for (const auto& range : desc.buildRanges)
    {
        VkAccelerationStructureBuildRangeInfoKHR vkRange = {};
        vkRange.firstVertex = range.firstVertex;
        vkRange.primitiveCount = range.primitiveCount;
        vkRange.primitiveOffset = range.primitiveOffset;
        vkRange.transformOffset = range.transformOffset;
        as->buildRanges.push_back(vkRange);
    }

    return as;
}

void gpuBuildAccelerationStructures(GpuCommandBuffer cb, Span<GpuAccelerationStructure> as, void* scratchGpu, MODE mode)
{
    if (!runsOn(cb, QUEUE_COMPUTE, "gpuBuildAccelerationStructures"))
    {
        return;
    }
    VulkanDevice* vulkanDevice = cb->device->vulkanDevice;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR*> buildRanges;
    VkDeviceAddress scratch = reinterpret_cast<VkDeviceAddress>(scratchGpu);
    for (const auto& a : as)
    {
        if (mode == MODE_UPDATE)
        {
            a->buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
            a->buildInfo.srcAccelerationStructure = a->buildInfo.dstAccelerationStructure;
        }
        else
        {
            a->buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            a->buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;
        }

        // The builds may run at the same time, so none shares its scratch memory.
        a->buildInfo.scratchData.deviceAddress = scratch;
        scratch += mode == MODE_UPDATE ? a->sizes.updateScratchSize : a->sizes.buildScratchSize;

        buildInfos.push_back(a->buildInfo);
        buildRanges.push_back(a->buildRanges.data());
    }

    beforeWork(cb);
    vulkanDevice->dispatchTable.cmdBuildAccelerationStructuresKHR(
        cb->commandBuffer,
        as.size(),
        buildInfos.data(),
        buildRanges.data());
}

void gpuDestroyAccelerationStructure(GpuAccelerationStructure as)
{
    VulkanDevice* vulkanDevice = as->device->vulkanDevice;
    vulkanDevice->dispatchTable.destroyAccelerationStructureKHR(as->buildInfo.dstAccelerationStructure, nullptr);
    delete as;
}
#endif // GPU_RAY_TRACING_EXTENSION