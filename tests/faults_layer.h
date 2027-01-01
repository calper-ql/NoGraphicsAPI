#ifndef NGAPI_TEST_FAULTS_LAYER_H
#define NGAPI_TEST_FAULTS_LAYER_H

#include <vulkan/vulkan.h>

#include <atomic>

// What faults_layer.cpp makes go wrong. The calls return these instead of doing
// anything, except VK_SUCCESS: that is up to the driver. Atomic is what also changes
// while a test has several threads.
struct Faults
{
    VkResult createInstance = VK_SUCCESS;
    VkResult createDevice = VK_SUCCESS;
    VkResult createPipelines = VK_SUCCESS;
    VkResult createSemaphore = VK_SUCCESS;
    VkResult createAccelerationStructure = VK_SUCCESS;
    VkResult createSwapchain = VK_SUCCESS;
    VkResult acquireNextImage = VK_SUCCESS;
    VkResult createCommandPool = VK_SUCCESS;
    VkResult allocateCommandBuffers = VK_SUCCESS;
    VkResult beginCommandBuffer = VK_SUCCESS;
    VkResult queueSubmit = VK_SUCCESS;
    VkResult queuePresent = VK_SUCCESS; // after presenting, as its semaphores are waited for either way
    VkResult waitSemaphores = VK_SUCCESS;
    std::atomic<uint32_t> creations = UINT32_MAX;  // how many more objects and allocations there is memory for
    std::atomic<uint64_t> memoryLeft = 1ull << 60; // bytes that allocations can still have, and freeing gives back
    uint32_t outOfDate = 0;                        // acquiring an image fails with that this often, and then works
    bool minimized = false;                        // windows have no size, as on Windows
    uint32_t minimizedAfter = UINT32_MAX;          // or have no more, once their size was asked for this often
    VkExtent2D size = { 0, 0 };                    // what windows report as theirs, unless 0; UINT32_MAX: none, as on Wayland
    const char* missingExtension = nullptr;        // that no device has
    bool cutShort = false;                         // commands to set events don't, as when the GPU is reset before it gets there

    // What the driver tells about a crash of the GPU, if it has VK_EXT_device_fault or VK_KHR_device_fault.
    bool faultExtension = false;
    bool faultFeature = false;
    bool reportExtension = false;
    bool reportFeature = false;
    VkResult getFaultInfo = VK_SUCCESS;
    uint32_t addressCount = 0;
    VkDeviceFaultAddressInfoEXT addresses[12] = {};
    const char* description = "";
    const char* vendorDescription = nullptr;
    VkDeviceSize dumpSize = 0;  // of the vendor's own data, which RADV writes even if there is nowhere to
    uint64_t addressOffset = 0; // added to the GPU's address of buffers, which on lavapipe is the CPU's

    // VK_AMD_buffer_marker, if devices have it: a submission writes the marks of its command buffers at
    // once, but only so many more.
    bool bufferMarkers = false;
    uint32_t marksLeft = UINT32_MAX;

    // VK_EXT_memory_budget, if devices have it: for the heaps of video memory, and for the others.
    bool memoryBudget = false;
    VkDeviceSize heapBudget[2] = {};
    VkDeviceSize heapUsage = 0;

    bool nothingDone = false; // semaphores tell no progress

    bool validation = false; // whether the library asked for the validation layer
    bool reports = false;    // whether the device is to report what goes wrong, with VK_KHR_device_fault

    // How often these were called.
    uint32_t swapchainsCreated = 0;
    uint32_t presents = 0;
    uint32_t idleWaits = 0;
    std::atomic<uint32_t> semaphoreCalls = 0;    // that wait for one, or ask how far it is
    char objectName[64] = {};                    // the last one given
    std::atomic<VkDeviceAddress> lastBuffer = 0; // the address of the last one that was asked for
};

// Exported by the layer, by this name.
using FaultsLayerFunction = Faults* (*)();
#define NGAPI_TEST_FAULTS_LAYER_FAULTS "faultsLayerFaults"

#endif // NGAPI_TEST_FAULTS_LAYER_H
