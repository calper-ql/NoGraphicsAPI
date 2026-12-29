#ifndef NGAPI_TEST_FAULTS_LAYER_H
#define NGAPI_TEST_FAULTS_LAYER_H

#include <vulkan/vulkan.h>

// What faults_layer.cpp makes go wrong. The calls return these instead of doing
// anything, except VK_SUCCESS: that is up to the driver.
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
    uint32_t creations = UINT32_MAX;        // how many more objects and allocations there is memory for
    uint32_t outOfDate = 0;                 // acquiring an image fails with that this often, and then works
    bool minimized = false;                 // windows have no size, as on Windows
    uint32_t minimizedAfter = UINT32_MAX;   // or have no more, once their size was asked for this often
    VkExtent2D size = { 0, 0 };             // what windows report as theirs, unless 0; UINT32_MAX: none, as on Wayland
    const char* missingExtension = nullptr; // that no device has

    bool validation = false; // whether the library asked for the validation layer

    // How often these were called.
    uint32_t swapchainsCreated = 0;
    uint32_t presents = 0;
    uint32_t idleWaits = 0;
    char objectName[64] = {}; // the last one given
};

// Exported by the layer, by this name.
using FaultsLayerFunction = Faults* (*)();
#define NGAPI_TEST_FAULTS_LAYER_FAULTS "faultsLayerFaults"

#endif // NGAPI_TEST_FAULTS_LAYER_H
