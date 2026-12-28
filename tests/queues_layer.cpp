// A Vulkan layer that makes the driver seem to have other queues than it does, as the
// software driver the tests run on has a single one. Below the validation layer, which
// then checks what the library does on them; everything ends up on the driver's queue.
//
// To make up for them not really running at the same time, it holds on to what is
// submitted until something is waited for, and then runs it in the worst order that the
// submissions' own waits allow: the last queue first. If one doesn't wait for another
// queue where it should, it gets to see what was there before.
//
// NGAPI_TEST_QUEUES has the families: what they do (Graphics, Compute, Transfer, Video,
// or X for one that can't copy just any part of a texture) and how many queues they have,
// as in "gct1 ct4 t1". And "own" if textures are only for one family at a time, or "old"
// for a driver without VK_KHR_maintenance9, which doesn't tell.
#include "queues_layer.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    struct Families
    {
        std::vector<VkQueueFamilyProperties> all;
        bool own = false;
        bool old = false;

        Families()
        {
            const char* description = std::getenv("NGAPI_TEST_QUEUES");
            std::istringstream words(description != nullptr ? description : "gct1");
            for (std::string word; words >> word;)
            {
                if (word == "own" || word == "old")
                {
                    (word == "own" ? own : old) = true;
                    continue;
                }
                const auto has = [&](char c)
                { return word.find(c) != std::string::npos; };
                VkQueueFamilyProperties family = {};
                family.queueFlags = (has('g') ? VK_QUEUE_GRAPHICS_BIT : 0) | (has('c') ? VK_QUEUE_COMPUTE_BIT : 0) |
                                    (has('t') ? VK_QUEUE_TRANSFER_BIT : 0) | (has('v') ? VK_QUEUE_VIDEO_DECODE_BIT_KHR : 0);
                family.queueCount = static_cast<uint32_t>(std::stoi(word.substr(word.find_first_of("0123456789"))));
                family.timestampValidBits = has('g') || has('c') ? 64 : 0;
                family.minImageTransferGranularity = has('x') ? VkExtent3D{ 16, 16, 8 } : VkExtent3D{ 1, 1, 1 };
                all.push_back(family);
            }
        }
    };

    // Dispatchable: the loader writes to what comes first.
    struct Queue
    {
        void* loader;
        uint32_t family;
        uint32_t index;
        struct Submission
        {
            std::vector<VkSemaphoreSubmitInfo> waits;
            std::vector<VkCommandBufferSubmitInfo> commandBuffers;
            std::vector<VkSemaphoreSubmitInfo> signals;
        };
        std::deque<Submission> held;
    };

    // One instance and device at a time.
    PFN_vkGetInstanceProcAddr nextInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr nextDeviceProcAddr = nullptr;
    VkInstance theInstance = VK_NULL_HANDLE;
    VkDevice theDevice = VK_NULL_HANDLE;
    VkQueue driverQueue = VK_NULL_HANDLE;
    Families families;

    std::mutex mutex; // guards the rest
    std::vector<std::unique_ptr<Queue>> queues;
    std::map<VkSemaphore, uint64_t> signaled; // by what was given to the driver
    uint32_t waiting = 0;                     // threads
    std::set<VkEvent> setEvents;              // by what was recorded, and not reset since
    QueuesLayerLog theLog;

    template <typename Function>
    Function nextInstance(const char* name)
    {
        return reinterpret_cast<Function>(nextInstanceProcAddr(theInstance, name));
    }

    template <typename Function>
    Function nextDevice(const char* name)
    {
        return reinterpret_cast<Function>(nextDeviceProcAddr(theDevice, name));
    }

    bool ready(const Queue::Submission& submission)
    {
        return std::all_of(submission.waits.begin(), submission.waits.end(), [](const VkSemaphoreSubmitInfo& wait)
                           {
                               uint64_t value = 0;
                               return wait.value == 0 || signaled[wait.semaphore] >= wait.value || // 0: a swapchain image's
                                      (nextDevice<PFN_vkGetSemaphoreCounterValue>("vkGetSemaphoreCounterValue")(theDevice, wait.semaphore, &value) == VK_SUCCESS && value >= wait.value); });
    }

    // Gives the driver all that is held, in the worst order.
    void run()
    {
        for (size_t i = queues.size(); i-- > 0;)
        {
            Queue& queue = *queues[i];
            if (queue.held.empty() || !ready(queue.held.front()))
            {
                continue;
            }
            const Queue::Submission submission = std::move(queue.held.front());
            queue.held.pop_front();
            VkSubmitInfo2 info = {};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            info.waitSemaphoreInfoCount = static_cast<uint32_t>(submission.waits.size());
            info.pWaitSemaphoreInfos = submission.waits.data();
            info.commandBufferInfoCount = static_cast<uint32_t>(submission.commandBuffers.size());
            info.pCommandBufferInfos = submission.commandBuffers.data();
            info.signalSemaphoreInfoCount = static_cast<uint32_t>(submission.signals.size());
            info.pSignalSemaphoreInfos = submission.signals.data();
            nextDevice<PFN_vkQueueSubmit2>("vkQueueSubmit2")(driverQueue, 1, &info, VK_NULL_HANDLE);
            for (const VkSemaphoreSubmitInfo& signal : submission.signals)
            {
                signaled[signal.semaphore] = std::max(signaled[signal.semaphore], signal.value);
            }
            i = queues.size(); // from the last again
        }
        for (const auto& queue : queues)
        {
            theLog.stuck += static_cast<uint32_t>(queue->held.size());
        }
    }

    VKAPI_ATTR VkResult VKAPI_CALL queueSubmit2(VkQueue handle, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
    {
        std::lock_guard lock(mutex);
        Queue* queue = reinterpret_cast<Queue*>(handle);
        for (uint32_t i = 0; i < count; i++)
        {
            const VkSubmitInfo2& info = submits[i];
            queue->held.push_back({ { info.pWaitSemaphoreInfos, info.pWaitSemaphoreInfos + info.waitSemaphoreInfoCount },
                                    { info.pCommandBufferInfos, info.pCommandBufferInfos + info.commandBufferInfoCount },
                                    { info.pSignalSemaphoreInfos, info.pSignalSemaphoreInfos + info.signalSemaphoreInfoCount } });
            const auto semaphores = [](const std::vector<VkSemaphoreSubmitInfo>& infos)
            {
                std::vector<QueuesLayerLog::Semaphore> result;
                for (const VkSemaphoreSubmitInfo& semaphore : infos)
                {
                    result.push_back({ reinterpret_cast<uint64_t>(semaphore.semaphore), semaphore.value });
                }
                return result;
            };
            theLog.submissions.push_back({ queue->family, queue->index, info.commandBufferInfoCount, semaphores(queue->held.back().waits), semaphores(queue->held.back().signals) });
        }
        if (waiting != 0 || fence != VK_NULL_HANDLE)
        {
            run();
        }
        return fence != VK_NULL_HANDLE ? nextDevice<PFN_vkQueueSubmit2>("vkQueueSubmit2")(driverQueue, 0, nullptr, fence) : VK_SUCCESS;
    }

    VKAPI_ATTR VkResult VKAPI_CALL waitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout)
    {
        {
            std::lock_guard lock(mutex);
            waiting++;
            run();
        }
        const VkResult result = nextDevice<PFN_vkWaitSemaphores>("vkWaitSemaphores")(device, info, timeout);
        std::lock_guard lock(mutex);
        waiting--;
        return result;
    }

    VKAPI_ATTR void VKAPI_CALL destroySemaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* allocator)
    {
        {
            std::lock_guard lock(mutex);
            signaled.erase(semaphore); // a new one may get the same handle
        }
        nextDevice<PFN_vkDestroySemaphore>("vkDestroySemaphore")(device, semaphore, allocator);
    }

    VKAPI_ATTR void VKAPI_CALL cmdSetEvent(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages)
    {
        {
            std::lock_guard lock(mutex);
            theLog.staleEvents += setEvents.insert(event).second ? 0 : 1;
        }
        nextDevice<PFN_vkCmdSetEvent>("vkCmdSetEvent")(commandBuffer, event, stages);
    }

    VKAPI_ATTR void VKAPI_CALL cmdResetEvent(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages)
    {
        {
            std::lock_guard lock(mutex);
            setEvents.erase(event);
        }
        nextDevice<PFN_vkCmdResetEvent>("vkCmdResetEvent")(commandBuffer, event, stages);
    }

    VKAPI_ATTR VkResult VKAPI_CALL deviceWaitIdle(VkDevice device)
    {
        std::lock_guard lock(mutex);
        run();
        return nextDevice<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(device);
    }

    VKAPI_ATTR VkResult VKAPI_CALL queueWaitIdle(VkQueue)
    {
        std::lock_guard lock(mutex);
        run();
        return nextDevice<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(driverQueue);
    }

    VKAPI_ATTR VkResult VKAPI_CALL queuePresent(VkQueue, const VkPresentInfoKHR* info)
    {
        std::lock_guard lock(mutex);
        run();
        return nextDevice<PFN_vkQueuePresentKHR>("vkQueuePresentKHR")(driverQueue, info);
    }

    VKAPI_ATTR void VKAPI_CALL getDeviceQueue(VkDevice, uint32_t family, uint32_t index, VkQueue* result)
    {
        std::lock_guard lock(mutex);
        auto found = std::find_if(queues.begin(), queues.end(), [&](const auto& queue)
                                  { return queue->family == family && queue->index == index; });
        if (found == queues.end())
        {
            auto queue = std::make_unique<Queue>();
            queue->family = family;
            queue->index = index;
            found = queues.insert(std::upper_bound(queues.begin(), queues.end(), queue, [](const auto& a, const auto& b)
                                                   { return a->family != b->family ? a->family < b->family : a->index < b->index; }),
                                  std::move(queue));
        }
        *result = reinterpret_cast<VkQueue>(found->get());
    }

    VKAPI_ATTR void VKAPI_CALL getDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* result)
    {
        getDeviceQueue(device, info->queueFamilyIndex, info->queueIndex, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createCommandPool(VkDevice device, const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkCommandPool* pool)
    {
        VkCommandPoolCreateInfo changed = *info;
        changed.queueFamilyIndex = 0;
        return nextDevice<PFN_vkCreateCommandPool>("vkCreateCommandPool")(device, &changed, allocator, pool);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createBuffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer)
    {
        VkBufferCreateInfo changed = *info;
        changed.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        {
            std::lock_guard lock(mutex);
            (info->sharingMode == VK_SHARING_MODE_CONCURRENT ? theLog.sharedBuffers : theLog.ownBuffers)++;
        }
        return nextDevice<PFN_vkCreateBuffer>("vkCreateBuffer")(device, &changed, allocator, buffer);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createImage(VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image)
    {
        VkImageCreateInfo changed = *info;
        changed.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        {
            std::lock_guard lock(mutex);
            (info->sharingMode == VK_SHARING_MODE_CONCURRENT ? theLog.sharedImages : theLog.ownImages)++;
        }
        return nextDevice<PFN_vkCreateImage>("vkCreateImage")(device, &changed, allocator, image);
    }

    VKAPI_ATTR void VKAPI_CALL queueFamilyProperties(VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties* properties)
    {
        const uint32_t all = static_cast<uint32_t>(families.all.size());
        *count = properties != nullptr ? std::min(*count, all) : all;
        if (properties != nullptr)
        {
            std::copy_n(families.all.begin(), *count, properties);
        }
    }

    VKAPI_ATTR void VKAPI_CALL queueFamilyProperties2(VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties2* properties)
    {
        const uint32_t all = static_cast<uint32_t>(families.all.size());
        *count = properties != nullptr ? std::min(*count, all) : all;
        for (uint32_t i = 0; properties != nullptr && i < *count; i++)
        {
            properties[i].queueFamilyProperties = families.all[i];
#ifdef VK_KHR_maintenance9
            for (auto next = static_cast<VkBaseOutStructure*>(properties[i].pNext); next != nullptr; next = next->pNext)
            {
                if (next->sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR)
                {
                    reinterpret_cast<VkQueueFamilyOwnershipTransferPropertiesKHR*>(next)->optimalImageTransferToQueueFamilies = families.own ? 0 : ~0u;
                }
            }
#endif
        }
    }

    VKAPI_ATTR VkResult VKAPI_CALL surfaceSupport(VkPhysicalDevice device, uint32_t, VkSurfaceKHR surface, VkBool32* supported)
    {
        return nextInstance<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>("vkGetPhysicalDeviceSurfaceSupportKHR")(device, 0, surface, supported);
    }

    VKAPI_ATTR VkResult VKAPI_CALL deviceExtensions(VkPhysicalDevice device, const char* layer, uint32_t* count, VkExtensionProperties* properties)
    {
        const auto next = nextInstance<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
        if (layer != nullptr || !families.old)
        {
            return next(device, layer, count, properties);
        }
        uint32_t total = 0;
        next(device, nullptr, &total, nullptr);
        std::vector<VkExtensionProperties> all(total);
        next(device, nullptr, &total, all.data());
        std::erase_if(all, [](const VkExtensionProperties& extension)
                      { return std::strcmp(extension.extensionName, "VK_KHR_maintenance9") == 0; });
        const uint32_t kept = static_cast<uint32_t>(all.size());
        *count = properties != nullptr ? std::min(*count, kept) : kept;
        if (properties != nullptr)
        {
            std::copy_n(all.begin(), *count, properties);
        }
        return *count < kept ? VK_INCOMPLETE : VK_SUCCESS;
    }

    // The loader's link to what comes after this layer.
    template <typename Link>
    Link* findLink(const void* next, VkStructureType type)
    {
        for (auto link = static_cast<const Link*>(next); link != nullptr; link = static_cast<const Link*>(link->pNext))
        {
            if (link->sType == type && link->function == VK_LAYER_LINK_INFO)
            {
                return const_cast<Link*>(link);
            }
        }
        return nullptr;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance)
    {
        auto link = findLink<VkLayerInstanceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
        nextInstanceProcAddr = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;
        const auto next = reinterpret_cast<PFN_vkCreateInstance>(nextInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
        const VkResult result = next(info, allocator, instance);
        theInstance = *instance;
        families = Families();
        return result;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device)
    {
        auto link = findLink<VkLayerDeviceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
        const PFN_vkGetInstanceProcAddr instanceProcAddr = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        nextDeviceProcAddr = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue = {};
        queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        VkDeviceCreateInfo changed = *info;
        changed.queueCreateInfoCount = 1;
        changed.pQueueCreateInfos = &queue;
        const VkResult result = reinterpret_cast<PFN_vkCreateDevice>(instanceProcAddr(theInstance, "vkCreateDevice"))(physicalDevice, &changed, allocator, device);
        if (result == VK_SUCCESS)
        {
            std::lock_guard lock(mutex);
            theDevice = *device;
            queues.clear();
            signaled.clear();
            setEvents.clear();
            theLog = {};
            nextDevice<PFN_vkGetDeviceQueue>("vkGetDeviceQueue")(theDevice, 0, 0, &driverQueue);
        }
        return result;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name);
    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name);

    template <typename Function>
    PFN_vkVoidFunction any(Function* function)
    {
        return reinterpret_cast<PFN_vkVoidFunction>(function);
    }

    const std::map<std::string, PFN_vkVoidFunction> instanceFunctions = {
        { "vkGetInstanceProcAddr", any(&getInstanceProcAddr) },
        { "vkCreateInstance", any(&createInstance) },
        { "vkCreateDevice", any(&createDevice) },
        { "vkEnumerateDeviceExtensionProperties", any(&deviceExtensions) },
        { "vkGetPhysicalDeviceQueueFamilyProperties", any(&queueFamilyProperties) },
        { "vkGetPhysicalDeviceQueueFamilyProperties2", any(&queueFamilyProperties2) },
        { "vkGetPhysicalDeviceQueueFamilyProperties2KHR", any(&queueFamilyProperties2) },
        { "vkGetPhysicalDeviceSurfaceSupportKHR", any(&surfaceSupport) },
    };
    const std::map<std::string, PFN_vkVoidFunction> deviceFunctions = {
        { "vkGetDeviceProcAddr", any(&getDeviceProcAddr) },
        { "vkGetDeviceQueue", any(&getDeviceQueue) },
        { "vkGetDeviceQueue2", any(&getDeviceQueue2) },
        { "vkQueueSubmit2", any(&queueSubmit2) },
        { "vkQueueSubmit2KHR", any(&queueSubmit2) },
        { "vkQueueWaitIdle", any(&queueWaitIdle) },
        { "vkQueuePresentKHR", any(&queuePresent) },
        { "vkDeviceWaitIdle", any(&deviceWaitIdle) },
        { "vkWaitSemaphores", any(&waitSemaphores) },
        { "vkWaitSemaphoresKHR", any(&waitSemaphores) },
        { "vkDestroySemaphore", any(&destroySemaphore) },
        { "vkCmdSetEvent", any(&cmdSetEvent) },
        { "vkCmdResetEvent", any(&cmdResetEvent) },
        { "vkCreateCommandPool", any(&createCommandPool) },
        { "vkCreateBuffer", any(&createBuffer) },
        { "vkCreateImage", any(&createImage) },
    };

    PFN_vkVoidFunction find(const std::map<std::string, PFN_vkVoidFunction>& functions, const char* name)
    {
        const auto found = functions.find(name);
        return found != functions.end() ? found->second : nullptr;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name)
    {
        PFN_vkVoidFunction function = find(instanceFunctions, name);
        function = function != nullptr ? function : find(deviceFunctions, name);
        return function != nullptr ? function : nextInstanceProcAddr(instance, name);
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name)
    {
        const PFN_vkVoidFunction function = find(deviceFunctions, name);
        return function != nullptr ? function : nextDeviceProcAddr(device, name);
    }
} // namespace

extern "C" __attribute__((visibility("default"))) QueuesLayerLog* queuesLayerLog()
{
    return &theLog;
}

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* interface)
{
    interface->loaderLayerInterfaceVersion = 2;
    interface->pfnGetInstanceProcAddr = &getInstanceProcAddr;
    interface->pfnGetDeviceProcAddr = &getDeviceProcAddr;
    interface->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
