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
// for a driver without VK_KHR_maintenance9, which doesn't tell. And "mix" for another order
// each time: either only what is waited for runs, and what that waits for, or everything
// does, in any order that the waits allow. The first finds what doesn't wait for what it
// reads, the second what doesn't wait before it overwrites something.
#include "queues_layer.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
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
        bool mix = false;

        Families()
        {
            const char* description = std::getenv("NGAPI_TEST_QUEUES");
            std::istringstream words(description != nullptr ? description : "gct1");
            for (std::string word; words >> word;)
            {
                if (word == "own" || word == "old" || word == "mix")
                {
                    (word == "own" ? own : word == "old" ? old
                                                         : mix) = true;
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
    std::list<VkSemaphoreSubmitInfo> waiting; // what threads wait for
    std::minstd_rand random;
    std::set<VkEvent> setEvents;          // by what was recorded, and not reset since
    std::set<VkCommandBuffer> waitForAll; // whose next command does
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

    // Whether what the driver was given gets the semaphore that far. (0: a swapchain image's.)
    bool reached(const VkSemaphoreSubmitInfo& wait)
    {
        uint64_t value = 0;
        return wait.value == 0 || signaled[wait.semaphore] >= wait.value ||
               (nextDevice<PFN_vkGetSemaphoreCounterValue>("vkGetSemaphoreCounterValue")(theDevice, wait.semaphore, &value) == VK_SUCCESS && value >= wait.value);
    }

    bool ready(const Queue& queue)
    {
        return !queue.held.empty() && std::all_of(queue.held.front().waits.begin(), queue.held.front().waits.end(), reached);
    }

    // Gives the driver the first submission that the queue holds.
    void give(Queue& queue)
    {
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
    }

    // Gives the driver all that is held, in the worst order.
    void run()
    {
        while (true)
        {
            std::vector<Queue*> able;
            for (const auto& queue : queues)
            {
                if (ready(*queue))
                {
                    able.push_back(queue.get());
                }
            }
            if (able.empty())
            {
                break;
            }
            give(*able[families.mix ? random() % able.size() : able.size() - 1]);
        }
        for (const auto& queue : queues)
        {
            theLog.stuck += static_cast<uint32_t>(queue->held.size());
        }
    }

    // Gives the driver only what it takes to get a semaphore that far, if that is submitted.
    void runFor(const VkSemaphoreSubmitInfo& goal, uint32_t depth = 0)
    {
        while (true)
        {
            const auto signals = [&](const VkSemaphoreSubmitInfo& signal)
            { return signal.semaphore == goal.semaphore && signal.value >= goal.value; };
            const auto found = std::find_if(queues.begin(), queues.end(), [&](const auto& queue)
                                            { return std::any_of(queue->held.begin(), queue->held.end(), [&](const Queue::Submission& submission)
                                                                 { return std::any_of(submission.signals.begin(), submission.signals.end(), signals); }); });
            if (found == queues.end() || (goal.value != 0 && reached(goal)))
            {
                return;
            }
            Queue& queue = **found;
            const std::vector<VkSemaphoreSubmitInfo> waits = queue.held.front().waits;
            for (const VkSemaphoreSubmitInfo& wait : waits)
            {
                if (!reached(wait) && depth < 1000)
                {
                    runFor(wait, depth + 1);
                }
            }
            if (!ready(queue))
            {
                theLog.stuck++;
                return;
            }
            give(queue);
        }
    }

    // For threads that wait.
    void runForWaiting()
    {
        for (const VkSemaphoreSubmitInfo& goal : waiting)
        {
            runFor(goal);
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
            const std::vector<QueuesLayerLog::Semaphore> signals = semaphores(queue->held.back().signals);
            theLog.mostSignals = std::max(theLog.mostSignals, info.signalSemaphoreInfoCount);
            if (i > 0 && info.waitSemaphoreInfoCount == 0 && info.commandBufferInfoCount == 0)
            {
                // Only signals after what comes before it: a part of that to who reads the log.
                std::vector<QueuesLayerLog::Semaphore>& all = theLog.submissions.back().signals;
                all.insert(all.end(), signals.begin(), signals.end());
                continue;
            }
            theLog.submissions.push_back({ queue->family, queue->index, info.commandBufferInfoCount, semaphores(queue->held.back().waits), signals });
        }
        if (fence != VK_NULL_HANDLE || (!waiting.empty() && !families.mix))
        {
            run();
        }
        else
        {
            runForWaiting();
        }
        return fence != VK_NULL_HANDLE ? nextDevice<PFN_vkQueueSubmit2>("vkQueueSubmit2")(driverQueue, 0, nullptr, fence) : VK_SUCCESS;
    }

    VKAPI_ATTR VkResult VKAPI_CALL waitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout)
    {
        std::list<VkSemaphoreSubmitInfo> own;
        for (uint32_t i = 0; i < info->semaphoreCount; i++)
        {
            own.push_back({ .semaphore = info->pSemaphores[i], .value = info->pValues[i] });
        }
        const auto first = own.begin();
        {
            std::lock_guard lock(mutex);
            waiting.splice(waiting.end(), own);
            if (families.mix && random() % 2 == 0)
            {
                runForWaiting();
            }
            else
            {
                run();
            }
        }
        const VkResult result = nextDevice<PFN_vkWaitSemaphores>("vkWaitSemaphores")(device, info, timeout);
        std::lock_guard lock(mutex);
        own.splice(own.end(), waiting, first, std::next(first, info->semaphoreCount));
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

    VKAPI_ATTR VkResult VKAPI_CALL resetEvent(VkDevice device, VkEvent event)
    {
        {
            std::lock_guard lock(mutex);
            setEvents.erase(event);
        }
        return nextDevice<PFN_vkResetEvent>("vkResetEvent")(device, event);
    }

    VKAPI_ATTR void VKAPI_CALL cmdResetEvent(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages)
    {
        {
            std::lock_guard lock(mutex);
            setEvents.erase(event);
        }
        nextDevice<PFN_vkCmdResetEvent>("vkCmdResetEvent")(commandBuffer, event, stages);
    }

    VKAPI_ATTR void VKAPI_CALL cmdPipelineBarrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo* info)
    {
        constexpr VkAccessFlags2 all = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        if (std::any_of(info->pMemoryBarriers, info->pMemoryBarriers + info->memoryBarrierCount, [](const VkMemoryBarrier2& barrier)
                        { return barrier.srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && (barrier.srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) &&
                                 barrier.dstStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && barrier.dstAccessMask == all; }))
        {
            std::lock_guard lock(mutex);
            waitForAll.insert(commandBuffer);
        }
        nextDevice<PFN_vkCmdPipelineBarrier2>("vkCmdPipelineBarrier2")(commandBuffer, info);
    }

    // A command that is counted before the driver gets it.
    template <size_t length>
    struct Name
    {
        char text[length];
        constexpr Name(const char (&name)[length])
        {
            std::copy_n(name, length, text);
        }
    };
    template <Name name, typename Function>
    struct Counted;
    template <Name name, typename... Arguments>
    struct Counted<name, void(VKAPI_PTR*)(VkCommandBuffer, Arguments...)>
    {
        static VKAPI_ATTR void VKAPI_CALL call(VkCommandBuffer commandBuffer, Arguments... arguments)
        {
            {
                std::lock_guard lock(mutex);
                theLog.commands++;
                theLog.waitForAll += static_cast<uint32_t>(waitForAll.erase(commandBuffer));
            }
            nextDevice<void(VKAPI_PTR*)(VkCommandBuffer, Arguments...)>(name.text)(commandBuffer, arguments...);
        }
    };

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
        for (uint32_t i = 0; families.mix && i < info->waitSemaphoreCount; i++)
        {
            runFor({ .semaphore = info->pWaitSemaphores[i] });
        }
        if (!families.mix)
        {
            run();
        }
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
        {
            std::lock_guard lock(mutex);
            theLog.commandPools++;
        }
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
            waitForAll.clear();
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

    template <Name name, typename Function>
    std::pair<const std::string, PFN_vkVoidFunction> counted()
    {
        return { name.text, any(&Counted<name, Function>::call) };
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
        { "vkResetEvent", any(&resetEvent) },
        { "vkCmdPipelineBarrier2", any(&cmdPipelineBarrier2) },
        counted<"vkCmdCopyBuffer", PFN_vkCmdCopyBuffer>(),
        counted<"vkCmdCopyBufferToImage", PFN_vkCmdCopyBufferToImage>(),
        counted<"vkCmdCopyImageToBuffer", PFN_vkCmdCopyImageToBuffer>(),
        counted<"vkCmdBlitImage", PFN_vkCmdBlitImage>(),
        counted<"vkCmdDispatch", PFN_vkCmdDispatch>(),
        counted<"vkCmdDispatchIndirect", PFN_vkCmdDispatchIndirect>(),
        counted<"vkCmdBeginRendering", PFN_vkCmdBeginRendering>(),
        counted<"vkCmdBuildAccelerationStructuresKHR", PFN_vkCmdBuildAccelerationStructuresKHR>(),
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
