// A Vulkan layer that has the driver ask for textures' memory at multiples of 64 KB, as AMD's
// GPUs do. The software driver CI runs on is content with much less, so a gpuMalloc without a
// texture's alignment went unnoticed. ci-run.sh has every test and sample use this layer, below
// the validation layer, which then checks what the library does with the memory.
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>

namespace
{
    constexpr VkDeviceSize ALIGNMENT = 65536;

    std::mutex mutex;
    std::map<void*, std::pair<VkInstance, PFN_vkGetInstanceProcAddr>> instances; // by dispatchKey
    std::map<void*, PFN_vkGetDeviceProcAddr> devices;

    // The same for a device and its queues, for an instance and its physical devices.
    void* dispatchKey(void* handle)
    {
        return *static_cast<void**>(handle);
    }

    template <typename Function>
    Function nextDevice(VkDevice device, const char* name)
    {
        PFN_vkGetDeviceProcAddr next = nullptr;
        {
            std::lock_guard lock(mutex); // not while the loader takes a lock of its own
            next = devices.at(dispatchKey(device));
        }
        return reinterpret_cast<Function>(next(device, name));
    }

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
        const PFN_vkGetInstanceProcAddr next = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;
        const VkResult result = reinterpret_cast<PFN_vkCreateInstance>(next(VK_NULL_HANDLE, "vkCreateInstance"))(info, allocator, instance);
        if (result == VK_SUCCESS)
        {
            std::lock_guard lock(mutex);
            instances[dispatchKey(*instance)] = { *instance, next };
        }
        return result;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device)
    {
        auto link = findLink<VkLayerDeviceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
        const PFN_vkGetInstanceProcAddr instanceProcAddr = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        const PFN_vkGetDeviceProcAddr next = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;
        VkInstance instance = VK_NULL_HANDLE;
        {
            std::lock_guard lock(mutex);
            instance = instances.at(dispatchKey(physicalDevice)).first;
        }
        const VkResult result = reinterpret_cast<PFN_vkCreateDevice>(instanceProcAddr(instance, "vkCreateDevice"))(physicalDevice, info, allocator, device);
        if (result == VK_SUCCESS)
        {
            std::lock_guard lock(mutex);
            devices[dispatchKey(*device)] = next;
        }
        return result;
    }

    // Not the size too: textures one after another would then be aligned by luck.
    void align(VkMemoryRequirements* requirements)
    {
        requirements->alignment = std::max(requirements->alignment, ALIGNMENT);
    }

    VKAPI_ATTR void VKAPI_CALL imageMemoryRequirements(VkDevice device, VkImage image, VkMemoryRequirements* requirements)
    {
        nextDevice<PFN_vkGetImageMemoryRequirements>(device, "vkGetImageMemoryRequirements")(device, image, requirements);
        align(requirements);
    }

    VKAPI_ATTR void VKAPI_CALL imageMemoryRequirements2(VkDevice device, const VkImageMemoryRequirementsInfo2* info, VkMemoryRequirements2* requirements)
    {
        nextDevice<PFN_vkGetImageMemoryRequirements2>(device, "vkGetImageMemoryRequirements2")(device, info, requirements);
        align(&requirements->memoryRequirements);
    }

    VKAPI_ATTR void VKAPI_CALL deviceImageMemoryRequirements(VkDevice device, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* requirements)
    {
        nextDevice<PFN_vkGetDeviceImageMemoryRequirements>(device, "vkGetDeviceImageMemoryRequirements")(device, info, requirements);
        align(&requirements->memoryRequirements);
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name);
    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name);

    PFN_vkVoidFunction find(const char* name)
    {
        const std::pair<const char*, PFN_vkVoidFunction> functions[] = {
            { "vkGetInstanceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&getInstanceProcAddr) },
            { "vkCreateInstance", reinterpret_cast<PFN_vkVoidFunction>(&createInstance) },
            { "vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(&createDevice) },
            { "vkGetDeviceProcAddr", reinterpret_cast<PFN_vkVoidFunction>(&getDeviceProcAddr) },
            { "vkGetImageMemoryRequirements", reinterpret_cast<PFN_vkVoidFunction>(&imageMemoryRequirements) },
            { "vkGetImageMemoryRequirements2", reinterpret_cast<PFN_vkVoidFunction>(&imageMemoryRequirements2) },
            { "vkGetImageMemoryRequirements2KHR", reinterpret_cast<PFN_vkVoidFunction>(&imageMemoryRequirements2) },
            { "vkGetDeviceImageMemoryRequirements", reinterpret_cast<PFN_vkVoidFunction>(&deviceImageMemoryRequirements) },
            { "vkGetDeviceImageMemoryRequirementsKHR", reinterpret_cast<PFN_vkVoidFunction>(&deviceImageMemoryRequirements) },
        };
        for (const auto& [known, function] : functions)
        {
            if (std::strcmp(known, name) == 0)
            {
                return function;
            }
        }
        return nullptr;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name)
    {
        if (const PFN_vkVoidFunction function = find(name))
        {
            return function;
        }
        std::lock_guard lock(mutex);
        return instance != VK_NULL_HANDLE ? instances.at(dispatchKey(instance)).second(instance, name) : nullptr;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name)
    {
        if (const PFN_vkVoidFunction function = find(name))
        {
            return function;
        }
        std::lock_guard lock(mutex);
        return devices.at(dispatchKey(device))(device, name);
    }
} // namespace

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* interface)
{
    interface->loaderLayerInterfaceVersion = 2;
    interface->pfnGetInstanceProcAddr = &getInstanceProcAddr;
    interface->pfnGetDeviceProcAddr = &getDeviceProcAddr;
    interface->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
