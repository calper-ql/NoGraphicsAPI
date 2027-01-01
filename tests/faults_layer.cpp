// A Vulkan layer that makes calls fail when a test says so (Faults), as they seldom do by
// themselves. Below the validation layer, which then checks what the library does next.
// For one instance at a time. Its devices are all of the same GPU, and the newest one is tested.
#include "faults_layer.h"

#include "DeviceFault.h"

#include <vulkan/vk_layer.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace
{
    Faults faults;
    PFN_vkGetInstanceProcAddr nextInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr nextDeviceProcAddr = nullptr;
    VkInstance theInstance = VK_NULL_HANDLE;
    std::vector<VkDevice> devices; // the newest last
    std::mutex memorySizesMutex;
    std::map<VkDeviceMemory, VkDeviceSize> memorySizes; // for `faults.memoryLeft`
    struct Mark
    {
        uint32_t* at;
        uint32_t value;
    };
    std::mutex marksMutex;
    std::map<VkCommandBuffer, std::vector<Mark>> marks;
    std::map<VkBuffer, std::pair<VkDeviceMemory, VkDeviceSize>> boundTo; // for where the CPU has what is marked
    std::map<VkDeviceMemory, uint8_t*> mapped;
    bool tellsFaults = false; // the newest device was created with VK_EXT_device_fault and its feature
    uint32_t reported = 0;    // how many of the faults it told, with VK_KHR_device_fault

    template <typename Function>
    Function nextInstance(const char* name)
    {
        return reinterpret_cast<Function>(nextInstanceProcAddr(theInstance, name));
    }

    template <typename Function>
    Function nextDevice(const char* name)
    {
        return reinterpret_cast<Function>(nextDeviceProcAddr(devices.back(), name)); // the same for each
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
        faults.validation = std::any_of(info->ppEnabledLayerNames, info->ppEnabledLayerNames + info->enabledLayerCount, [](const char* layer)
                                        { return std::strcmp(layer, "VK_LAYER_KHRONOS_validation") == 0; });
        if (faults.createInstance != VK_SUCCESS)
        {
            return faults.createInstance;
        }
        auto link = findLink<VkLayerInstanceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
        nextInstanceProcAddr = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;
        const auto next = reinterpret_cast<PFN_vkCreateInstance>(nextInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
        const VkResult result = next(info, allocator, instance);
        theInstance = *instance;
        return result;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device)
    {
        if (faults.createDevice != VK_SUCCESS)
        {
            return faults.createDevice;
        }
        auto link = findLink<VkLayerDeviceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
        const PFN_vkGetInstanceProcAddr instanceProcAddr = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        nextDeviceProcAddr = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
        link->u.pLayerInfo = link->u.pLayerInfo->pNext;
        // Without what only this layer has. The chain is as it was afterwards.
        VkDeviceCreateInfo changed = *info;
        std::vector<const char*> extensions(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
        const auto remove = [&](const char* name)
        {
            return std::erase_if(extensions, [&](const char* extension)
                                 { return std::strcmp(extension, name) == 0; }) != 0;
        };
        if (faults.bufferMarkers)
        {
            remove(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        }
        if (faults.memoryBudget)
        {
            remove(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        }
        const bool withFaults = faults.faultExtension && remove(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        const bool withReports = faults.reportExtension && remove(VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
        tellsFaults = faults.reports = false;
        reported = 0;
        std::vector<std::pair<VkBaseOutStructure*, VkBaseOutStructure*>> removed; // with what was before each
        for (auto before = reinterpret_cast<VkBaseOutStructure*>(&changed); before->pNext != nullptr;)
        {
            VkBaseOutStructure* const next = before->pNext;
            const bool ofFaults = next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT && withFaults;
            const bool ofReports = next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR && withReports;
            if (!ofFaults && !ofReports)
            {
                before = next;
                continue;
            }
            if (ofFaults)
            {
                tellsFaults = reinterpret_cast<VkPhysicalDeviceFaultFeaturesEXT*>(next)->deviceFault;
            }
            else
            {
                // Without the second it needn't tell about a crash that it took care of itself.
                const auto features = reinterpret_cast<VkPhysicalDeviceFaultFeaturesKHR*>(next);
                faults.reports = features->deviceFault && features->deviceFaultReportMasked;
            }
            removed.emplace_back(before, next);
            before->pNext = next->pNext;
        }
        changed.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        changed.ppEnabledExtensionNames = extensions.data();
        const VkResult result = reinterpret_cast<PFN_vkCreateDevice>(instanceProcAddr(theInstance, "vkCreateDevice"))(physicalDevice, &changed, allocator, device);
        for (auto last = removed.rbegin(); last != removed.rend(); ++last)
        {
            last->first->pNext = last->second;
        }
        if (result == VK_SUCCESS)
        {
            devices.push_back(*device);
        }
        return result;
    }

    VKAPI_ATTR void VKAPI_CALL destroyDevice(VkDevice device, const VkAllocationCallbacks* allocator)
    {
        if (device != VK_NULL_HANDLE)
        {
            const auto next = nextDevice<PFN_vkDestroyDevice>("vkDestroyDevice");
            std::erase(devices, device);
            next(device, allocator);
        }
    }

    VKAPI_ATTR void VKAPI_CALL deviceFeatures(VkPhysicalDevice device, VkPhysicalDeviceFeatures2* features)
    {
        nextInstance<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2")(device, features);
        for (auto next = static_cast<VkBaseOutStructure*>(features->pNext); next != nullptr; next = next->pNext)
        {
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT && faults.faultExtension)
            {
                reinterpret_cast<VkPhysicalDeviceFaultFeaturesEXT*>(next)->deviceFault = faults.faultFeature;
            }
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR && faults.reportExtension)
            {
                const auto reports = reinterpret_cast<VkPhysicalDeviceFaultFeaturesKHR*>(next);
                reports->deviceFault = reports->deviceFaultReportMasked = faults.reportFeature;
            }
        }
    }

    // Without the extension it is 1 byte, which the library then mustn't ask for.
    VKAPI_ATTR void VKAPI_CALL memoryProperties(VkPhysicalDevice device, VkPhysicalDeviceMemoryProperties2* properties)
    {
        nextInstance<PFN_vkGetPhysicalDeviceMemoryProperties2>("vkGetPhysicalDeviceMemoryProperties2")(device, properties);
        for (auto next = static_cast<VkBaseOutStructure*>(properties->pNext); next != nullptr; next = next->pNext)
        {
            if (next->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT)
            {
                continue;
            }
            const auto budget = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(next);
            for (uint32_t i = 0; i < properties->memoryProperties.memoryHeapCount; i++)
            {
                const bool video = properties->memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
                budget->heapBudget[i] = faults.memoryBudget ? faults.heapBudget[video ? 0 : 1] : 1;
                budget->heapUsage[i] = faults.memoryBudget ? faults.heapUsage : 0;
            }
        }
    }

    VKAPI_ATTR VkResult VKAPI_CALL getFaultInfo(VkDevice, VkDeviceFaultCountsEXT* counts, VkDeviceFaultInfoEXT* info)
    {
        if (!tellsFaults)
        {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const uint32_t vendorCount = faults.vendorDescription != nullptr ? 1 : 0;
        if (info == nullptr)
        {
            counts->addressInfoCount = faults.addressCount;
            counts->vendorInfoCount = vendorCount;
            counts->vendorBinarySize = faults.dumpSize;
            return VK_SUCCESS;
        }
        if (faults.getFaultInfo != VK_SUCCESS)
        {
            return faults.getFaultInfo;
        }
        std::strncpy(info->description, faults.description, sizeof(info->description) - 1);
        if (faults.dumpSize > 0)
        {
            std::memset(info->pVendorBinaryData, 0xAB, faults.dumpSize);
        }
        const bool all = counts->addressInfoCount >= faults.addressCount && counts->vendorInfoCount >= vendorCount;
        counts->addressInfoCount = std::min(counts->addressInfoCount, faults.addressCount);
        counts->vendorInfoCount = std::min(counts->vendorInfoCount, vendorCount);
        std::copy_n(faults.addresses, counts->addressInfoCount, info->pAddressInfos);
        if (counts->vendorInfoCount > 0)
        {
            std::strncpy(info->pVendorInfos->description, faults.vendorDescription, sizeof(info->pVendorInfos->description) - 1);
        }
        return all ? VK_SUCCESS : VK_INCOMPLETE;
    }

    // Each fault once, and at the end the loss of the device. What a report doesn't have isn't zero.
    VKAPI_ATTR VkResult VKAPI_CALL getFaultReports(VkDevice, uint64_t timeout, uint32_t* count, VkDeviceFaultInfoKHR* infos)
    {
        if (!faults.reports || timeout != 0) // it would wait, for ever if there is none
        {
            return VK_ERROR_UNKNOWN;
        }
        if (faults.getFaultInfo != VK_SUCCESS)
        {
            return faults.getFaultInfo;
        }
        const bool says = faults.description[0] != '\0' || faults.vendorDescription != nullptr;
        const uint32_t left = faults.addressCount + (says ? 1 : 0) - reported;
        if (left == 0)
        {
            return VK_TIMEOUT; // with the count as it was, as RADV does
        }
        const uint32_t given = infos != nullptr ? std::min(*count, left) : left;
        *count = given;
        for (uint32_t i = 0; i < given && infos != nullptr; i++, reported++)
        {
            VkDeviceFaultInfoKHR& info = infos[i];
            if (info.sType != VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR || info.pNext != nullptr)
            {
                return VK_ERROR_UNKNOWN;
            }
            const VkDeviceFaultAddressInfoKHR notSet = { VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT, 0xBAD, 1 };
            info.flags = 0;
            info.groupId = 1;
            info.faultAddressInfo = info.instructionAddressInfo = notSet;
            std::strcpy(info.description, "");
            std::strcpy(info.vendorInfo.description, "not set");
            if (reported < faults.addressCount)
            {
                const VkDeviceFaultAddressInfoEXT& address = faults.addresses[reported];
                const bool isInstruction = address.addressType >= VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT;
                info.flags = isInstruction ? VK_DEVICE_FAULT_FLAG_INSTRUCTION_ADDRESS_KHR : VK_DEVICE_FAULT_FLAG_MEMORY_ADDRESS_KHR;
                (isInstruction ? info.instructionAddressInfo : info.faultAddressInfo) = address;
                continue;
            }
            info.flags = VK_DEVICE_FAULT_FLAG_DEVICE_LOST_KHR;
            std::strncpy(info.description, faults.description, sizeof(info.description) - 1);
            if (faults.vendorDescription != nullptr)
            {
                info.flags |= VK_DEVICE_FAULT_FLAG_VENDOR_KHR;
                std::strncpy(info.vendorInfo.description, faults.vendorDescription, sizeof(info.vendorInfo.description) - 1);
            }
        }
        return given < left ? VK_INCOMPLETE : VK_SUCCESS;
    }

    VKAPI_ATTR VkDeviceAddress VKAPI_CALL bufferAddress(VkDevice device, const VkBufferDeviceAddressInfo* info)
    {
        const VkDeviceAddress address = nextDevice<PFN_vkGetBufferDeviceAddress>("vkGetBufferDeviceAddress")(device, info) + faults.addressOffset;
        faults.lastBuffer = address;
        return address;
    }

    VKAPI_ATTR VkResult VKAPI_CALL deviceExtensions(VkPhysicalDevice device, const char* layer, uint32_t* count, VkExtensionProperties* properties)
    {
        const auto next = nextInstance<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
        if (layer != nullptr)
        {
            return next(device, layer, count, properties);
        }
        uint32_t total = 0;
        next(device, nullptr, &total, nullptr);
        std::vector<VkExtensionProperties> all(total);
        next(device, nullptr, &total, all.data());
        // Without the driver's own of those that this layer has.
        std::erase_if(all, [](const VkExtensionProperties& extension)
                      {
                          const auto is = [&](const char* name)
                          { return name != nullptr && std::strcmp(extension.extensionName, name) == 0; };
                          return is(faults.missingExtension) || is(VK_EXT_DEVICE_FAULT_EXTENSION_NAME) || is(VK_KHR_DEVICE_FAULT_EXTENSION_NAME) || is(VK_AMD_BUFFER_MARKER_EXTENSION_NAME) || is(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME); });
        if (faults.faultExtension)
        {
            all.push_back({ VK_EXT_DEVICE_FAULT_EXTENSION_NAME, VK_EXT_DEVICE_FAULT_SPEC_VERSION });
        }
        if (faults.reportExtension)
        {
            all.push_back({ VK_KHR_DEVICE_FAULT_EXTENSION_NAME, VK_KHR_DEVICE_FAULT_SPEC_VERSION });
        }
        if (faults.bufferMarkers)
        {
            all.push_back({ VK_AMD_BUFFER_MARKER_EXTENSION_NAME, VK_AMD_BUFFER_MARKER_SPEC_VERSION });
        }
        if (faults.memoryBudget)
        {
            all.push_back({ VK_EXT_MEMORY_BUDGET_EXTENSION_NAME, VK_EXT_MEMORY_BUDGET_SPEC_VERSION });
        }
        const uint32_t kept = static_cast<uint32_t>(all.size());
        *count = properties != nullptr ? std::min(*count, kept) : kept;
        if (properties != nullptr)
        {
            std::copy_n(all.begin(), *count, properties);
        }
        return *count < kept ? VK_INCOMPLETE : VK_SUCCESS;
    }

    VKAPI_ATTR VkResult VKAPI_CALL surfaceCapabilities(VkPhysicalDevice device, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* capabilities)
    {
        const VkResult result = nextInstance<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")(device, surface, capabilities);
        if (faults.minimizedAfter != UINT32_MAX && faults.minimizedAfter > 0)
        {
            faults.minimizedAfter--;
        }
        else if (faults.minimized || faults.minimizedAfter == 0)
        {
            capabilities->currentExtent = capabilities->minImageExtent = capabilities->maxImageExtent = { 0, 0 };
        }
        else if (faults.size.width != 0)
        {
            const bool known = faults.size.width != UINT32_MAX;
            capabilities->currentExtent = faults.size;
            capabilities->minImageExtent = known ? faults.size : VkExtent2D{ 1, 1 };
            capabilities->maxImageExtent = known ? faults.size : VkExtent2D{ 16384, 16384 };
        }
        return result;
    }

    // Counts what is created, for `faults.creations`.
    bool outOfMemory()
    {
        if (faults.creations == UINT32_MAX)
        {
            return false;
        }
        return faults.creations == 0 || faults.creations-- == 0;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createSampler(VkDevice device, const VkSamplerCreateInfo* info, const VkAllocationCallbacks* allocator, VkSampler* result)
    {
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkCreateSampler>("vkCreateSampler")(device, info, allocator, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* result)
    {
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(device, info, allocator, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createPipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo* info, const VkAllocationCallbacks* allocator, VkPipelineLayout* result)
    {
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(device, info, allocator, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks* allocator, VkShaderModule* result)
    {
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkCreateShaderModule>("vkCreateShaderModule")(device, info, allocator, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createBuffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* result)
    {
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkCreateBuffer>("vkCreateBuffer")(device, info, allocator, result);
    }

    VKAPI_ATTR VkResult VKAPI_CALL allocateMemory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* result)
    {
        std::lock_guard lock(memorySizesMutex);
        if (outOfMemory() || info->allocationSize > faults.memoryLeft)
        {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        const VkResult allocated = nextDevice<PFN_vkAllocateMemory>("vkAllocateMemory")(device, info, allocator, result);
        if (allocated == VK_SUCCESS)
        {
            faults.memoryLeft -= info->allocationSize;
            memorySizes[*result] = info->allocationSize;
        }
        return allocated;
    }

    VKAPI_ATTR void VKAPI_CALL freeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator)
    {
        std::lock_guard lock(memorySizesMutex);
        if (const auto size = memorySizes.find(memory); size != memorySizes.end())
        {
            faults.memoryLeft += size->second;
            memorySizes.erase(size);
        }
        nextDevice<PFN_vkFreeMemory>("vkFreeMemory")(device, memory, allocator);
    }

    VKAPI_ATTR VkResult VKAPI_CALL bindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
    {
        {
            std::lock_guard lock(marksMutex);
            boundTo[buffer] = { memory, offset };
        }
        return outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkBindBufferMemory>("vkBindBufferMemory")(device, buffer, memory, offset);
    }

    VKAPI_ATTR VkResult VKAPI_CALL mapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** result)
    {
        const VkResult mapping = outOfMemory() ? VK_ERROR_OUT_OF_DEVICE_MEMORY : nextDevice<PFN_vkMapMemory>("vkMapMemory")(device, memory, offset, size, flags, result);
        if (mapping == VK_SUCCESS)
        {
            std::lock_guard lock(marksMutex);
            mapped[memory] = static_cast<uint8_t*>(*result) - offset;
        }
        return mapping;
    }

    VKAPI_ATTR VkResult VKAPI_CALL createComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
    {
        if (faults.createPipelines != VK_SUCCESS || outOfMemory())
        {
            std::fill_n(pipelines, count, VkPipeline(VK_NULL_HANDLE));
            return faults.createPipelines != VK_SUCCESS ? faults.createPipelines : VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        return nextDevice<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(device, cache, count, infos, allocator, pipelines);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
    {
        if (faults.createPipelines != VK_SUCCESS)
        {
            std::fill_n(pipelines, count, VkPipeline(VK_NULL_HANDLE));
            return faults.createPipelines;
        }
        return nextDevice<PFN_vkCreateGraphicsPipelines>("vkCreateGraphicsPipelines")(device, cache, count, infos, allocator, pipelines);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createSemaphore(VkDevice device, const VkSemaphoreCreateInfo* info, const VkAllocationCallbacks* allocator, VkSemaphore* semaphore)
    {
        if (faults.createSemaphore != VK_SUCCESS || outOfMemory())
        {
            return faults.createSemaphore != VK_SUCCESS ? faults.createSemaphore : VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        return nextDevice<PFN_vkCreateSemaphore>("vkCreateSemaphore")(device, info, allocator, semaphore);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createAccelerationStructure(VkDevice device, const VkAccelerationStructureCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkAccelerationStructureKHR* structure)
    {
        return faults.createAccelerationStructure != VK_SUCCESS ? faults.createAccelerationStructure : nextDevice<PFN_vkCreateAccelerationStructureKHR>("vkCreateAccelerationStructureKHR")(device, info, allocator, structure);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain)
    {
        faults.swapchainsCreated++;
        return faults.createSwapchain != VK_SUCCESS ? faults.createSwapchain : nextDevice<PFN_vkCreateSwapchainKHR>("vkCreateSwapchainKHR")(device, info, allocator, swapchain);
    }

    VKAPI_ATTR VkResult VKAPI_CALL acquireNextImage(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore, VkFence fence, uint32_t* index)
    {
        if (faults.outOfDate > 0)
        {
            faults.outOfDate--;
            return VK_ERROR_OUT_OF_DATE_KHR;
        }
        if (faults.acquireNextImage != VK_SUCCESS)
        {
            *index = 12345; // which isn't one: it is undefined then
            return faults.acquireNextImage;
        }
        return nextDevice<PFN_vkAcquireNextImageKHR>("vkAcquireNextImageKHR")(device, swapchain, timeout, semaphore, fence, index);
    }

    VKAPI_ATTR VkResult VKAPI_CALL createCommandPool(VkDevice device, const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks* allocator, VkCommandPool* pool)
    {
        return faults.createCommandPool != VK_SUCCESS ? faults.createCommandPool : nextDevice<PFN_vkCreateCommandPool>("vkCreateCommandPool")(device, info, allocator, pool);
    }

    VKAPI_ATTR VkResult VKAPI_CALL allocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* commandBuffers)
    {
        if (faults.allocateCommandBuffers != VK_SUCCESS)
        {
            std::fill_n(commandBuffers, info->commandBufferCount, VkCommandBuffer(VK_NULL_HANDLE));
            return faults.allocateCommandBuffers;
        }
        return nextDevice<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(device, info, commandBuffers);
    }

    VKAPI_ATTR VkResult VKAPI_CALL beginCommandBuffer(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* info)
    {
        {
            std::lock_guard lock(marksMutex);
            marks.erase(commandBuffer);
        }
        return faults.beginCommandBuffer != VK_SUCCESS ? faults.beginCommandBuffer : nextDevice<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commandBuffer, info);
    }

    VKAPI_ATTR void VKAPI_CALL cmdWriteBufferMarker2(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage, VkBuffer buffer, VkDeviceSize offset, uint32_t value)
    {
        std::lock_guard lock(marksMutex);
        const auto& [memory, at] = boundTo.at(buffer);
        if (stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) // or else it doesn't tell that all is done
        {
            marks[commandBuffer].push_back({ reinterpret_cast<uint32_t*>(mapped.at(memory) + at + offset), value });
        }
    }

    VKAPI_ATTR VkResult VKAPI_CALL queueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* infos, VkFence fence)
    {
        // Also when it fails: that is told late, of work that was running.
        for (uint32_t i = 0; i < count && faults.bufferMarkers; i++)
        {
            std::lock_guard lock(marksMutex);
            for (uint32_t j = 0; j < infos[i].commandBufferInfoCount; j++)
            {
                for (const Mark& mark : marks[infos[i].pCommandBufferInfos[j].commandBuffer])
                {
                    if (faults.marksLeft > 0)
                    {
                        *mark.at = mark.value;
                        faults.marksLeft -= faults.marksLeft != UINT32_MAX ? 1 : 0;
                    }
                }
            }
        }
        return faults.queueSubmit != VK_SUCCESS ? faults.queueSubmit : nextDevice<PFN_vkQueueSubmit2>("vkQueueSubmit2")(queue, count, infos, fence);
    }

    VKAPI_ATTR VkResult VKAPI_CALL queuePresent(VkQueue queue, const VkPresentInfoKHR* info)
    {
        faults.presents++;
        const VkResult result = nextDevice<PFN_vkQueuePresentKHR>("vkQueuePresentKHR")(queue, info);
        return faults.queuePresent != VK_SUCCESS ? faults.queuePresent : result;
    }

    VKAPI_ATTR VkResult VKAPI_CALL waitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout)
    {
        faults.semaphoreCalls++;
        return faults.waitSemaphores != VK_SUCCESS ? faults.waitSemaphores : nextDevice<PFN_vkWaitSemaphores>("vkWaitSemaphores")(device, info, timeout);
    }

    VKAPI_ATTR VkResult VKAPI_CALL semaphoreValue(VkDevice device, VkSemaphore semaphore, uint64_t* value)
    {
        faults.semaphoreCalls++;
        const VkResult result = nextDevice<PFN_vkGetSemaphoreCounterValue>("vkGetSemaphoreCounterValue")(device, semaphore, value);
        *value = faults.nothingDone ? 0 : *value;
        return result;
    }

    VKAPI_ATTR void VKAPI_CALL cmdSetEvent(VkCommandBuffer commandBuffer, VkEvent event, VkPipelineStageFlags stages)
    {
        if (!faults.cutShort)
        {
            nextDevice<PFN_vkCmdSetEvent>("vkCmdSetEvent")(commandBuffer, event, stages);
        }
    }

    VKAPI_ATTR VkResult VKAPI_CALL deviceWaitIdle(VkDevice device)
    {
        faults.idleWaits++;
        return nextDevice<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(device);
    }

    VKAPI_ATTR VkResult VKAPI_CALL setObjectName(VkDevice device, const VkDebugUtilsObjectNameInfoEXT* info)
    {
        std::strncpy(faults.objectName, info->pObjectName, sizeof(faults.objectName) - 1);
        const auto next = nextDevice<PFN_vkSetDebugUtilsObjectNameEXT>("vkSetDebugUtilsObjectNameEXT");
        return next != nullptr ? next(device, info) : VK_SUCCESS;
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
        { "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", any(&surfaceCapabilities) },
        { "vkGetPhysicalDeviceFeatures2", any(&deviceFeatures) },
        { "vkGetPhysicalDeviceFeatures2KHR", any(&deviceFeatures) },
        { "vkGetPhysicalDeviceMemoryProperties2", any(&memoryProperties) },
        { "vkGetPhysicalDeviceMemoryProperties2KHR", any(&memoryProperties) },
    };
    const std::map<std::string, PFN_vkVoidFunction> deviceFunctions = {
        { "vkGetDeviceProcAddr", any(&getDeviceProcAddr) },
        { "vkDestroyDevice", any(&destroyDevice) },
        { "vkCreateSampler", any(&createSampler) },
        { "vkCreateDescriptorSetLayout", any(&createDescriptorSetLayout) },
        { "vkCreatePipelineLayout", any(&createPipelineLayout) },
        { "vkCreateShaderModule", any(&createShaderModule) },
        { "vkCreateBuffer", any(&createBuffer) },
        { "vkAllocateMemory", any(&allocateMemory) },
        { "vkFreeMemory", any(&freeMemory) },
        { "vkBindBufferMemory", any(&bindBufferMemory) },
        { "vkMapMemory", any(&mapMemory) },
        { "vkCreateComputePipelines", any(&createComputePipelines) },
        { "vkCreateGraphicsPipelines", any(&createGraphicsPipelines) },
        { "vkCreateSemaphore", any(&createSemaphore) },
        { "vkCreateAccelerationStructureKHR", any(&createAccelerationStructure) },
        { "vkCreateSwapchainKHR", any(&createSwapchain) },
        { "vkAcquireNextImageKHR", any(&acquireNextImage) },
        { "vkCreateCommandPool", any(&createCommandPool) },
        { "vkAllocateCommandBuffers", any(&allocateCommandBuffers) },
        { "vkBeginCommandBuffer", any(&beginCommandBuffer) },
        { "vkCmdWriteBufferMarker2AMD", any(&cmdWriteBufferMarker2) },
        { "vkQueueSubmit2", any(&queueSubmit2) },
        { "vkQueueSubmit2KHR", any(&queueSubmit2) },
        { "vkQueuePresentKHR", any(&queuePresent) },
        { "vkGetSemaphoreCounterValue", any(&semaphoreValue) },
        { "vkGetSemaphoreCounterValueKHR", any(&semaphoreValue) },
        { "vkWaitSemaphores", any(&waitSemaphores) },
        { "vkWaitSemaphoresKHR", any(&waitSemaphores) },
        { "vkCmdSetEvent", any(&cmdSetEvent) },
        { "vkDeviceWaitIdle", any(&deviceWaitIdle) },
        { "vkSetDebugUtilsObjectNameEXT", any(&setObjectName) },
        { "vkGetBufferDeviceAddress", any(&bufferAddress) },
        { "vkGetBufferDeviceAddressKHR", any(&bufferAddress) },
        { "vkGetDeviceFaultInfoEXT", any(&getFaultInfo) },
        { "vkGetDeviceFaultReportsKHR", any(&getFaultReports) },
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

extern "C" __attribute__((visibility("default"))) Faults* faultsLayerFaults()
{
    return &faults;
}

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* interface)
{
    interface->loaderLayerInterfaceVersion = 2;
    interface->pfnGetInstanceProcAddr = &getInstanceProcAddr;
    interface->pfnGetDeviceProcAddr = &getDeviceProcAddr;
    interface->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
