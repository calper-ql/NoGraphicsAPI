#pragma once

// What the library and its tests use of VK_KHR_device_fault, as older Vulkan headers don't have it.

#include <vulkan/vulkan_core.h>

constexpr uint32_t DEVICE_FAULT_SINCE = VK_MAKE_API_VERSION(0, 1, 4, 347);

#ifndef VK_KHR_device_fault
#define VK_KHR_DEVICE_FAULT_EXTENSION_NAME "VK_KHR_device_fault"
#define VK_KHR_DEVICE_FAULT_SPEC_VERSION 1

constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR = static_cast<VkStructureType>(1000573000);
constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR = static_cast<VkStructureType>(1000573002);

using VkDeviceFaultAddressInfoKHR = VkDeviceFaultAddressInfoEXT;
using VkDeviceFaultVendorInfoKHR = VkDeviceFaultVendorInfoEXT;

enum VkDeviceFaultFlagBitsKHR
{
    VK_DEVICE_FAULT_FLAG_DEVICE_LOST_KHR = 0x00000001,
    VK_DEVICE_FAULT_FLAG_MEMORY_ADDRESS_KHR = 0x00000002,
    VK_DEVICE_FAULT_FLAG_INSTRUCTION_ADDRESS_KHR = 0x00000004,
    VK_DEVICE_FAULT_FLAG_VENDOR_KHR = 0x00000008,
};
using VkDeviceFaultFlagsKHR = VkFlags;

struct VkPhysicalDeviceFaultFeaturesKHR
{
    VkStructureType sType;
    void* pNext;
    VkBool32 deviceFault;
    VkBool32 deviceFaultVendorBinary;
    VkBool32 deviceFaultReportMasked;
    VkBool32 deviceFaultDeviceLostOnMasked;
};

struct VkDeviceFaultInfoKHR
{
    VkStructureType sType;
    void* pNext;
    VkDeviceFaultFlagsKHR flags;
    uint64_t groupId;
    char description[VK_MAX_DESCRIPTION_SIZE];
    VkDeviceFaultAddressInfoKHR faultAddressInfo;
    VkDeviceFaultAddressInfoKHR instructionAddressInfo;
    VkDeviceFaultVendorInfoKHR vendorInfo;
};

using PFN_vkGetDeviceFaultReportsKHR = VkResult(VKAPI_PTR*)(VkDevice device, uint64_t timeout, uint32_t* pFaultCounts, VkDeviceFaultInfoKHR* pFaultInfo);
#endif // VK_KHR_device_fault
