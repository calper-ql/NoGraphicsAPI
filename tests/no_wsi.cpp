// LD_PRELOAD shim: hides every surface extension from vk-bootstrap, as on a
// headless host whose Vulkan loader or driver has no window-system support.
// vk-bootstrap finds the loader with dlsym, so that is what gets wrapped.
#include <dlfcn.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
    PFN_vkGetInstanceProcAddr realGetInstanceProcAddr = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties realEnumerate = nullptr;

    VKAPI_ATTR VkResult VKAPI_CALL enumerate(const char* layer, uint32_t* count, VkExtensionProperties* properties)
    {
        uint32_t total = 0;
        VkResult result = realEnumerate(layer, &total, nullptr);
        if (result != VK_SUCCESS)
        {
            return result;
        }
        std::vector<VkExtensionProperties> all(total);
        result = realEnumerate(layer, &total, all.data());
        if (result != VK_SUCCESS)
        {
            return result;
        }

        std::vector<VkExtensionProperties> kept;
        for (uint32_t i = 0; i < total; i++)
        {
            if (std::strstr(all[i].extensionName, "surface") == nullptr)
            {
                kept.push_back(all[i]);
            }
        }
        if (properties == nullptr)
        {
            if (kept.size() < total)
            {
                std::fprintf(stderr, "no_wsi: hid %zu surface extensions\n", total - kept.size());
            }
            *count = static_cast<uint32_t>(kept.size());
            return VK_SUCCESS;
        }
        const uint32_t written = *count < kept.size() ? *count : static_cast<uint32_t>(kept.size());
        std::copy_n(kept.begin(), written, properties);
        *count = written;
        return written < kept.size() ? VK_INCOMPLETE : VK_SUCCESS;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name)
    {
        PFN_vkVoidFunction function = realGetInstanceProcAddr(instance, name);
        if (function != nullptr && std::strcmp(name, "vkEnumerateInstanceExtensionProperties") == 0)
        {
            realEnumerate = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(function);
            return reinterpret_cast<PFN_vkVoidFunction>(&enumerate);
        }
        return function;
    }
} // namespace

extern "C" void* dlsym(void* handle, const char* name) noexcept
{
    // A sanitizer calls this while it starts up, when next to nothing works yet: not even strcmp,
    // or the lock of a static that is initialized here.
    using Dlsym = void* (*)(void*, const char*);
    static std::atomic<Dlsym> realDlsym = nullptr;
    if (realDlsym == nullptr)
    {
#if defined(__aarch64__)
        realDlsym = reinterpret_cast<Dlsym>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17"));
#else
        realDlsym = reinterpret_cast<Dlsym>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5"));
#endif
    }
    void* symbol = realDlsym.load()(handle, name);
    if (handle == RTLD_NEXT || handle == RTLD_DEFAULT)
    {
        return symbol;
    }

    // Only the loader's: the loader itself looks this name up in the layers.
    Dl_info info = {};
    if (symbol != nullptr && std::strcmp(name, "vkGetInstanceProcAddr") == 0 &&
        dladdr(symbol, &info) != 0 && std::strstr(info.dli_fname, "libvulkan.so") != nullptr)
    {
        realGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(symbol);
        return reinterpret_cast<void*>(&getInstanceProcAddr);
    }
    return symbol;
}
