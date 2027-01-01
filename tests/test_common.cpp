#define GPU_EXPOSE_INTERNAL
#include "test_common.h"

#include "stb_image.h"
#include "stb_image_write.h"

#ifndef NGAPI_METAL
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace test
{
    Args parseArgs(int argc, char** argv)
    {
        // The implementation only requests the validation layer when asked
        // (it costs ~10us per recorded command); the tests always want it —
        // validationFailed() is part of every test's pass criteria. parseArgs
        // runs before gpuCreateInstance in every test, so set it here.
#ifdef _WIN32
        _putenv_s("NGAPI_VALIDATION", "1");
#else
        setenv("NGAPI_VALIDATION", "1", 1);
#endif
#ifdef NGAPI_METAL
        // The same for Metal, which ends the program where the library uses it wrongly.
        setenv("MTL_DEBUG_LAYER", "1", 1);
#endif

        Args a;
        for (int i = 1; i < argc; i++)
        {
            std::string s = argv[i];
            if (s == "--generate")
                a.generate = true;
            else if (s == "--threshold" && i + 1 < argc)
                a.threshold = std::atoi(argv[++i]);
            else if (s == "--device" && i + 1 < argc)
                a.device = static_cast<uint32_t>(std::atoi(argv[++i]));
            else if (s == "--frames" && i + 1 < argc)
                a.frames = static_cast<uint32_t>(std::atoi(argv[++i]));
            else
                std::cerr << "warning: ignoring unknown argument '" << s << "'\n";
        }
        return a;
    }

#ifndef _WIN32
    static void addToList(const char* variable, const std::string& entry)
    {
        const char* before = std::getenv(variable);
        const std::string list = before != nullptr ? before : "";
        if ((":" + list + ":").find(":" + entry + ":") == std::string::npos)
        {
            setenv(variable, (list.empty() ? entry : list + ":" + entry).c_str(), 1);
        }
    }

    void useLayer(const std::string& name, const std::string& directory)
    {
        addToList("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation");
        addToList("VK_INSTANCE_LAYERS", name);
        // The loader ignores the second if there is the first.
        addToList(std::getenv("VK_LAYER_PATH") != nullptr ? "VK_LAYER_PATH" : "VK_ADD_LAYER_PATH", directory);
    }
#endif

    bool writePng(const std::string& path, const Image& img)
    {
        return stbi_write_png(path.c_str(), img.width, img.height, 4, img.rgba.data(), img.width * 4) != 0;
    }

    bool readPng(const std::string& path, Image& out)
    {
        int w, h, channels;
        stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, 4);
        if (!pixels)
            return false;
        out.width = w;
        out.height = h;
        out.rgba.assign(pixels, pixels + static_cast<size_t>(w) * h * 4);
        stbi_image_free(pixels);
        return true;
    }

    Image readbackRGBA8(GpuDevice device, GpuQueue queue, GpuTexture texture, uint32_t width, uint32_t height)
    {
        const size_t bytes = static_cast<size_t>(width) * height * 4;
        uint8_t* readback = static_cast<uint8_t*>(gpuMalloc(device, bytes, MEMORY_READBACK));

        auto semaphore = gpuCreateSemaphore(device, 0);
        auto cmd = gpuStartCommandRecording(queue);
        gpuCopyFromTexture(cmd, gpuHostToDevicePointer(device, readback), texture);
        gpuSubmit(queue, Span<GpuCommandBuffer>(&cmd, 1), semaphore, 1);
        gpuWaitSemaphore(semaphore, 1);

        Image img;
        img.width = static_cast<int>(width);
        img.height = static_cast<int>(height);
        img.rgba.assign(readback, readback + bytes);

        gpuDestroySemaphore(semaphore);
        gpuFree(device, readback);
        return img;
    }

    bool saysFullBarriers(const char* message)
    {
        return std::strstr(message, "NGAPI_FULL_BARRIERS is on") != nullptr;
    }

    // ---- validation capture -------------------------------------------------
    static bool g_validationFailed = false;
#ifdef NGAPI_METAL
    // See parseArgs: there is nothing to capture, as the program ends with the first message.
    void beginValidationCapture()
    {
    }
    void endValidationCapture()
    {
    }
#else
    static VkInstance g_instance = VK_NULL_HANDLE;
    static VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;
    static PFN_vkDestroyDebugUtilsMessengerEXT g_destroyMessenger = nullptr;

    static VKAPI_ATTR VkBool32 VKAPI_CALL validationCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void*)
    {
        if (severity & (VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT))
        {
            g_validationFailed = true;
            std::cerr << "[validation] ";
            if (data && data->pMessageIdName)
                std::cerr << "[" << data->pMessageIdName << "] ";
            std::cerr << (data && data->pMessage ? data->pMessage : "(no message)") << "\n";
        }
        return VK_FALSE;
    }

    // A test that runs without the validation layer passes vacuously:
    // vk-bootstrap silently skips a requested layer that isn't installed. Treat
    // that as a failure unless NGAPI_TEST_ALLOW_NO_VALIDATION is set.
    static void validationUnavailable(const char* reason)
    {
        if (std::getenv("NGAPI_TEST_ALLOW_NO_VALIDATION") != nullptr)
        {
            std::cerr << "warning: " << reason << "; validation is not being captured\n";
            return;
        }
        std::cerr << "FAIL: " << reason << ". Install the Vulkan validation layers, or set "
                  << "NGAPI_TEST_ALLOW_NO_VALIDATION=1 to run without them.\n";
        g_validationFailed = true;
    }

    static bool validationLayerAvailable()
    {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> layers(count);
        vkEnumerateInstanceLayerProperties(&count, layers.data());
        return std::any_of(layers.begin(), layers.end(), [](const VkLayerProperties& layer)
                           { return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0; });
    }

    void beginValidationCapture()
    {
        g_instance = static_cast<VkInstance>(gpuVulkanInstance());

        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(g_instance, "vkCreateDebugUtilsMessengerEXT"));
        g_destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(g_instance, "vkDestroyDebugUtilsMessengerEXT"));

        if (!validationLayerAvailable())
        {
            validationUnavailable("VK_LAYER_KHRONOS_validation is not installed");
            return;
        }
        if (!create)
        {
            validationUnavailable("VK_EXT_debug_utils is unavailable");
            return;
        }

        VkDebugUtilsMessengerCreateInfoEXT info = {};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        info.pfnUserCallback = validationCallback;
        create(g_instance, &info, nullptr, &g_messenger);
    }

    void endValidationCapture()
    {
        if (g_messenger != VK_NULL_HANDLE && g_destroyMessenger != nullptr)
        {
            g_destroyMessenger(g_instance, g_messenger, nullptr);
            g_messenger = VK_NULL_HANDLE;
        }
    }
#endif // NGAPI_METAL

    bool validationFailed()
    {
        return g_validationFailed;
    }

    // ---- golden generation / comparison ------------------------------------
    // The goldens are the software driver's. GPUs are free to filter textures and to round in
    // ways of their own, so theirs differ in single pixels, but hardly in the averages of 8x8
    // blocks. Largest and average difference of those, and what errors would give (0 to 255):
    //                       RX 9070 XT   half a pixel off   blurred      2% darker
    //   graphics            15.4, 0.26   15.3, 1.24         15.4, 0.79   4.9, 0.93
    //   msdf                1.0,  0.01   15.6, 0.79         29.0, 0.47   5.0, 0.21
    // The first finds something missing or wrong in one place, the second what is off all over.
    static constexpr double mostInBlock = 20;
    static constexpr double mostOnAverage = 0.4;

    struct BlockDifference
    {
        double largest = 0;
        double average = 0;
    };

    static BlockDifference compareBlocks(const Image& golden, const Image& actual)
    {
        constexpr int SIZE = 8;
        BlockDifference result;
        int count = 0;
        for (int top = 0; top < actual.height; top += SIZE)
        {
            for (int left = 0; left < actual.width; left += SIZE)
            {
                const int bottom = std::min(top + SIZE, actual.height);
                const int right = std::min(left + SIZE, actual.width);
                for (int c = 0; c < 4; c++)
                {
                    int sum = 0;
                    for (int y = top; y < bottom; y++)
                    {
                        for (int x = left; x < right; x++)
                        {
                            const size_t at = (static_cast<size_t>(y) * actual.width + x) * 4 + c;
                            sum += static_cast<int>(actual.rgba[at]) - static_cast<int>(golden.rgba[at]);
                        }
                    }
                    const double difference = std::abs(static_cast<double>(sum) / ((bottom - top) * (right - left)));
                    result.largest = std::max(result.largest, difference);
                    result.average += difference;
                    count++;
                }
            }
        }
        result.average /= std::max(count, 1);
        return result;
    }

    int finalize(const Args& args, const std::string& name, const Image& actual)
    {
        const std::string goldenPath = std::string(NGAPI_TEST_REFERENCE_DIR) + "/" + name + ".png";

        if (args.generate)
        {
            std::error_code ec;
            std::filesystem::create_directories(NGAPI_TEST_REFERENCE_DIR, ec);
            if (!writePng(goldenPath, actual))
            {
                std::cerr << "FAIL [" << name << "]: could not write golden " << goldenPath << "\n";
                return 1;
            }
            std::cout << "generated golden " << goldenPath << " (" << actual.width << "x" << actual.height << ")\n";
            return 0;
        }

        Image golden;
        if (!readPng(goldenPath, golden))
        {
            std::cerr << "FAIL [" << name << "]: missing golden " << goldenPath << " (run with --generate)\n";
            return 1;
        }
        if (golden.width != actual.width || golden.height != actual.height)
        {
            std::cerr << "FAIL [" << name << "]: size mismatch (golden " << golden.width << "x" << golden.height
                      << " vs actual " << actual.width << "x" << actual.height << ")\n";
            return 1;
        }

        const size_t pixels = static_cast<size_t>(actual.width) * actual.height;
        int maxDiff = 0;
        size_t badPixels = 0;
        Image diff;
        diff.width = actual.width;
        diff.height = actual.height;
        diff.rgba.assign(actual.rgba.size(), 255);

        for (size_t p = 0; p < pixels; p++)
        {
            bool bad = false;
            for (int c = 0; c < 4; c++)
            {
                int d = std::abs(static_cast<int>(actual.rgba[p * 4 + c]) - static_cast<int>(golden.rgba[p * 4 + c]));
                maxDiff = std::max(maxDiff, d);
                if (d > args.threshold)
                    bad = true;
                if (c < 3)
                    diff.rgba[p * 4 + c] = static_cast<uint8_t>(std::min(255, d * 8)); // amplified for visibility
            }
            if (bad)
                badPixels++;
        }

        if (badPixels == 0)
        {
            std::cout << "PASS [" << name << "]: maxDiff=" << maxDiff << " (threshold=" << args.threshold << ")\n";
            return 0;
        }

        const std::string gpu = gpuDeviceDesc(args.device).name;
        if (gpu.find("llvmpipe") == std::string::npos)
        {
            const BlockDifference blocks = compareBlocks(golden, actual);
            const bool alike = blocks.largest <= mostInBlock && blocks.average <= mostOnAverage;
            (alike ? std::cout : std::cerr) << (alike ? "PASS [" : "FAIL [") << name << "]: on " << gpu << ", 8x8 blocks differ by " << blocks.largest
                                            << " at most (limit " << mostInBlock << ") and " << blocks.average << " on average (limit " << mostOnAverage << ")\n";
            if (alike)
            {
                return 0;
            }
        }

        std::cerr << "FAIL [" << name << "]: " << badPixels << "/" << pixels << " pixels exceed threshold "
                  << args.threshold << " (maxDiff=" << maxDiff << ")\n";
        writePng(name + "_actual.png", actual);
        writePng(name + "_diff.png", diff);
        std::cerr << "  wrote " << name << "_actual.png and " << name << "_diff.png\n";
        return 1;
    }
} // namespace test
