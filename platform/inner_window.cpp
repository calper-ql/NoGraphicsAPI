#include "inner_window.h"

#ifdef NGAPI_WAYLAND
#include <wayland-client.h>
#include <vulkan/vulkan_wayland.h>

#include <algorithm>
#include <cstring>
#endif
#ifdef NGAPI_X11
#include <X11/Xlib.h>
#include <vulkan/vulkan_xlib.h>
#endif

namespace ngapi
{
    struct InnerWindow
    {
        NativeWindow native; // its own, but the display is the parent's
#ifdef NGAPI_WAYLAND
        wl_subsurface* subsurface = nullptr;
#endif
    };

#ifdef NGAPI_WAYLAND
    struct WaylandGlobals
    {
        wl_compositor* compositor = nullptr;
        wl_subcompositor* subcompositor = nullptr;
    };

    static void onGlobal(void* data, wl_registry* registry, uint32_t name, const char* interface, uint32_t version)
    {
        auto* globals = static_cast<WaylandGlobals*>(data);
        if (std::strcmp(interface, wl_compositor_interface.name) == 0)
        {
            globals->compositor = static_cast<wl_compositor*>(wl_registry_bind(registry, name, &wl_compositor_interface, std::min(version, 4u)));
        }
        else if (std::strcmp(interface, wl_subcompositor_interface.name) == 0)
        {
            globals->subcompositor = static_cast<wl_subcompositor*>(wl_registry_bind(registry, name, &wl_subcompositor_interface, 1));
        }
    }

    static void onGlobalRemove(void*, wl_registry*, uint32_t)
    {
    }

    static bool createSubsurface(InnerWindow* window, wl_surface* parent, int x, int y)
    {
        auto* display = static_cast<wl_display*>(window->native.waylandDisplay);

        // On a queue of its own, so that nobody else's events are handled here.
        wl_event_queue* queue = wl_display_create_queue(display);
        auto* wrapper = static_cast<wl_display*>(wl_proxy_create_wrapper(display));
        wl_proxy_set_queue(reinterpret_cast<wl_proxy*>(wrapper), queue);
        wl_registry* registry = wl_display_get_registry(wrapper);
        wl_proxy_wrapper_destroy(wrapper);

        WaylandGlobals globals;
        const wl_registry_listener listener = { onGlobal, onGlobalRemove };
        wl_registry_add_listener(registry, &listener, &globals);
        wl_display_roundtrip_queue(display, queue);
        wl_registry_destroy(registry);

        const bool found = globals.compositor != nullptr && globals.subcompositor != nullptr;
        if (found)
        {
            wl_surface* surface = wl_compositor_create_surface(globals.compositor);
            window->subsurface = wl_subcompositor_get_subsurface(globals.subcompositor, surface, parent);
            wl_proxy_set_queue(reinterpret_cast<wl_proxy*>(surface), nullptr); // as this one goes
            wl_proxy_set_queue(reinterpret_cast<wl_proxy*>(window->subsurface), nullptr);
            wl_subsurface_set_position(window->subsurface, x, y); // once the parent draws something
            wl_subsurface_set_desync(window->subsurface);         // the rest doesn't wait for that
            wl_region* nowhere = wl_compositor_create_region(globals.compositor);
            wl_surface_set_input_region(surface, nowhere); // it all goes to the parent
            wl_region_destroy(nowhere);
            window->native.waylandSurface = surface;
        }
        if (globals.compositor != nullptr)
        {
            wl_compositor_destroy(globals.compositor);
        }
        if (globals.subcompositor != nullptr)
        {
            wl_subcompositor_destroy(globals.subcompositor);
        }
        wl_event_queue_destroy(queue);
        return found;
    }
#endif

    InnerWindow* createInnerWindow(const NativeWindow& parent, int x, int y, int width, int height)
    {
#ifdef NGAPI_WAYLAND
        if (parent.waylandSurface != nullptr)
        {
            auto* window = new InnerWindow{ { .waylandDisplay = parent.waylandDisplay } };
            if (createSubsurface(window, static_cast<wl_surface*>(parent.waylandSurface), x, y))
            {
                return window; // which has the size of what is drawn to it
            }
            delete window;
        }
#endif
#ifdef NGAPI_X11
        if (parent.x11Window != 0)
        {
            auto* display = static_cast<Display*>(parent.x11Display);
            const ::Window child = XCreateSimpleWindow(display, parent.x11Window, x, y, static_cast<unsigned int>(width), static_cast<unsigned int>(height), 0, 0, 0);
            XSetWindowBackgroundPixmap(display, child, None); // or it flickers when its size changes
            XMapWindow(display, child);
            XFlush(display);
            return new InnerWindow{ { .x11Display = display, .x11Window = child } };
        }
#endif
        (void)x, (void)y, (void)width, (void)height;
        return nullptr;
    }

    void destroyInnerWindow(InnerWindow* window)
    {
#ifdef NGAPI_WAYLAND
        if (window->subsurface != nullptr)
        {
            wl_subsurface_destroy(window->subsurface);
            wl_surface_destroy(static_cast<wl_surface*>(window->native.waylandSurface));
        }
#endif
#ifdef NGAPI_X11
        if (window->native.x11Window != 0)
        {
            XDestroyWindow(static_cast<Display*>(window->native.x11Display), window->native.x11Window);
        }
#endif
        delete window;
    }

    void resizeInnerWindow(InnerWindow* window, int width, int height)
    {
#ifdef NGAPI_X11
        if (window->native.x11Window != 0)
        {
            auto* display = static_cast<Display*>(window->native.x11Display);
            XResizeWindow(display, window->native.x11Window, static_cast<unsigned int>(width), static_cast<unsigned int>(height));
            XFlush(display);
        }
#endif
        (void)window, (void)width, (void)height;
    }

    VkSurfaceKHR createInnerSurface(VkInstance instance, InnerWindow* window)
    {
        VkSurfaceKHR surface = VK_NULL_HANDLE;
#ifdef NGAPI_WAYLAND
        if (window->native.waylandSurface != nullptr)
        {
            VkWaylandSurfaceCreateInfoKHR createInfo = {};
            createInfo.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
            createInfo.display = static_cast<wl_display*>(window->native.waylandDisplay);
            createInfo.surface = static_cast<wl_surface*>(window->native.waylandSurface);
            vkCreateWaylandSurfaceKHR(instance, &createInfo, nullptr, &surface);
        }
#endif
#ifdef NGAPI_X11
        if (window->native.x11Window != 0)
        {
            VkXlibSurfaceCreateInfoKHR createInfo = {};
            createInfo.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
            createInfo.dpy = static_cast<Display*>(window->native.x11Display);
            createInfo.window = window->native.x11Window;
            vkCreateXlibSurfaceKHR(instance, &createInfo, nullptr, &surface);
        }
#endif
        (void)instance, (void)window;
        return surface;
    }
} // namespace ngapi
