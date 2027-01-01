// Cocoa + CAMetalLayer windowing backend for the Metal samples.
// Provides the same ngapi:: interface as window_glfw.cpp / window_sdl3.cpp.

#define GPU_EXPOSE_INTERNAL
#include "window.h"

#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>

#include <array>
#include <cstddef>
#include <cstdlib>

// ---------------------------------------------------------------------------
// Close delegate
// ---------------------------------------------------------------------------

@interface NgapiWindowDelegate : NSObject <NSWindowDelegate>
- (instancetype)initWithFlag:(bool*)closeFlag;
@end

@implementation NgapiWindowDelegate {
    bool* _closeFlag;
}
- (instancetype)initWithFlag:(bool*)closeFlag {
    self = [super init];
    if (self) _closeFlag = closeFlag;
    return self;
}
- (BOOL)windowShouldClose:(NSWindow*)sender {
    *_closeFlag = true;
    return YES;
}
@end

// ---------------------------------------------------------------------------
// NSApp one-time init (idempotent)
// ---------------------------------------------------------------------------

static void ngapi_initNSApp()
{
    static bool done = false;
    if (done) return;
    done = true;

    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp activateIgnoringOtherApps:YES];
    [NSApp finishLaunching];
}

// ---------------------------------------------------------------------------
// Virtual key codes (HIToolbox/Events.h constants, inlined to avoid Carbon dep)
// ---------------------------------------------------------------------------
enum : uint16_t {
    kVK_ANSI_A    = 0x00, kVK_ANSI_S = 0x01, kVK_ANSI_T = 0x11,
    kVK_ANSI_R    = 0x0F, kVK_ANSI_X = 0x07,
    kVK_Escape    = 0x35,
    kVK_UpArrow   = 0x7E, kVK_DownArrow  = 0x7D,
    kVK_LeftArrow = 0x7B, kVK_RightArrow = 0x7C,
};

// ---------------------------------------------------------------------------
// ngapi namespace implementation
// ---------------------------------------------------------------------------

namespace ngapi
{
    struct Window
    {
        NSWindow*            nsWindow  = nil; // nil: the window is inside another one
        NSView*              view      = nil;
        GpuSurface           surface   = nullptr;
        CAMetalLayer*        layer     = nil;
        NgapiWindowDelegate* delegate  = nil;
        bool                 closeRequested = false;
        std::array<bool, static_cast<size_t>(Key::Count)> down{};
        std::array<bool, static_cast<size_t>(Key::Count)> pressed{};

        // NGAPI_MAX_FRAMES env var: request close after N pollEvents calls
        // (headless/CI runs of the windowed samples). -1 = no cap.
        long maxFrames  = -1;
        long frameCount = 0;
    };

    static Key keyFromCode(uint16_t code)
    {
        switch (code)
        {
        case kVK_ANSI_A:    return Key::A;
        case kVK_ANSI_S:    return Key::S;
        case kVK_ANSI_T:    return Key::T;
        case kVK_ANSI_R:    return Key::R;
        case kVK_ANSI_X:    return Key::X;
        case kVK_Escape:    return Key::Escape;
        case kVK_UpArrow:   return Key::Up;
        case kVK_DownArrow: return Key::Down;
        case kVK_LeftArrow: return Key::Left;
        case kVK_RightArrow:return Key::Right;
        default:            return Key::Count; // sentinel: unknown
        }
    }

    // A view that is a CAMetalLayer. Its images have a pixel for each of the window's points.
    static void createView(Window* w, NSRect frame)
    {
        w->layer = [CAMetalLayer layer];
        w->layer.drawableSize = frame.size;
        w->view = [[NSView alloc] initWithFrame:frame];
        w->view.layer = w->layer;
        w->view.wantsLayer = YES;
    }

    Window* createWindow(const char* title, int width, int height)
    {
        ngapi_initNSApp();
        @autoreleasepool
        {
            NSRect frame = NSMakeRect(0, 0, width, height);
            NSWindowStyleMask style =
                NSWindowStyleMaskTitled |
                NSWindowStyleMaskClosable |
                NSWindowStyleMaskMiniaturizable;

            Window* w = new Window();
            w->nsWindow = [[NSWindow alloc]
                initWithContentRect:frame
                          styleMask:style
                            backing:NSBackingStoreBuffered
                              defer:NO];
            w->nsWindow.releasedWhenClosed = NO; // that is up to the reference above
            [w->nsWindow setTitle:[NSString stringWithUTF8String:title]];
            [w->nsWindow center];
            createView(w, frame);
            [w->nsWindow setContentView:w->view];
            [w->nsWindow makeKeyAndOrderFront:nil];
            w->delegate = [[NgapiWindowDelegate alloc] initWithFlag:&w->closeRequested];
            [w->nsWindow setDelegate:w->delegate];
            if (const char* s = getenv("NGAPI_MAX_FRAMES"))
                w->maxFrames = atol(s);
            return w;
        }
    }

    // (Cocoa counts y from the bottom.)
    static NSRect frameIn(Window* parent, int x, int y, int width, int height)
    {
        return NSMakeRect(x, parent->view.bounds.size.height - y - height, width, height);
    }

    Window* createWindowIn(Window* parent, int x, int y, int width, int height)
    {
        @autoreleasepool
        {
            Window* w = new Window();
            createView(w, frameIn(parent, x, y, width, height));
            w->view.autoresizingMask = NSViewMinYMargin; // stays at the top
            [parent->view addSubview:w->view];
            return w;
        }
    }

    void resizeWindow(Window* window, int width, int height)
    {
        @autoreleasepool
        {
            if (window->nsWindow != nil)
            {
                [window->nsWindow setContentSize:NSMakeSize(width, height)];
            }
            else
            {
                NSRect frame = window->view.frame;
                frame.origin.y += frame.size.height - height;
                frame.size = NSMakeSize(width, height);
                window->view.frame = frame;
            }
            gpuSetSurfaceSize(window->surface, static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        }
    }

    void destroyWindow(Window* window)
    {
        if (!window) return;
        @autoreleasepool
        {
            [window->nsWindow setDelegate:nil];
            [window->nsWindow close];
            [window->view removeFromSuperview];
            delete window;
        }
    }

    GpuSurface createSurface(Window* window)
    {
        // The surface is the CAMetalLayer.
        const NSSize size = window->view.bounds.size;
        window->surface = gpuCreateSurface((__bridge void*)window->layer, static_cast<uint32_t>(size.width), static_cast<uint32_t>(size.height));
        return window->surface;
    }

    void destroySurface(Window* window, GpuSurface surface)
    {
        window->surface = nullptr;
        gpuDestroySurface(surface);
    }

    void pollEvents(Window* window)
    {
        @autoreleasepool
        {
        // Reset per-frame pressed state.
        window->pressed.fill(false);

        NSEvent* event;
        while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                           untilDate:nil
                                              inMode:NSDefaultRunLoopMode
                                             dequeue:YES]))
        {
            if (event.type == NSEventTypeKeyDown || event.type == NSEventTypeKeyUp)
            {
                bool isDown = (event.type == NSEventTypeKeyDown);
                Key  k      = keyFromCode(event.keyCode);
                if (k != Key::Count)
                {
                    size_t idx         = static_cast<size_t>(k);
                    window->pressed[idx] = isDown && !window->down[idx];
                    window->down[idx]    = isDown;
                }
                if (event.keyCode == kVK_Escape && isDown)
                    window->closeRequested = true;
            }
            [NSApp sendEvent:event];
        }
        [NSApp updateWindows];

        const NSSize size = window->view.bounds.size;
        gpuSetSurfaceSize(window->surface, static_cast<uint32_t>(size.width), static_cast<uint32_t>(size.height));
        }

        if (window->maxFrames >= 0 && ++window->frameCount >= window->maxFrames)
            window->closeRequested = true;
    }

    bool shouldClose(Window* window)
    {
        return window->closeRequested;
    }

    bool isKeyDown(Window* window, Key key)
    {
        return window->down[static_cast<size_t>(key)];
    }

    bool wasKeyPressed(Window* window, Key key)
    {
        return window->pressed[static_cast<size_t>(key)];
    }

} // namespace ngapi
