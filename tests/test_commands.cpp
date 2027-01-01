// Headless checks of the command paths no golden image covers: what a render
// pass loads, clears, resolves and masks, scissor and viewport, depth, stencil,
// blending, culling, indirect draws and dispatches, meshlets, and acceleration
// structures built together. Each draws or computes something small enough to
// know the exact answer.
#include "test_common.h"

#include "Utilities.h"        // LinearAllocator, loadIR
#include "shaders/Commands.h" // RectData, RectColor, ...

#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    constexpr uint32_t SIZE = 16; // render targets are SIZE x SIZE

    constexpr float4 RED = { 1, 0, 0, 1 };
    constexpr float4 GREEN = { 0, 1, 0, 1 };
    constexpr float4 WHITE = { 1, 1, 1, 1 };

    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << std::endl;
        if (!ok)
        {
            failures++;
        }
    }

    // Also fails if validation reported anything since the last check.
    void checkValid(bool ok, const std::string& what)
    {
        static bool reported = false;
        const bool invalid = test::validationFailed() && !reported;
        reported = reported || invalid;
        check(ok && !invalid, what + (invalid ? " (validation messages)" : ""));
    }

    struct Texture
    {
        GpuTexture texture = nullptr;
        void* memory = nullptr;
    };

    struct Context
    {
        GpuDevice device;
        GpuQueue queue;
        LinearAllocator<MEMORY_DEFAULT> memory;
        LinearAllocator<MEMORY_READBACK> readback;
        std::vector<Texture> textures;
        std::vector<GpuPipeline> pipelines;
        uint32_t* indices = nullptr; // two triangles of a rectangle's four corners

        Context(GpuDevice device, GpuQueue queue)
            : device(device), queue(queue), memory(device), readback(device)
        {
            const uint32_t quad[] = { 0, 1, 2, 2, 1, 3 };
            auto allocation = memory.allocate<uint32_t>(6);
            memcpy(allocation.cpu, quad, sizeof(quad));
            indices = allocation.gpu;
        }

        ~Context()
        {
            for (auto& texture : textures)
            {
                gpuDestroyTexture(texture.texture);
                gpuFree(device, texture.memory);
            }
            for (auto pipeline : pipelines)
            {
                gpuFreePipeline(pipeline);
            }
        }

        std::vector<uint8_t> shader(const std::string& name)
        {
            return loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/" + name + ".spv");
        }

        // Without a pixel shader if `pixel` is empty.
        GpuPipeline graphics(const std::string& vertex, const std::string& pixel, const GpuRasterDesc& desc)
        {
            auto vertexIR = shader(vertex);
            auto pixelIR = pixel.empty() ? std::vector<uint8_t>() : shader(pixel);
            pipelines.push_back(gpuCreateGraphicsPipeline(device, ByteSpan(vertexIR), ByteSpan(pixelIR), desc));
            return pipelines.back();
        }

        GpuPipeline meshlets(const std::string& mesh, const std::string& pixel, const GpuRasterDesc& desc)
        {
            auto meshIR = shader(mesh);
            auto pixelIR = shader(pixel);
            pipelines.push_back(gpuCreateGraphicsMeshletPipeline(device, ByteSpan(meshIR), ByteSpan(pixelIR), desc));
            return pipelines.back();
        }

        GpuPipeline compute(const char* entry)
        {
            auto ir = shader("Commands");
            pipelines.push_back(gpuCreateComputePipeline(device, ByteSpan(ir), entry));
            return pipelines.back();
        }

        GpuTexture target(FORMAT format, uint32_t sampleCount = 1)
        {
            const bool depth = format == FORMAT_D32_FLOAT || format == FORMAT_D32_FLOAT_S8_UINT;
            GpuTextureDesc desc = {
                .type = TEXTURE_2D,
                .dimensions = { SIZE, SIZE, 1 },
                .sampleCount = sampleCount,
                .format = format,
                .usage = depth             ? USAGE_DEPTH_STENCIL_ATTACHMENT
                         : sampleCount > 1 ? USAGE_COLOR_ATTACHMENT
                                           : USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC
            };
            return create(desc);
        }

        GpuTexture create(const GpuTextureDesc& desc)
        {
            auto size = gpuTextureSizeAlign(device, desc);
            Texture texture;
            texture.memory = gpuMalloc(device, size.size, size.align, MEMORY_GPU);
            texture.texture = gpuCreateTexture(device, desc, texture.memory);
            textures.push_back(texture);
            return texture.texture;
        }

        // A rectangle over the pixels [x0, x1) x [y0, y1).
        RectData* rect(float x0, float y0, float x1, float y1, float depth = 0.0f)
        {
            auto data = memory.allocate<RectData>();
            *data.cpu = pixelRect(x0, y0, x1, y1, depth);
            return data.gpu;
        }

        static RectData pixelRect(float x0, float y0, float x1, float y1, float depth = 0.0f)
        {
            auto clip = [](float pixel)
            {
                return pixel / SIZE * 2.0f - 1.0f;
            };
            return { .rect = { clip(x0), clip(y0), clip(x1), clip(y1) }, .depth = depth };
        }

        RectColor* color(float4 value)
        {
            auto data = memory.allocate<RectColor>();
            data.cpu->color = value;
            return data.gpu;
        }

        void draw(GpuCommandBuffer cb, RectData* rect, RectColor* color)
        {
            gpuDrawIndexedInstanced(cb, rect, color, indices, 6, 1);
        }

        // Records and submits a command buffer, and waits for it.
        void run(const std::function<void(GpuCommandBuffer)>& record)
        {
            auto semaphore = gpuCreateSemaphore(device, 0);
            auto cb = gpuStartCommandRecording(queue);
            record(cb);
            gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, 1);
            gpuWaitSemaphore(semaphore, 1);
            gpuDestroySemaphore(semaphore);
        }

        test::Image read(GpuTexture texture)
        {
            return test::readbackRGBA8(device, queue, texture, SIZE, SIZE);
        }

        template <typename T>
        std::vector<T> readTexels(GpuTexture texture, size_t count, GpuTextureRegion region = {})
        {
            auto data = readback.allocate<T>(count);
            run([&](GpuCommandBuffer cb)
                { gpuCopyFromTexture(cb, data.gpu, texture, region); });
            return std::vector<T>(data.cpu, data.cpu + count);
        }

        // Records a render pass, and what lets it be read afterwards.
        void pass(const GpuRenderPassDesc& desc, const std::function<void(GpuCommandBuffer)>& record)
        {
            run([&](GpuCommandBuffer cb)
                {
                    gpuBeginRenderPass(cb, desc);
                    record(cb);
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        }
    };

    // Every pixel in [x0, x1) x [y0, y1) is `color`, to `tolerance` of 255.
    bool filled(const test::Image& image, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, float4 color, int tolerance = 1)
    {
        const float expected[] = { color.x, color.y, color.z, color.w };
        for (uint32_t y = y0; y < y1; y++)
        {
            for (uint32_t x = x0; x < x1; x++)
            {
                for (uint32_t c = 0; c < 4; c++)
                {
                    const int actual = image.rgba[(y * SIZE + x) * 4 + c];
                    if (std::abs(actual - static_cast<int>(std::lround(expected[c] * 255.0f))) > tolerance)
                    {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    constexpr float4 CLEARED = { 0, 0, 0, 1 }; // what render passes clear colour to

    // [x0, x1) x [y0, y1) is `color`, and the rest still cleared.
    bool filledOnly(const test::Image& image, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, float4 color)
    {
        return filled(image, x0, y0, x1, y1, color) &&
               filled(image, 0, 0, SIZE, y0, CLEARED) && filled(image, 0, y1, SIZE, SIZE, CLEARED) &&
               filled(image, 0, y0, x0, y1, CLEARED) && filled(image, x1, y0, SIZE, y1, CLEARED);
    }

    void nothing(GpuCommandBuffer)
    {
    }

    void testDepth(Context& ctx)
    {
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .depthFormat = FORMAT_D32_FLOAT, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        auto depthOnly = ctx.graphics("RectVertex", "", { .depthFormat = FORMAT_D32_FLOAT });

        const DEPTH_FLAGS readWrite = DEPTH_READ | DEPTH_WRITE;
        auto nearest = gpuCreateDepthStencilState({ .depthMode = readWrite, .depthTest = OP_LESS });
        auto reversed = gpuCreateDepthStencilState({ .depthMode = readWrite, .depthTest = OP_GREATER });

        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);
        GpuTexture depth = ctx.target(FORMAT_D32_FLOAT);

        auto nearLeft = ctx.rect(0, 0, SIZE / 2, SIZE, 0.25f);
        auto farAll = ctx.rect(0, 0, SIZE, SIZE, 0.75f);

        // The second pass keeps both the first one's colour and its depth.
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, pipeline);
                    gpuSetDepthStencilState(cb, nearest);
                    gpuBeginRenderPass(cb, { .color = { { color } }, .depth = { depth } });
                    ctx.draw(cb, nearLeft, ctx.color(GREEN));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
                    gpuBeginRenderPass(cb, { .color = { { .texture = color, .loadOp = LOAD_OP_LOAD } }, .depth = { .texture = depth, .loadOp = LOAD_OP_LOAD } });
                    ctx.draw(cb, farAll, ctx.color(RED));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        auto image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE, RED),
                   "LOAD_OP_LOAD keeps the depth of the pass before");

        // A depth of 0.75 is greater than a target cleared to 0, not to 1.
        for (float clear : { 0.0f, 1.0f })
        {
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, pipeline);
                        gpuSetDepthStencilState(cb, reversed);
                        gpuBeginRenderPass(cb, { .color = { { color } }, .depth = { .texture = depth, .clearDepth = clear } });
                        ctx.draw(cb, farAll, ctx.color(RED));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            checkValid(filled(ctx.read(color), 0, 0, SIZE, SIZE, clear == 0.0f ? RED : CLEARED),
                       clear == 0.0f ? "clearDepth 0: a reversed depth test passes" : "clearDepth 1: a reversed depth test fails");
        }

        // Written without being tested against, whatever the test says.
        auto writeOnly = gpuCreateDepthStencilState({ .depthMode = DEPTH_WRITE, .depthTest = OP_NEVER });
        ctx.pass({ .color = { { color } }, .depth = { .texture = depth, .clearDepth = 0.0f } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, pipeline);
                     gpuSetDepthStencilState(cb, writeOnly);
                     ctx.draw(cb, farAll, ctx.color(RED));
                     gpuSetDepthStencilState(cb, nearest);
                     ctx.draw(cb, nearLeft, ctx.color(GREEN)); });
        image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE, RED),
                   "DEPTH_WRITE alone writes the depth of everything drawn");
        gpuFreeDepthStencilState(writeOnly);

        // As a shadow map: a pass with no colour target at all, its depth then
        // tested against by another.
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetDepthStencilState(cb, nearest);
                    gpuBeginRenderPass(cb, { .color = { { color } } });
                    gpuEndRenderPass(cb);
                    gpuSetPipeline(cb, depthOnly);
                    gpuBeginRenderPass(cb, { .depth = { depth } });
                    ctx.draw(cb, nearLeft, ctx.color(GREEN));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
                    gpuSetPipeline(cb, pipeline);
                    gpuBeginRenderPass(cb, { .color = { { .texture = color, .loadOp = LOAD_OP_LOAD } }, .depth = { .texture = depth, .loadOp = LOAD_OP_LOAD } });
                    ctx.draw(cb, farAll, ctx.color(RED));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, CLEARED) && filled(image, SIZE / 2, 0, SIZE, SIZE, RED),
                   "a depth-only pass fills its whole target");

        gpuFreeDepthStencilState(nearest);
        gpuFreeDepthStencilState(reversed);
    }

    void testColor(Context& ctx)
    {
        auto noDepth = gpuCreateDepthStencilState({});
        auto all = ctx.rect(0, 0, SIZE, SIZE);

        // Red comes from both masks, green and blue from one each.
        {
            GpuBlendDesc blend = { .dstColorFactor = FACTOR_ONE, .colorWriteMask = 0x1 | 0x2 | 0x8 };
            ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM, .writeMask = 0x1 | 0x4 | 0x8 };
            auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .colorTargets = Span<ColorTarget>(&colorTarget, 1), .blendState = &blend });
            GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, pipeline);
                        gpuSetDepthStencilState(cb, noDepth);
                        gpuBeginRenderPass(cb, { .color = { { color } } });
                        ctx.draw(cb, all, ctx.color(WHITE));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            checkValid(filled(ctx.read(color), 0, 0, SIZE, SIZE, RED), "a blended target is masked by its own mask and the blend state's");
        }

        // The rectangle starts at the middle of column 4, covering two of its
        // pixels' four samples.
        {
            ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
            auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .sampleCount = 4, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
            GpuTexture samples = ctx.target(FORMAT_RGBA8_UNORM, 4);
            GpuTexture resolved = ctx.target(FORMAT_RGBA8_UNORM);
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, pipeline);
                        gpuSetDepthStencilState(cb, noDepth);
                        gpuBeginRenderPass(cb, { .color = { { .texture = samples, .storeOp = STORE_OP_DONT_CARE, .resolve = { resolved } } } });
                        ctx.draw(cb, ctx.rect(4.5f, 0, SIZE, SIZE), ctx.color(RED));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            auto image = ctx.read(resolved);
            checkValid(filled(image, 0, 0, 4, SIZE, CLEARED) && filled(image, 4, 0, 5, SIZE, { 0.5f, 0, 0, 1 }) &&
                           filled(image, 5, 0, SIZE, SIZE, RED),
                       "a multisampled target resolves to the average of its samples");
        }

        gpuFreeDepthStencilState(noDepth);
    }

    // Each target's own load op, store op, clear value and resolve.
    void testPasses(Context& ctx)
    {
        const float4 mixed = { 0.2f, 0.4f, 0.6f, 0.8f };
        GpuTexture first = ctx.target(FORMAT_RGBA8_UNORM), second = ctx.target(FORMAT_RGBA8_UNORM);
        ctx.pass({ .color = { { .texture = first, .clearColor = GREEN }, { .texture = second, .clearColor = RED } } }, nothing);
        ctx.pass({ .color = { { .texture = first, .loadOp = LOAD_OP_LOAD }, { .texture = second, .clearColor = mixed } } }, nothing);
        checkValid(filled(ctx.read(first), 0, 0, SIZE, SIZE, GREEN) && filled(ctx.read(second), 0, 0, SIZE, SIZE, mixed),
                   "a pass loads one target and clears another, to its own colour");
        ctx.pass({ .color = { {}, {}, { .texture = second, .clearColor = RED } } }, nothing);
        checkValid(filled(ctx.read(second), 0, 0, SIZE, SIZE, RED), "targets before the first one used may be left out");
        ctx.pass({ .color = { { .texture = first, .loadOp = LOAD_OP_DONT_CARE }, { .texture = second, .storeOp = STORE_OP_DONT_CARE } } }, [&](GpuCommandBuffer cb)
                 {
                     ColorTarget targets[] = { { .format = FORMAT_RGBA8_UNORM }, { .format = FORMAT_RGBA8_UNORM, .writeMask = 0 } };
                     gpuSetPipeline(cb, ctx.graphics("RectVertex", "RectPixel", { .colorTargets = targets }));
                     ctx.draw(cb, ctx.rect(0, 0, SIZE, SIZE), ctx.color(mixed)); });
        checkValid(filled(ctx.read(first), 0, 0, SIZE, SIZE, mixed), "a target that isn't loaded, all drawn over, next to one that isn't stored");

        const auto cleared = [&](FORMAT format, float4 clearColor)
        {
            GpuTexture texture = ctx.target(format);
            ctx.pass({ .color = { { .texture = texture, .clearColor = clearColor } } }, nothing);
            return ctx.readTexels<uint32_t>(texture, SIZE * SIZE).back();
        };
        checkValid(cleared(FORMAT_R32_UINT, { 4294967295.0f }) == 0xffffffff && cleared(FORMAT_R32_UINT, { 6.6f }) == 7 &&
                       cleared(FORMAT_R32_UINT, { -3.0f }) == 0 && cleared(FORMAT_R32_UINT, { NAN }) == 0 &&
                       cleared(FORMAT_RGBA8_UINT, { 1, 2, 3, 255 }) == 0xff030201 &&
                       cleared(FORMAT_R32_SINT, { -5.0f }) == static_cast<uint32_t>(-5) && cleared(FORMAT_R32_SINT, { -1e20f }) == 0x80000000,
                   "integer targets clear to the nearest number they have");

        // To one mip of one layer, the samples kept for a second pass to
        // resolve again.
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .sampleCount = 4, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        GpuTexture samples = ctx.target(FORMAT_RGBA8_UNORM, 4);
        GpuTexture array = ctx.create({ .type = TEXTURE_2D_ARRAY, .dimensions = { 2 * SIZE, 2 * SIZE }, .mipCount = 2, .layerCount = 3, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC });
        for (uint16_t layer = 0; layer < 3; layer++)
        {
            ctx.pass({ .color = { { .texture = array, .mip = 1, .layer = layer, .clearColor = GREEN } } }, nothing);
        }
        ctx.pass({ .color = { { .texture = samples, .resolve = { array, 1, 2 } } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, pipeline);
                     ctx.draw(cb, ctx.rect(4.5f, 0, SIZE, SIZE), ctx.color(RED)); });
        ctx.pass({ .color = { { .texture = samples, .loadOp = LOAD_OP_LOAD, .resolve = { first } } } }, nothing);
        const auto texels = ctx.readTexels<uint32_t>(array, 3 * SIZE * SIZE, { .mip = 1 });
        const auto halfway = [](uint32_t texel)
        {
            return (texel & 0xff) >= 127 && (texel & 0xff) <= 128 && texel >> 8 == 0xff0000;
        };
        const uint32_t* row = &texels[2 * SIZE * SIZE];
        checkValid(texels[0] == 0xff00ff00 && texels[2 * SIZE * SIZE - 1] == 0xff00ff00 && row[3] == 0xff000000 && halfway(row[4]) && row[5] == 0xff0000ff,
                   "a target resolves to one mip of one layer");
        const auto again = ctx.read(first);
        checkValid(filled(again, 0, 0, 4, SIZE, CLEARED) && filled(again, 4, 0, 5, SIZE, { 0.5f, 0, 0, 1 }) && filled(again, 5, 0, SIZE, SIZE, RED),
                   "and its samples are kept");

        // The viewport is the mip's size, not the texture's.
        ctx.pass({ .color = { { .texture = array, .mip = 1, .layer = 1 } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, ctx.graphics("RectVertex", "RectPixel", { .colorTargets = Span<ColorTarget>(&colorTarget, 1) }));
                     ctx.draw(cb, ctx.rect(0, 0, SIZE / 2, SIZE), ctx.color(RED)); });
        const auto drawn = ctx.readTexels<uint32_t>(array, SIZE * SIZE, { .mip = 1, .baseLayer = 1, .layerCount = 1 });
        checkValid(drawn[SIZE / 2 - 1] == 0xff0000ff && drawn[SIZE / 2] == 0xff000000 && drawn[SIZE * SIZE - SIZE / 2 - 1] == 0xff0000ff,
                   "drawing to one mip of one layer");

        const GpuTextureDesc integers = { .dimensions = { SIZE, SIZE }, .sampleCount = 4, .format = FORMAT_R32_UINT, .usage = USAGE_COLOR_ATTACHMENT };
        if (gpuTextureSupported(ctx.device, integers))
        {
            GpuTexture resolved = ctx.target(FORMAT_R32_UINT);
            ctx.pass({ .color = { { .texture = ctx.create(integers), .storeOp = STORE_OP_DONT_CARE, .clearColor = { 9 }, .resolve = { resolved } } } }, nothing);
            checkValid(ctx.readTexels<uint32_t>(resolved, SIZE * SIZE).back() == 9, "integer samples resolve too");
        }
    }

    void testScissor(Context& ctx)
    {
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .depthFormat = FORMAT_D32_FLOAT, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM), depth = ctx.target(FORMAT_D32_FLOAT);

        // Draws over everything after `set`; the pass before leaves behind a
        // scissor and a viewport that must not matter.
        const auto drawn = [&](const std::function<void(GpuCommandBuffer)>& set, float clearDepth = 1.0f, float width = SIZE)
        {
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuBeginRenderPass(cb, { .color = { { color } } });
                        gpuSetScissor(cb, { .size = { 1, 1 } });
                        gpuSetViewport(cb, { .size = { 1, 1 } });
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT);
                        gpuBeginRenderPass(cb, { .color = { { color } }, .depth = { .texture = depth, .clearDepth = clearDepth } });
                        gpuSetPipeline(cb, pipeline);
                        set(cb);
                        ctx.draw(cb, ctx.rect(0, 0, width, SIZE), ctx.color(RED));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            return ctx.read(color);
        };
        checkValid(filled(drawn(nothing), 0, 0, SIZE, SIZE, RED), "a pass starts with the whole target");
        checkValid(filledOnly(drawn([](GpuCommandBuffer cb)
                                    { gpuSetScissor(cb, { .offset = { 4, 2 }, .size = { 8, 6 } }); }),
                              4, 2, 12, 8, RED),
                   "gpuSetScissor cuts off what is outside");
        checkValid(filledOnly(drawn([](GpuCommandBuffer cb)
                                    { gpuSetScissor(cb, { .offset = { 12, 10 }, .size = { 100, 100 } }); }),
                              12, 10, SIZE, SIZE, RED),
                   "a scissor may reach past the target");
        checkValid(filled(drawn([](GpuCommandBuffer cb)
                                { gpuSetScissor(cb, { .offset = { 4, 4 }, .size = { 0, 8 } }); }),
                          0, 0, SIZE, SIZE, CLEARED) &&
                       filled(drawn([](GpuCommandBuffer cb)
                                    { gpuSetScissor(cb, { .offset = { 40, 4 } }); }),
                              0, 0, SIZE, SIZE, CLEARED),
                   "an empty scissor, or one outside the target, draws nothing");
        checkValid(filled(drawn([](GpuCommandBuffer cb)
                                {
                                    gpuSetScissor(cb, { .size = { 2, 2 } });
                                    gpuSetScissor(cb, {}); }),
                          0, 0, SIZE, SIZE, RED),
                   "a default scissor is the whole target again");
        checkValid(filledOnly(drawn([](GpuCommandBuffer cb)
                                    { gpuSetViewport(cb, { .offset = { 4, 6 }, .size = { 8, 4 } }); }),
                              4, 6, 12, 10, RED),
                   "gpuSetViewport moves and scales the picture");
        checkValid(filledOnly(drawn([](GpuCommandBuffer cb)
                                    { gpuSetViewport(cb, { .offset = { 10, 4 } }); }, 1.0f, SIZE / 2),
                              10, 4, 13, SIZE, RED),
                   "a viewport without a size is the rest of the target");

        // The rectangle's depth is 0, which the viewport makes 0.5.
        auto nearer = gpuCreateDepthStencilState({ .depthMode = DEPTH_READ, .depthTest = OP_LESS });
        const auto behind = [&](GpuViewport viewport)
        {
            return drawn([&](GpuCommandBuffer cb)
                         {
                             gpuSetDepthStencilState(cb, nearer);
                             gpuSetViewport(cb, viewport); }, 0.4f);
        };
        checkValid(filled(behind({}), 0, 0, SIZE, SIZE, RED) && filled(behind({ .minDepth = 0.5f }), 0, 0, SIZE, SIZE, CLEARED),
                   "a viewport's depth range");
        gpuFreeDepthStencilState(nearer);
    }

    void testStencil(Context& ctx)
    {
        const FORMAT format = FORMAT_D32_FLOAT_S8_UINT;
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .depthFormat = format, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        auto stencilOnly = ctx.graphics("RectVertex", "", { .depthFormat = format });
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM), depth = ctx.target(format);
        auto all = ctx.rect(0, 0, SIZE, SIZE, 0.5f);
        const auto both = [](Stencil stencil, GpuDepthStencilDesc desc = {})
        {
            desc.stencilTest = true;
            desc.stencilFront = desc.stencilBack = stencil;
            return gpuCreateDepthStencilState(desc);
        };
        const auto equals = [&](uint8_t value)
        {
            return both({ .test = OP_EQUAL, .reference = value });
        };

        // A pass that only writes the mask, and one that draws where it is.
        auto writeMask = both({ .passOp = OP_REPLACE, .reference = 1 });
        auto insideMask = equals(1);
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuBeginRenderPass(cb, { .depth = { depth } });
                    gpuSetPipeline(cb, stencilOnly);
                    gpuSetDepthStencilState(cb, writeMask);
                    ctx.draw(cb, ctx.rect(4, 2, 12, 8), ctx.color(RED));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
                    gpuBeginRenderPass(cb, { .color = { { color } }, .depth = { .texture = depth, .loadOp = LOAD_OP_LOAD } });
                    gpuSetPipeline(cb, pipeline);
                    gpuSetDepthStencilState(cb, insideMask);
                    ctx.draw(cb, all, ctx.color(GREEN));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        checkValid(filledOnly(ctx.read(color), 4, 2, 12, 8, GREEN), "drawing only where an earlier pass wrote the stencil");

        // Clears the stencil to `from`, draws with `state`, and tells whether
        // it is then `to` everywhere.
        const auto becomes = [&](uint8_t from, GpuDepthStencilState state, uint8_t to, bool clockwise = true)
        {
            auto expected = equals(to);
            ctx.pass({ .color = { { color } }, .depth = { .texture = depth, .clearDepth = 0.25f, .clearStencil = from } }, [&](GpuCommandBuffer cb)
                     {
                         gpuSetPipeline(cb, pipeline);
                         gpuSetDepthStencilState(cb, state);
                         ctx.draw(cb, clockwise ? all : ctx.rect(SIZE, 0, 0, SIZE, 0.5f), ctx.color(RED));
                         gpuSetDepthStencilState(cb, expected);
                         ctx.draw(cb, all, ctx.color(GREEN)); });
            gpuFreeDepthStencilState(expected);
            return filled(ctx.read(color), 0, 0, SIZE, SIZE, GREEN);
        };
        const struct
        {
            OP op;
            uint8_t from, to;
            const char* what;
        } ops[] = {
            { OP_KEEP, 5, 5, "OP_KEEP" },
            { OP_ZERO, 5, 0, "OP_ZERO" },
            { OP_REPLACE, 5, 9, "OP_REPLACE" },
            { OP_INCREMENT, 255, 0, "OP_INCREMENT" },
            { OP_DECREMENT, 0, 255, "OP_DECREMENT" },
            { OP_INCREMENT_CLAMP, 255, 255, "OP_INCREMENT_CLAMP" },
            { OP_DECREMENT_CLAMP, 0, 0, "OP_DECREMENT_CLAMP" },
            { OP_INCREMENT_CLAMP, 5, 6, "OP_INCREMENT_CLAMP below the limit" },
            { OP_DECREMENT_CLAMP, 5, 4, "OP_DECREMENT_CLAMP above the limit" },
            { OP_INVERT, 0x0f, 0xf0, "OP_INVERT" },
        };
        for (const auto& c : ops)
        {
            auto state = both({ .passOp = c.op, .reference = 9 });
            checkValid(becomes(c.from, state, c.to), c.what);
            gpuFreeDepthStencilState(state);
        }

        const std::tuple<GpuDepthStencilState, uint8_t, uint8_t, const char*> states[] = {
            { both({ .test = OP_NEVER, .failOp = OP_REPLACE, .reference = 9 }), 5, 9, "failOp, where the stencil test fails" },
            { both({ .depthFailOp = OP_REPLACE, .reference = 9 }, { .depthMode = DEPTH_READ, .depthTest = OP_LESS }), 5, 9, "depthFailOp, where the depth test fails" },
            { both({ .passOp = OP_REPLACE, .reference = 0xff }, { .stencilWriteMask = 0x0f }), 0x30, 0x3f, "stencilWriteMask" },
            { both({ .test = OP_EQUAL, .passOp = OP_ZERO, .reference = 0x05 }, { .stencilReadMask = 0x0f }), 0x35, 0, "stencilReadMask" },
            { gpuCreateDepthStencilState({ .stencilFront = { .passOp = OP_ZERO }, .stencilBack = { .passOp = OP_ZERO } }), 5, 5, "without stencilTest, nothing is written" },
        };
        for (const auto& [state, from, to, what] : states)
        {
            checkValid(becomes(from, state, to), what);
            gpuFreeDepthStencilState(state);
        }
        auto sides = gpuCreateDepthStencilState({ .stencilTest = true, .stencilFront = { .passOp = OP_REPLACE, .reference = 1 }, .stencilBack = { .passOp = OP_REPLACE, .reference = 2 } });
        checkValid(becomes(0, sides, 1, false) && becomes(0, sides, 2, true), "the front is counter-clockwise, and the back clockwise");
        gpuFreeDepthStencilState(sides);
        gpuFreeDepthStencilState(writeMask);
        gpuFreeDepthStencilState(insideMask);
    }

    void testBlending(Context& ctx)
    {
        ColorTarget targets[] = { { .format = FORMAT_RGBA8_UNORM, .writeMask = 0x1 | 0x2 | 0x8 }, { .format = FORMAT_R32_UINT } };
        GpuBlendDesc additiveDesc = { .dstColorFactor = FACTOR_ONE, .dstAlphaFactor = FACTOR_ONE };
        auto pipeline = ctx.graphics("RectVertex", "RectIdPixel", { .colorTargets = targets });
        auto alwaysAdditive = ctx.graphics("RectVertex", "RectIdPixel", { .colorTargets = targets, .blendState = &additiveDesc });
        auto additive = gpuCreateBlendState(additiveDesc);
        auto transparent = gpuCreateBlendState({ .srcColorFactor = FACTOR_SRC_ALPHA, .dstColorFactor = FACTOR_ONE_MINUS_SRC_ALPHA, .dstAlphaFactor = FACTOR_ONE_MINUS_SRC_ALPHA });
        auto redOnly = gpuCreateBlendState({ .colorWriteMask = 0x1 });
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM), ids = ctx.target(FORMAT_R32_UINT);

        // Draws a colour twice over all of a target cleared to the first one.
        const float4 under = { 0.2f, 0.2f, 0.2f, 0.0f }, over = { 0.4f, 0.2f, 0.4f, 0.5f };
        const auto drawn = [&](const std::function<void(GpuCommandBuffer)>& record)
        {
            ctx.pass({ .color = { { .texture = color, .clearColor = under }, { ids } } }, record);
            return ctx.read(color);
        };
        const auto draw = [&](GpuCommandBuffer cb)
        {
            ctx.draw(cb, ctx.rect(0, 0, SIZE, SIZE), ctx.color(over));
        };
        // Blue is never written: the target's own mask.
        const float4 opaque = { 0.4f, 0.2f, 0.2f, 0.5f }, added = { 0.6f, 0.4f, 0.2f, 0.5f }, mixed = { 0.3f, 0.2f, 0.2f, 0.5f };
        const auto all = [](const test::Image& image, float4 expected)
        {
            return filled(image, 0, 0, SIZE, SIZE, expected);
        };
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetPipeline(cb, pipeline);
                                 draw(cb); }),
                       opaque),
                   "without a blend state, a pipeline draws opaque");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetPipeline(cb, pipeline);
                                 gpuSetBlendState(cb, additive);
                                 draw(cb); }),
                       added),
                   "gpuSetBlendState after the pipeline");
        checkValid(ctx.readTexels<uint32_t>(ids, SIZE * SIZE).back() == 7, "an integer target next to it is written, not blended");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetBlendState(cb, transparent);
                                 gpuSetPipeline(cb, pipeline);
                                 draw(cb); }),
                       mixed),
                   "and before it");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetBlendState(cb, additive);
                                 gpuSetPipeline(cb, pipeline);
                                 gpuSetBlendState(cb, nullptr);
                                 draw(cb); }),
                       opaque),
                   "no blend state is opaque again");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetPipeline(cb, pipeline);
                                 gpuSetBlendState(cb, redOnly);
                                 draw(cb); }),
                       { 0.4f, 0.2f, 0.2f, 0.0f }),
                   "its colorWriteMask, on top of the target's");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetBlendState(cb, transparent);
                                 gpuSetPipeline(cb, alwaysAdditive);
                                 draw(cb); }),
                       added),
                   "a pipeline's own blendState wins");
        checkValid(all(drawn([&](GpuCommandBuffer cb)
                             {
                                 gpuSetPipeline(cb, pipeline);
                                 gpuSetBlendState(cb, transparent);
                                 gpuSetPipeline(cb, alwaysAdditive);
                                 ctx.draw(cb, ctx.rect(0, 0, 0, 0), ctx.color(over));
                                 gpuSetPipeline(cb, pipeline);
                                 draw(cb); }),
                       mixed),
                   "and leaves gpuSetBlendState's for the next");
        gpuFreeBlendState(additive);
        gpuFreeBlendState(transparent);
        gpuFreeBlendState(redOnly);
    }

    // What a command buffer starts with, and null goes back to.
    void testDefaultState(Context& ctx)
    {
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .depthFormat = FORMAT_D32_FLOAT_S8_UINT, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM), depth = ctx.target(FORMAT_D32_FLOAT_S8_UINT);
        auto never = gpuCreateDepthStencilState({ .depthMode = DEPTH_READ, .depthTest = OP_NEVER });
        for (bool set : { false, true })
        {
            ctx.pass({ .color = { { color } }, .depth = { .texture = depth, .clearDepth = 0.0f } }, [&](GpuCommandBuffer cb)
                     {
                         gpuSetPipeline(cb, pipeline);
                         if (set)
                         {
                             gpuSetDepthStencilState(cb, never);
                             ctx.draw(cb, ctx.rect(0, 0, SIZE, SIZE, 0.5f), ctx.color(RED));
                             gpuSetDepthStencilState(cb, nullptr);
                         }
                         ctx.draw(cb, ctx.rect(0, 0, SIZE / 2, SIZE, 0.5f), ctx.color(GREEN)); });
            checkValid(filledOnly(ctx.read(color), 0, 0, SIZE / 2, SIZE, GREEN),
                       set ? "gpuSetDepthStencilState(nullptr) goes back to no depth test" : "drawing without setting any state");
        }
        gpuFreeDepthStencilState(never);
    }

    // Threads recording passes to the same layers, none of them drawn to before.
    void testThreads(Context& ctx)
    {
        constexpr uint32_t THREADS = 8, LAYERS = 64;
        GpuTexture array = ctx.create({ .type = TEXTURE_2D_ARRAY, .dimensions = { 1, 1 }, .layerCount = LAYERS, .format = FORMAT_R32_UINT, .usage = USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC });
        std::vector<GpuCommandBuffer> commandBuffers(THREADS);
        std::vector<std::thread> threads;
        std::atomic<uint32_t> ready = 0;
        for (uint32_t t = 0; t < THREADS; t++)
        {
            threads.emplace_back([&, t]
                                 {
                                     auto cb = gpuStartCommandRecording(ctx.queue);
                                     gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT);
                                     for (ready++; ready < THREADS;)
                                     {
                                     }
                                     for (uint16_t layer = 0; layer < LAYERS; layer++)
                                     {
                                         gpuBeginRenderPass(cb, { .color = { { .texture = array, .layer = layer, .clearColor = { layer + 100.0f * t } } } });
                                         gpuEndRenderPass(cb);
                                     }
                                     gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER);
                                     commandBuffers[t] = cb; });
        }
        for (auto& thread : threads)
        {
            thread.join();
        }
        auto semaphore = gpuCreateSemaphore(ctx.device, 0);
        gpuSubmit(ctx.queue, commandBuffers, semaphore, 1);
        gpuWaitSemaphore(semaphore, 1);
        gpuDestroySemaphore(semaphore);
        const auto texels = ctx.readTexels<uint32_t>(array, LAYERS);
        bool right = true;
        for (uint32_t layer = 0; layer < LAYERS; layer++)
        {
            right = right && texels[layer] == layer + 100 * (THREADS - 1);
        }
        checkValid(right, "threads recording passes to the same new layers");
    }

    // A clockwise rectangle in the left half and a counter-clockwise one, its
    // corners mirrored, in the right half.
    void testCulling(Context& ctx)
    {
        struct Case
        {
            CULL cull;
            bool clockwise, counterClockwise; // drawn
            const char* what;
        };
        const Case cases[] = {
            { CULL_CCW, true, false, "CULL_CCW leaves out counter-clockwise triangles only" },
            { CULL_CW, false, true, "CULL_CW leaves out clockwise triangles only" },
            { CULL_ALL, false, false, "CULL_ALL leaves out both" },
            { CULL_NONE, true, true, "CULL_NONE leaves out neither" },
        };

        auto noDepth = gpuCreateDepthStencilState({});
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);
        for (const auto& c : cases)
        {
            auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .cull = c.cull, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, pipeline);
                        gpuSetDepthStencilState(cb, noDepth);
                        gpuBeginRenderPass(cb, { .color = { { color } } });
                        ctx.draw(cb, ctx.rect(0, 0, SIZE / 2, SIZE), ctx.color(RED));
                        ctx.draw(cb, ctx.rect(SIZE, 0, SIZE / 2, SIZE), ctx.color(GREEN));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            auto image = ctx.read(color);
            checkValid(filled(image, 0, 0, SIZE / 2, SIZE, c.clockwise ? RED : CLEARED) &&
                           filled(image, SIZE / 2, 0, SIZE, SIZE, c.counterClockwise ? GREEN : CLEARED),
                       c.what);
        }
        gpuFreeDepthStencilState(noDepth);
    }

    void testIndirect(Context& ctx)
    {
        auto noDepth = gpuCreateDepthStencilState({});
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        const GpuRasterDesc desc = { .colorTargets = Span<ColorTarget>(&colorTarget, 1) };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", desc);
        auto multiPipeline = ctx.graphics("RectMultiVertex", "RectMultiPixel", desc);
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);

        // The arguments come from the GPU's own copy of them, so the barrier's
        // HAZARD_DRAW_ARGUMENTS is what makes them visible to the draw.
        auto upload = ctx.memory.allocate<GpuIndirectDrawArgs>();
        *upload.cpu = { .indexCount = 6, .instanceCount = 1 };
        void* args = gpuMalloc(ctx.device, sizeof(GpuIndirectDrawArgs), MEMORY_GPU);
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuMemCpy(cb, args, upload.gpu, sizeof(GpuIndirectDrawArgs));
                    gpuBarrier(cb, STAGE_TRANSFER, STAGE_VERTEX_SHADER, HAZARD_DRAW_ARGUMENTS);
                    gpuSetPipeline(cb, pipeline);
                    gpuSetDepthStencilState(cb, noDepth);
                    gpuBeginRenderPass(cb, { .color = { { color } } });
                    gpuDrawIndexedInstancedIndirect(cb, ctx.rect(0, 0, SIZE / 2, SIZE), ctx.color(GREEN), ctx.indices, args);
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        gpuFree(ctx.device, args);
        auto image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE, CLEARED),
                   "gpuDrawIndexedInstancedIndirect draws from its arguments");

        // Three draws' arguments but a count of two: the third, over
        // everything, must not run.
        auto rects = ctx.memory.allocate<RectData>(3);
        rects.cpu[0] = Context::pixelRect(0, 0, SIZE / 2, SIZE);
        rects.cpu[1] = Context::pixelRect(SIZE / 2, 0, SIZE, SIZE / 2);
        rects.cpu[2] = Context::pixelRect(0, 0, SIZE, SIZE);
        auto colors = ctx.memory.allocate<RectColor>(3);
        colors.cpu[0].color = GREEN;
        colors.cpu[1].color = RED;
        colors.cpu[2].color = WHITE;
        auto multiArgs = ctx.memory.allocate<GpuIndirectDrawArgs>(3);
        for (uint32_t i = 0; i < 3; i++)
        {
            multiArgs.cpu[i] = { .indexCount = 6, .instanceCount = 1 };
        }
        auto count = ctx.memory.allocate<uint32_t>();
        *count.cpu = 2;
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, multiPipeline);
                    gpuSetDepthStencilState(cb, noDepth);
                    gpuBeginRenderPass(cb, { .color = { { color } } });
                    gpuDrawIndexedInstancedIndirectMulti(cb, rects.gpu, sizeof(RectData), colors.gpu, sizeof(RectColor), ctx.indices, multiArgs.gpu, count.gpu, 3);
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE / 2, RED) &&
                       filled(image, SIZE / 2, SIZE / 2, SIZE, SIZE, CLEARED),
                   "gpuDrawIndexedInstancedIndirectMulti draws `count` draws, each with its own data");

        // Never more than the maximum: a count that is too high, and none.
        *count.cpu = 3;
        for (uint32_t* counted : { count.gpu, static_cast<uint32_t*>(nullptr) })
        {
            ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                     {
                         gpuSetPipeline(cb, multiPipeline);
                         gpuDrawIndexedInstancedIndirectMulti(cb, rects.gpu, sizeof(RectData), colors.gpu, sizeof(RectColor), ctx.indices, multiArgs.gpu, counted, 2); });
            image = ctx.read(color);
            checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE / 2, RED) &&
                           filled(image, SIZE / 2, SIZE / 2, SIZE, SIZE, CLEARED),
                       counted != nullptr ? "it stops at maxDrawCount when the count is higher" : "and draws maxDrawCount without a count");
        }
        ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, multiPipeline);
                     gpuDrawIndexedInstancedIndirectMulti(cb, rects.gpu, sizeof(RectData), colors.gpu, sizeof(RectColor), ctx.indices, multiArgs.gpu, count.gpu, UINT32_MAX); });
        checkValid(filled(ctx.read(color), SIZE / 2, SIZE / 2, SIZE, SIZE, WHITE), "a maximum beyond the end of the arguments' memory");

        // A draw's first vertex and instance don't count in SV_VertexID and SV_InstanceID. Each draw has
        // a column for each of its two instances.
        auto instances = ctx.graphics("RectInstanceVertex", "RectMultiPixel", desc);
        constexpr uint32_t QUARTER = SIZE / 4;
        auto columns = ctx.memory.allocate<RectData>(4);
        for (uint32_t i = 0; i < 4; i++)
        {
            columns.cpu[i] = Context::pixelRect(static_cast<float>(i * QUARTER), 0, static_cast<float>((i + 1) * QUARTER), SIZE);
        }
        auto offsetArgs = ctx.memory.allocate<GpuIndirectDrawArgs>(2);
        offsetArgs.cpu[0] = { .indexCount = 6, .instanceCount = 2, .vertexOffset = 7, .firstInstance = 3 };
        offsetArgs.cpu[1] = { .indexCount = 6, .instanceCount = 2, .vertexOffset = 1, .firstInstance = 5 };
        ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, instances);
                     gpuDrawIndexedInstancedIndirect(cb, columns.gpu, ctx.color(GREEN), ctx.indices, offsetArgs.gpu); });
        checkValid(filledOnly(ctx.read(color), 0, 0, 2 * QUARTER, SIZE, GREEN), "SV_VertexID and SV_InstanceID start at 0 with a vertexOffset and firstInstance");
        ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, instances);
                     gpuDrawIndexedInstancedIndirectMulti(cb, columns.gpu, 2 * sizeof(RectData), colors.gpu, sizeof(RectColor), ctx.indices, offsetArgs.gpu, nullptr, 2); });
        image = ctx.read(color);
        checkValid(filled(image, 0, 0, 2 * QUARTER, SIZE, GREEN) && filled(image, 2 * QUARTER, 0, SIZE, SIZE, RED), "and in every draw of a multi-draw");

        // 3 x 2 groups of 4 threads.
        auto countThreads = ctx.compute("countThreads");
        auto grid = ctx.memory.allocate<uint3>();
        *grid.cpu = { 3, 2, 1 };
        auto counter = ctx.memory.allocate<uint32_t>();
        *counter.cpu = 0;
        auto countData = ctx.memory.allocate<CountData>();
        countData.cpu->counter = counter.gpu;
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, countThreads);
                    gpuDispatchIndirect(cb, countData.gpu, grid.gpu); });
        checkValid(*counter.cpu == 24, "gpuDispatchIndirect runs the grid in its arguments");

        // The copy waits for the dispatch by way of a stage that does nothing, and in another command buffer.
        constexpr uint32_t GROUPS = 128;
        bool waited = true;
        for (int i = 0; i < 20; i++)
        {
            *counter.cpu = 0;
            auto copied = ctx.readback.allocate<uint32_t>();
            GpuCommandBuffer both[] = { gpuStartCommandRecording(ctx.queue), gpuStartCommandRecording(ctx.queue) };
            gpuSetPipeline(both[0], countThreads);
            gpuDispatch(both[0], countData.gpu, { GROUPS, GROUPS, 4 });
            gpuBarrier(both[0], STAGE_COMPUTE, STAGE_PIXEL_SHADER);
            gpuBarrier(both[1], STAGE_PIXEL_SHADER, STAGE_TRANSFER);
            gpuMemCpy(both[1], copied.gpu, counter.gpu, sizeof(uint32_t));
            auto semaphore = gpuCreateSemaphore(ctx.device, 0);
            gpuSubmit(ctx.queue, Span<GpuCommandBuffer>(both, 2), semaphore, 1);
            gpuWaitSemaphore(semaphore, 1);
            gpuDestroySemaphore(semaphore);
            waited = waited && *copied.cpu == GROUPS * GROUPS * 4 * 4;
        }
        checkValid(waited, "a barrier waits for what the last command buffer's barrier waited for");

        // Here by way of a dispatch that the GPU finds to be empty.
        waited = true;
        *grid.cpu = { 0, 1, 1 };
        for (int i = 0; i < 20; i++)
        {
            *counter.cpu = 0;
            auto copied = ctx.readback.allocate<uint32_t>();
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, countThreads);
                        gpuDispatch(cb, countData.gpu, { GROUPS, GROUPS, 4 });
                        gpuBarrier(cb, STAGE_COMPUTE, STAGE_PIXEL_SHADER);
                        gpuBarrier(cb, STAGE_PIXEL_SHADER, STAGE_COMPUTE);
                        gpuDispatchIndirect(cb, countData.gpu, grid.gpu);
                        gpuBarrier(cb, STAGE_COMPUTE, STAGE_TRANSFER);
                        gpuMemCpy(cb, copied.gpu, counter.gpu, sizeof(uint32_t)); });
            waited = waited && *copied.cpu == GROUPS * GROUPS * 4 * 4;
        }
        checkValid(waited, "and for what an empty indirect dispatch waited for");

        gpuFreeDepthStencilState(noDepth);
    }

    // Indices of 16 bits, in a place where 32-bit ones can't be. The last corner's is 0xFFFF, which is an index like any
    // other here and doesn't start a new primitive; the shaders only look at its two lowest bits.
    void testSmallIndices(Context& ctx)
    {
        const uint16_t quad[] = { 0, 1, 2, 2, 1, 0xFFFF };
        auto memory = ctx.memory.allocate<uint16_t>(7);
        memcpy(memory.cpu + 1, quad, sizeof(quad));
        uint16_t* indices = memory.gpu + 1;
        check(reinterpret_cast<uintptr_t>(indices) % 4 == 2, "indices that don't start at a multiple of 4 bytes");

        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        const GpuRasterDesc desc = { .colorTargets = Span<ColorTarget>(&colorTarget, 1) };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", desc);
        auto multiPipeline = ctx.graphics("RectMultiVertex", "RectMultiPixel", desc);
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);
        constexpr uint32_t HALF = SIZE / 2;

        ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, pipeline);
                     gpuDrawIndexedInstanced(cb, ctx.rect(0, 0, HALF, HALF), ctx.color(GREEN), indices, 6, 1, INDEX_TYPE_UINT16);
                     ctx.draw(cb, ctx.rect(HALF, 0, SIZE, HALF), ctx.color(RED)); });
        auto image = ctx.read(color);
        checkValid(filled(image, 0, 0, HALF, HALF, GREEN) && filled(image, HALF, 0, SIZE, HALF, RED) && filled(image, 0, HALF, SIZE, SIZE, CLEARED),
                   "  gpuDrawIndexedInstanced with them, and then with 32-bit ones");

        auto args = ctx.memory.allocate<GpuIndirectDrawArgs>(2);
        args.cpu[0] = args.cpu[1] = { .indexCount = 6, .instanceCount = 1 };
        ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                 {
                     gpuSetPipeline(cb, pipeline);
                     gpuDrawIndexedInstancedIndirect(cb, ctx.rect(HALF, 0, SIZE, SIZE), ctx.color(GREEN), indices, args.gpu, INDEX_TYPE_UINT16); });
        checkValid(filledOnly(ctx.read(color), HALF, 0, SIZE, SIZE, GREEN), "  gpuDrawIndexedInstancedIndirect");

        // The second draw has only the second triangle: firstIndex counts indices of this size.
        args.cpu[1] = { .indexCount = 3, .instanceCount = 1, .firstIndex = 3 };
        auto rects = ctx.memory.allocate<RectData>(2);
        rects.cpu[0] = Context::pixelRect(0, 0, HALF, SIZE);
        rects.cpu[1] = Context::pixelRect(HALF, 0, SIZE, HALF);
        auto colors = ctx.memory.allocate<RectColor>(2);
        colors.cpu[0].color = GREEN;
        colors.cpu[1].color = RED;
        auto count = ctx.memory.allocate<uint32_t>();
        *count.cpu = 2;
        for (uint32_t* counted : { count.gpu, static_cast<uint32_t*>(nullptr) })
        {
            ctx.pass({ .color = { { color } } }, [&](GpuCommandBuffer cb)
                     {
                         gpuSetPipeline(cb, multiPipeline);
                         gpuDrawIndexedInstancedIndirectMulti(cb, rects.gpu, sizeof(RectData), colors.gpu, sizeof(RectColor), indices, args.gpu, counted, 2, INDEX_TYPE_UINT16); });
            image = ctx.read(color);
            checkValid(filled(image, 0, 0, HALF, SIZE, GREEN) && filled(image, SIZE - 2, HALF - 2, SIZE, HALF, RED) && filled(image, HALF, 0, HALF + 2, 2, CLEARED) &&
                           filled(image, HALF, HALF, SIZE, SIZE, CLEARED),
                       std::string("  gpuDrawIndexedInstancedIndirectMulti, with") + (counted != nullptr ? " a count" : "out one"));
        }
    }

    void testMeshlets(Context& ctx)
    {
        auto noDepth = gpuCreateDepthStencilState({});
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.meshlets("RectMesh", "RectPixel", { .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        checkValid(pipeline != nullptr, "gpuCreateGraphicsMeshletPipeline makes a pipeline");
        if (pipeline == nullptr)
        {
            return;
        }
        auto copyRect = ctx.compute("copyRect");
        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);

        // Two rectangles, one per workgroup: the left column and the top right.
        auto rects = ctx.memory.allocate<RectData>(2);
        rects.cpu[0] = Context::pixelRect(0, 0, SIZE / 2, SIZE);
        rects.cpu[1] = Context::pixelRect(SIZE / 2, 0, SIZE, SIZE / 2);
        auto grid = ctx.memory.allocate<uint3>();
        *grid.cpu = { 2, 1, 1 };

        auto drawn = [&](const test::Image& image)
        {
            return filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE / 2, GREEN) &&
                   filled(image, SIZE / 2, SIZE / 2, SIZE, SIZE, CLEARED);
        };
        for (bool indirect : { false, true })
        {
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, pipeline);
                        gpuSetDepthStencilState(cb, noDepth);
                        gpuBeginRenderPass(cb, { .color = { { color } } });
                        if (indirect)
                        {
                            gpuDrawMeshletsIndirect(cb, rects.gpu, ctx.color(GREEN), grid.gpu);
                        }
                        else
                        {
                            gpuDrawMeshlets(cb, rects.gpu, ctx.color(GREEN), *grid.cpu);
                        }
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            checkValid(drawn(ctx.read(color)), indirect ? "gpuDrawMeshletsIndirect draws its workgroups" : "gpuDrawMeshlets draws its workgroups");
        }

        // The mesh shader reads what a compute shader just wrote.
        void* written = gpuMalloc(ctx.device, sizeof(RectData), MEMORY_GPU);
        auto copyData = ctx.memory.allocate<CopyRectData>();
        *copyData.cpu = { .src = rects.gpu, .dst = static_cast<RectData*>(written) };
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, copyRect);
                    gpuDispatch(cb, copyData.gpu, { 1, 1, 1 });
                    gpuBarrier(cb, STAGE_COMPUTE, STAGE_MESH_SHADER);
                    gpuSetPipeline(cb, pipeline);
                    gpuSetDepthStencilState(cb, noDepth);
                    gpuBeginRenderPass(cb, { .color = { { color } } });
                    gpuDrawMeshlets(cb, written, ctx.color(GREEN), { 1, 1, 1 });
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        gpuFree(ctx.device, written);
        auto image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE, CLEARED),
                   "a mesh shader reads what a compute shader wrote before the barrier");

        gpuFreeDepthStencilState(noDepth);
    }

    // Meshes built (and then updated) in one gpuBuildAccelerationStructures
    // call, in scratch memory of exactly the documented size.
    void testAccelerationStructures(Context& ctx)
    {
        constexpr uint32_t MESHES = 3;
        constexpr uint32_t CELLS = 8; // a mesh is a unit square of CELLS x CELLS quads
        constexpr uint32_t VERTICES = CELLS * CELLS * 6;

        struct Mesh
        {
            float3* vertices = nullptr;
            GpuAccelerationStructureTrianglesDesc triangles;
            GpuAccelerationStructureBuildRange range;
            GpuAccelerationStructureDesc desc;
            GpuAccelerationStructureSizes sizes;
            void* memory = nullptr;
        };

        // Mesh i covers x in [offset + 2i, offset + 2i + 1].
        auto place = [&](Mesh& mesh, float x0)
        {
            for (uint32_t i = 0; i < VERTICES; i++)
            {
                const uint32_t cell = i / 6;
                const uint32_t corner = std::vector<uint32_t>{ 0, 1, 2, 2, 1, 3 }[i % 6];
                mesh.vertices[i] = { x0 + float(cell % CELLS + (corner & 1)) / CELLS, float(cell / CELLS + (corner >> 1)) / CELLS, 0.0f };
            }
        };

        Mesh meshes[MESHES];
        GpuAccelerationStructure blas[MESHES] = {};
        size_t buildScratch = 0;
        size_t updateScratch = 0;
        for (uint32_t i = 0; i < MESHES; i++)
        {
            Mesh& mesh = meshes[i];
            auto vertices = ctx.memory.allocate<float3>(VERTICES);
            mesh.vertices = vertices.cpu;
            place(mesh, 2.0f * i);
            mesh.triangles = { .vertexDataGpu = vertices.gpu, .vertexCount = VERTICES, .vertexStride = sizeof(float3), .vertexFormat = FORMAT_RGB32_FLOAT };
            mesh.range = { .primitiveCount = VERTICES / 3 };
            mesh.desc = {
                .type = TYPE_BOTTOM_LEVEL,
                .blasDesc = { .type = GEOMETRY_TYPE_TRIANGLES, .triangles = Span<GpuAccelerationStructureTrianglesDesc>(&mesh.triangles, 1) },
                .buildRanges = Span<GpuAccelerationStructureBuildRange>(&mesh.range, 1)
            };
            mesh.sizes = gpuAccelerationStructureSizes(ctx.device, mesh.desc);
            mesh.memory = gpuMalloc(ctx.device, mesh.sizes.size, MEMORY_GPU);
            blas[i] = gpuCreateAccelerationStructure(ctx.device, mesh.desc, mesh.memory, mesh.sizes.size);
            buildScratch += mesh.sizes.buildScratchSize;
            updateScratch += mesh.sizes.updateScratchSize;
        }

        auto instances = ctx.memory.allocate<GpuAccelerationStructureInstanceDesc>(MESHES);
        for (uint32_t i = 0; i < MESHES; i++)
        {
            instances.cpu[i] = {
                .transform = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } },
                .instanceID = i,
                .instanceMask = 0xFF,
                .blasAddress = meshes[i].memory
            };
        }
        GpuAccelerationStructureBuildRange tlasRange = { .primitiveCount = MESHES };
        GpuAccelerationStructureDesc tlasDesc = {
            .type = TYPE_TOP_LEVEL,
            .tlasDesc = { .instancesGpu = instances.gpu },
            .buildRanges = Span<GpuAccelerationStructureBuildRange>(&tlasRange, 1)
        };
        auto tlasSizes = gpuAccelerationStructureSizes(ctx.device, tlasDesc);
        void* tlasMemory = gpuMalloc(ctx.device, tlasSizes.size, MEMORY_GPU);
        auto tlas = gpuCreateAccelerationStructure(ctx.device, tlasDesc, tlasMemory, tlasSizes.size);

        void* tlasScratch = gpuMalloc(ctx.device, tlasSizes.buildScratchSize, MEMORY_GPU);
        auto traceRays = ctx.compute("traceRays");

        // A ray at the middle of each mesh, and one between each and the next.
        // Returns whether they hit what they should with the meshes at `offset`.
        auto build = [&](MODE mode, float offset)
        {
            constexpr uint32_t RAYS = MESHES * 2;
            auto origins = ctx.memory.allocate<float4>(RAYS);
            auto results = ctx.memory.allocate<uint32_t>(RAYS);
            for (uint32_t i = 0; i < RAYS; i++)
            {
                origins.cpu[i] = { offset + i + 0.53f, 0.47f, 0, 0 };
                results.cpu[i] = UINT32_MAX;
            }
            auto trace = ctx.memory.allocate<TraceData>();
            *trace.cpu = { .tlas = tlasMemory, .origins = origins.gpu, .results = results.gpu };

            void* scratch = gpuMalloc(ctx.device, mode == MODE_BUILD ? buildScratch : updateScratch, MEMORY_GPU);
            ctx.run([&](GpuCommandBuffer cb)
                    {
                        gpuBuildAccelerationStructures(cb, Span<GpuAccelerationStructure>(blas, MESHES), scratch, mode);
                        gpuBarrier(cb, STAGE_ACCELERATION_STRUCTURE_BUILD, STAGE_ACCELERATION_STRUCTURE_BUILD, HAZARD_ACCELERATION_STRUCTURE);
                        gpuBuildAccelerationStructures(cb, Span<GpuAccelerationStructure>(&tlas, 1), tlasScratch, MODE_BUILD);
                        gpuBarrier(cb, STAGE_ACCELERATION_STRUCTURE_BUILD, STAGE_COMPUTE, HAZARD_ACCELERATION_STRUCTURE);
                        gpuSetPipeline(cb, traceRays);
                        gpuDispatch(cb, trace.gpu, { RAYS, 1, 1 }); });
            gpuFree(ctx.device, scratch);

            bool hit = true;
            for (uint32_t i = 0; i < RAYS; i++)
            {
                hit = hit && results.cpu[i] == (i % 2 == 0 ? i / 2 + 1 : 0);
            }
            return hit;
        };

        checkValid(build(MODE_BUILD, 0.0f), "acceleration structures built in one call are each intact");
        for (uint32_t i = 0; i < MESHES; i++)
        {
            place(meshes[i], 2.0f * i + 1.0f);
        }
        checkValid(build(MODE_UPDATE, 1.0f), "acceleration structures updated in one call are each intact");

        gpuFree(ctx.device, tlasScratch);
        gpuDestroyAccelerationStructure(tlas);
        gpuFree(ctx.device, tlasMemory);
        for (uint32_t i = 0; i < MESHES; i++)
        {
            gpuDestroyAccelerationStructure(blas[i]);
            gpuFree(ctx.device, meshes[i].memory);
        }
    }
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);

    gpuCreateInstance();
    test::beginValidationCapture();

    auto device = gpuCreateDevice(args.device);
    if (!device)
    {
        std::cerr << "FAIL [commands]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    auto queue = gpuCreateQueue(device);
    {
        Context ctx(device, queue);
        testColor(ctx);
        testPasses(ctx);
        testScissor(ctx);
        testStencil(ctx);
        testBlending(ctx);
        testDefaultState(ctx);
        testThreads(ctx);
        testCulling(ctx);
        testIndirect(ctx);
        testSmallIndices(ctx);
        testMeshlets(ctx);
        testAccelerationStructures(ctx);
        testDepth(ctx);
    }
    gpuDestroyQueue(queue);
    gpuDestroyDevice(device);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [commands]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [commands]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [commands]\n";
    return 0;
}
