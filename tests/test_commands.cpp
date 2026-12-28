// Headless checks of the command paths no golden image covers: what a render
// pass loads, clears, resolves and masks, culling, indirect draws and
// dispatches, meshlets, and acceleration structures built together. Each draws
// or computes something small enough to know the exact answer.
#include "test_common.h"

#include "Utilities.h"        // LinearAllocator, loadIR
#include "shaders/Commands.h" // RectData, RectColor, ...

#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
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

        GpuPipeline graphics(const std::string& vertex, const std::string& pixel, const GpuRasterDesc& desc)
        {
            auto vertexIR = shader(vertex);
            auto pixelIR = shader(pixel);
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
            const bool depth = format == FORMAT_D32_FLOAT;
            GpuTextureDesc desc = {
                .type = TEXTURE_2D,
                .dimensions = { SIZE, SIZE, 1 },
                .sampleCount = sampleCount,
                .format = format,
                .usage = depth             ? USAGE_DEPTH_STENCIL_ATTACHMENT
                         : sampleCount > 1 ? USAGE_COLOR_ATTACHMENT
                                           : static_cast<USAGE_FLAGS>(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC)
            };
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

    void testDepth(Context& ctx)
    {
        ColorTarget colorTarget = { .format = FORMAT_RGBA8_UNORM };
        auto pipeline = ctx.graphics("RectVertex", "RectPixel", { .depthFormat = FORMAT_D32_FLOAT, .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
        auto depthOnly = ctx.graphics("RectVertex", "DepthOnlyPixel", { .depthFormat = FORMAT_D32_FLOAT });

        const DEPTH_FLAGS readWrite = static_cast<DEPTH_FLAGS>(DEPTH_READ | DEPTH_WRITE);
        auto nearest = gpuCreateDepthStencilState({ .depthMode = readWrite, .depthTest = OP_LESS });
        auto reversed = gpuCreateDepthStencilState({ .depthMode = readWrite, .depthTest = OP_GREATER });

        GpuTexture color = ctx.target(FORMAT_RGBA8_UNORM);
        GpuTexture depth = ctx.target(FORMAT_D32_FLOAT);
        const Span<GpuTexture> colorTargets(&color, 1);

        auto nearLeft = ctx.rect(0, 0, SIZE / 2, SIZE, 0.25f);
        auto farAll = ctx.rect(0, 0, SIZE, SIZE, 0.75f);

        // The second pass keeps both the first one's colour and its depth.
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, pipeline);
                    gpuSetDepthStencilState(cb, nearest);
                    gpuBeginRenderPass(cb, { .colorTargets = colorTargets, .depthStencilTarget = depth });
                    ctx.draw(cb, nearLeft, ctx.color(GREEN));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
                    gpuBeginRenderPass(cb, { .colorTargets = colorTargets, .depthStencilTarget = depth, .loadOp = LOAD_OP_LOAD });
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
                        gpuBeginRenderPass(cb, { .colorTargets = colorTargets, .depthStencilTarget = depth, .depthClear = clear });
                        ctx.draw(cb, farAll, ctx.color(RED));
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            checkValid(filled(ctx.read(color), 0, 0, SIZE, SIZE, clear == 0.0f ? RED : CLEARED),
                       clear == 0.0f ? "depthClear 0: a reversed depth test passes" : "depthClear 1: a reversed depth test fails");
        }

        // As a shadow map: a pass with no colour target at all, its depth then
        // tested against by another.
        ctx.run([&](GpuCommandBuffer cb)
                {
                    gpuSetDepthStencilState(cb, nearest);
                    gpuBeginRenderPass(cb, { .colorTargets = colorTargets });
                    gpuEndRenderPass(cb);
                    gpuSetPipeline(cb, depthOnly);
                    gpuBeginRenderPass(cb, { .depthStencilTarget = depth });
                    ctx.draw(cb, nearLeft, ctx.color(GREEN));
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
                    gpuSetPipeline(cb, pipeline);
                    gpuBeginRenderPass(cb, { .colorTargets = colorTargets, .depthStencilTarget = depth, .loadOp = LOAD_OP_LOAD });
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
                        gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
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
                        gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&samples, 1), .resolveTargets = Span<GpuTexture>(&resolved, 1) });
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
                        gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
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
                    gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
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
                    gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
                    gpuDrawIndexedInstancedIndirectMulti(cb, rects.gpu, sizeof(RectData), colors.gpu, sizeof(RectColor), ctx.indices, multiArgs.gpu, count.gpu);
                    gpuEndRenderPass(cb);
                    gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        image = ctx.read(color);
        checkValid(filled(image, 0, 0, SIZE / 2, SIZE, GREEN) && filled(image, SIZE / 2, 0, SIZE, SIZE / 2, RED) &&
                       filled(image, SIZE / 2, SIZE / 2, SIZE, SIZE, CLEARED),
                   "gpuDrawIndexedInstancedIndirectMulti draws `count` draws, each with its own data");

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

        gpuFreeDepthStencilState(noDepth);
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
                        gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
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
                    gpuBeginRenderPass(cb, { .colorTargets = Span<GpuTexture>(&color, 1) });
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
        testCulling(ctx);
        testIndirect(ctx);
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
