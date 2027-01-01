// Headless checks of textures (no golden image): every type, mip, layer and
// format, created, copied, viewed, sampled, written, blitted and drawn to, with
// contents known texel by texel; and that what can't be done is turned down
// without a Vulkan error.
#include "test_common.h"

#include "Utilities.h"        // LinearAllocator, loadIR
#include "shaders/Commands.h" // RectData
#include "shaders/Textures.h" // LoadData, StoreData, ...

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int failures = 0;

    // Also fails if validation reported anything since the last check.
    void check(bool ok, const std::string& what)
    {
        static bool reported = false;
        const bool invalid = test::validationFailed() && !reported;
        reported = reported || invalid;
        ok = ok && !invalid;
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << (invalid ? " (validation messages)" : "") << std::endl;
        failures += ok ? 0 : 1;
    }

    constexpr USAGE_FLAGS COPIED = USAGE_SAMPLED | USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC;

    bool near(float a, float b, float tolerance = 0.006f)
    {
        return std::fabs(a - b) <= tolerance;
    }
    bool near(float4 a, float4 b, float tolerance = 0.006f)
    {
        return near(a.x, b.x, tolerance) && near(a.y, b.y, tolerance) && near(a.z, b.z, tolerance) && near(a.w, b.w, tolerance);
    }

    // An RGBA8 texel that is different everywhere in the textures used here.
    uint32_t texel(uint32_t x, uint32_t y, uint32_t z, uint32_t mip)
    {
        return (10 + 20 * x) | (10 + 20 * y) << 8 | (5 + 20 * z) << 16 | (250 - 40 * mip) << 24;
    }
    float4 toFloat(uint32_t rgba)
    {
        return { (rgba & 0xff) / 255.0f, (rgba >> 8 & 0xff) / 255.0f, (rgba >> 16 & 0xff) / 255.0f, (rgba >> 24) / 255.0f };
    }

    struct Context
    {
        static constexpr uint32_t HEAP_SIZE = 4096;

        GpuDevice device;
        GpuQueue queue;
        LinearAllocator<MEMORY_DEFAULT> memory;
        LinearAllocator<MEMORY_READBACK> readback;
        GpuTextureDescriptor* heap;
        uint32_t heapUsed = 0;
        std::vector<std::pair<GpuTexture, void*>> textures;
        std::vector<GpuPipeline> pipelines;
        GpuPipeline load, store, sample, compare, integers, mixed, limits;

        explicit Context(GpuDevice device)
            : device(device), queue(gpuCreateQueue(device)), memory(device, 1 << 20), readback(device, 1 << 20)
        {
            heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(device, HEAP_SIZE * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR));
            auto ir = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/Textures.spv");
            auto pipeline = [&](const char* entry)
            {
                pipelines.push_back(gpuCreateComputePipeline(device, ByteSpan(ir), entry));
                return pipelines.back();
            };
            load = pipeline("loadTexels");
            store = pipeline("storeTexels");
            sample = pipeline("sampleTexture");
            compare = pipeline("compareDepth");
            integers = pipeline("integers");
            mixed = pipeline("mixedTextures");
            limits = pipeline("samplerLimits");
        }

        ~Context()
        {
            for (auto [texture, textureMemory] : textures)
            {
                gpuDestroyTexture(texture);
                gpuFree(device, textureMemory);
            }
            for (auto pipeline : pipelines)
            {
                gpuFreePipeline(pipeline);
            }
            gpuFree(device, heap);
            gpuDestroyQueue(queue);
        }

        GpuTexture texture(const GpuTextureDesc& desc)
        {
            const auto size = gpuTextureSizeAlign(device, desc);
            void* textureMemory = gpuMalloc(device, size.size, size.align, MEMORY_GPU);
            textures.push_back({ gpuCreateTexture(device, desc, textureMemory), textureMemory });
            return textures.back().first;
        }

        // The next heap entry, as a T.
        template <typename T>
        T index(GpuTexture texture, GpuViewDesc view = {})
        {
            return gpuSetHeapTexture<T>(heap, heapUsed++, texture, view);
        }

        // Records and submits a command buffer, and waits for it.
        void run(const std::function<void(GpuCommandBuffer)>& record)
        {
            auto semaphore = gpuCreateSemaphore(device, 0);
            auto cb = gpuStartCommandRecording(queue);
            gpuSetActiveTextureHeapPtr(cb, gpuHostToDevicePointer(device, heap));
            record(cb);
            gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, 1);
            gpuWaitSemaphore(semaphore, 1);
            gpuDestroySemaphore(semaphore);
        }

        template <typename T>
        void upload(GpuTexture texture, const std::vector<T>& texels, GpuTextureRegion region = {}, GpuTextureLayout layout = {})
        {
            auto data = memory.allocate<T>(texels.size());
            memcpy(data.cpu, texels.data(), texels.size() * sizeof(T));
            run([&](GpuCommandBuffer cb)
                {
                    gpuCopyToTexture(cb, data.gpu, texture, region, layout);
                    gpuBarrier(cb, STAGE_TRANSFER, STAGE_COMPUTE); });
        }

        // `bytes` bytes, 0xCD where the copy doesn't write.
        template <typename T = uint32_t>
        std::vector<T> download(GpuTexture texture, size_t bytes, GpuTextureRegion region = {}, GpuTextureLayout layout = {})
        {
            auto data = readback.allocate<uint8_t>(bytes);
            memset(data.cpu, 0xCD, bytes);
            run([&](GpuCommandBuffer cb)
                {
                    gpuBarrier(cb, STAGE_COMPUTE, STAGE_TRANSFER);
                    gpuCopyFromTexture(cb, data.gpu, texture, region, layout); });
            std::vector<T> result(bytes / sizeof(T));
            memcpy(result.data(), data.cpu, bytes);
            return result;
        }

        std::vector<float4> loadTexels(const TextureSet& set, uint32_t use, uint3 size, uint32_t mip, bool bySubscript = false)
        {
            const uint32_t count = size.x * size.y * size.z;
            auto results = memory.allocate<float4>(count);
            auto data = memory.allocate<LoadData>();
            *data.cpu = { .results = results.gpu, .textures = set, .size = size, .use = use, .mip = mip, .bySubscript = bySubscript };
            run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, load);
                    gpuDispatch(cb, data.gpu, size); });
            return std::vector<float4>(results.cpu, results.cpu + count);
        }

        std::vector<float4> sampleAt(const TextureSet& set, uint32_t use, const std::vector<float4>& positions, float lod = 0.0f, bool linear = false)
        {
            const uint32_t count = static_cast<uint32_t>(positions.size());
            auto at = memory.allocate<float4>(count);
            memcpy(at.cpu, positions.data(), count * sizeof(float4));
            auto results = memory.allocate<float4>(count);
            auto data = memory.allocate<SampleData>();
            *data.cpu = { .positions = at.gpu, .results = results.gpu, .textures = set, .use = use, .lod = lod, .linear = linear };
            run([&](GpuCommandBuffer cb)
                {
                    gpuSetPipeline(cb, sample);
                    gpuDispatch(cb, data.gpu, { count, 1, 1 }); });
            return std::vector<float4>(results.cpu, results.cpu + count);
        }

        float4 firstTexel(Tex2D index, uint32_t mip = 0)
        {
            return loadTexels({ .tex2D = index }, USE_2D, { 1, 1, 1 }, mip)[0];
        }
    };

    struct Shape
    {
        const char* name;
        GpuTextureDesc desc;
        uint32_t use;      // how it is sampled
        uint32_t loadUse;  // how its texels are loaded: cubes as 2D arrays
        uint32_t mipCount; // what ALL_MIPS must come to
        uint32_t layers;   // what the texture must end up with
    };

    const Shape shapes[] = {
        { "1D", { .type = TEXTURE_1D, .dimensions = { 8 } }, USE_1D, USE_1D, 4, 1 },
        { "2D", { .type = TEXTURE_2D, .dimensions = { 8, 4 } }, USE_2D, USE_2D, 4, 1 },
        { "3D", { .type = TEXTURE_3D, .dimensions = { 8, 4, 8 } }, USE_3D, USE_3D, 4, 1 },
        { "cube", { .type = TEXTURE_CUBE, .dimensions = { 8, 8 } }, USE_CUBE, USE_2D_ARRAY, 4, 6 },
        { "1D array", { .type = TEXTURE_1D_ARRAY, .dimensions = { 8 }, .layerCount = 5 }, USE_1D_ARRAY, USE_1D_ARRAY, 4, 5 },
        { "2D array", { .type = TEXTURE_2D_ARRAY, .dimensions = { 4, 8 }, .layerCount = 5 }, USE_2D_ARRAY, USE_2D_ARRAY, 4, 5 },
        { "cube array", { .type = TEXTURE_CUBE_ARRAY, .dimensions = { 4, 4 }, .layerCount = 12 }, USE_CUBE_ARRAY, USE_2D_ARRAY, 3, 12 },
    };

    // A mip's texels: z counts slices or layers.
    uint3 mipSize(const Shape& shape, uint32_t mip)
    {
        uint3 size = gpuMipDimensions(shape.desc.dimensions, mip);
        size.z = shape.desc.type == TEXTURE_3D ? size.z : shape.layers;
        return size;
    }

    std::vector<uint32_t> mipTexels(const Shape& shape, uint32_t mip)
    {
        const uint3 size = mipSize(shape, mip);
        std::vector<uint32_t> texels;
        for (uint32_t z = 0; z < size.z; z++)
        {
            for (uint32_t y = 0; y < size.y; y++)
            {
                for (uint32_t x = 0; x < size.x; x++)
                {
                    texels.push_back(texel(x, y, z, mip));
                }
            }
        }
        return texels;
    }

    bool matches(const std::vector<float4>& loaded, const std::vector<uint32_t>& expected)
    {
        bool ok = loaded.size() == expected.size();
        for (size_t i = 0; ok && i < expected.size(); i++)
        {
            ok = near(loaded[i], toFloat(expected[i]));
        }
        return ok;
    }

    // Every type of index into one texture.
    TextureSet indexAs(Context& context, GpuTexture texture, uint32_t use, uint32_t loadUse)
    {
        TextureSet set = {};
        for (uint32_t one : { use, loadUse })
        {
            switch (one)
            {
            case USE_1D:
                set.tex1D = context.index<Tex1D>(texture);
                break;
            case USE_2D:
                set.tex2D = context.index<Tex2D>(texture);
                break;
            case USE_3D:
                set.tex3D = context.index<Tex3D>(texture);
                break;
            case USE_1D_ARRAY:
                set.tex1DArray = context.index<Tex1DArray>(texture);
                break;
            case USE_2D_ARRAY:
                set.tex2DArray = context.index<Tex2DArray>(texture);
                break;
            case USE_CUBE:
                set.cube = context.index<TexCube>(texture);
                break;
            case USE_CUBE_ARRAY:
                set.cubeArray = context.index<TexCubeArray>(texture);
                break;
            }
        }
        return set;
    }

    // The direction to (s, t) in [0, 1] on a cube's face, by Vulkan's table.
    float3 cubeDirection(uint32_t face, float s, float t)
    {
        const float a = 2 * s - 1, b = 2 * t - 1;
        const float3 directions[] = { { 1, -b, -a }, { -1, -b, a }, { a, 1, b }, { a, -1, -b }, { a, -b, 1 }, { -a, -b, -1 } };
        return directions[face];
    }

    void testShape(Context& context, const Shape& shape)
    {
        const std::string name = shape.name;
        GpuTextureDesc desc = shape.desc;
        desc.format = FORMAT_RGBA8_UNORM;
        desc.mipCount = ALL_MIPS;
        desc.usage = COPIED | USAGE_STORAGE;
        check(gpuTextureSupported(context.device, desc), name + ": supported");
        GpuTexture texture = context.texture(desc);
        check(texture != nullptr, name + ": created with ALL_MIPS and only the dimensions it has");
        if (texture == nullptr)
        {
            return;
        }

        // Every mip from one buffer, mip after mip.
        std::vector<uint32_t> chain;
        std::vector<size_t> offsets;
        bool sizes = true;
        for (uint32_t mip = 0; mip < shape.mipCount; mip++)
        {
            const auto texels = mipTexels(shape, mip);
            offsets.push_back(chain.size());
            sizes = sizes && gpuTextureDataSize(desc, { .mip = static_cast<uint8_t>(mip) }) == texels.size() * 4;
            chain.insert(chain.end(), texels.begin(), texels.end());
        }
        check(sizes && gpuTextureDataSize(desc, { .mip = static_cast<uint8_t>(shape.mipCount) }) == 0, name + ": gpuTextureDataSize of each mip, and 0 past the last");
        auto upload = context.memory.allocate<uint32_t>(chain.size());
        memcpy(upload.cpu, chain.data(), chain.size() * 4);
        context.run([&](GpuCommandBuffer cb)
                    {
                        for (uint32_t mip = 0; mip < shape.mipCount; mip++)
                        {
                            gpuCopyToTexture(cb, upload.gpu + offsets[mip], texture, { .mip = static_cast<uint8_t>(mip) });
                        }
                        gpuBarrier(cb, STAGE_TRANSFER, STAGE_COMPUTE); });

        const TextureSet set = indexAs(context, texture, shape.use, shape.loadUse);
        bool copied = true, layered = true, loaded = true, sampled = true;
        for (uint32_t mip = 0; mip < shape.mipCount; mip++)
        {
            const uint3 size = mipSize(shape, mip);
            const auto expected = mipTexels(shape, mip);
            copied = copied && context.download(texture, expected.size() * 4, { .mip = static_cast<uint8_t>(mip) }) == expected;
            if (shape.desc.type != TEXTURE_3D)
            {
                const uint32_t layerTexels = size.x * size.y;
                for (uint32_t layer = 0; layer < shape.layers; layer++)
                {
                    const std::vector<uint32_t> one(expected.begin() + layer * layerTexels, expected.begin() + (layer + 1) * layerTexels);
                    layered = layered && context.download(texture, layerTexels * 4, { .mip = static_cast<uint8_t>(mip), .baseLayer = static_cast<uint16_t>(layer), .layerCount = 1 }) == one;
                }
            }
            loaded = loaded && matches(context.loadTexels(set, shape.loadUse, size, mip), expected);

            // Each texel's middle, sampled as the texture's own type.
            std::vector<float4> positions;
            for (uint32_t z = 0; z < size.z; z++)
            {
                for (uint32_t y = 0; y < size.y; y++)
                {
                    for (uint32_t x = 0; x < size.x; x++)
                    {
                        const float u = (x + 0.5f) / size.x, v = (y + 0.5f) / size.y;
                        if (shape.use == USE_CUBE || shape.use == USE_CUBE_ARRAY)
                        {
                            const float3 to = cubeDirection(z % 6, u, v);
                            positions.push_back({ to.x, to.y, to.z, static_cast<float>(z / 6) });
                        }
                        else
                        {
                            positions.push_back({ u, v, shape.use == USE_3D ? (z + 0.5f) / size.z : static_cast<float>(z), 0 });
                        }
                    }
                }
            }
            sampled = sampled && matches(context.sampleAt(set, shape.use, positions, static_cast<float>(mip)), expected);
        }
        check(copied, name + ": every mip comes back as it was uploaded");
        if (shape.desc.type != TEXTURE_3D)
        {
            check(layered, name + ": each layer of each mip alone, too");
        }
        check(loaded, name + ": a shader loads every texel of every mip");
        check(matches(context.loadTexels(set, shape.loadUse, mipSize(shape, 0), 0, true), mipTexels(shape, 0)), name + ": texture[position] is mip 0");
        check(sampled, name + ": a sampler finds every texel of every mip" + std::string(shape.layers % 6 == 0 ? ", each face where Vulkan has it" : ""));

        // Written by a shader, each mip through a view of its own, with another
        // mip's texels so that nothing is left from the upload.
        bool stored = true;
        for (uint32_t mip = 0; mip < shape.mipCount; mip++)
        {
            const uint3 size = mipSize(shape, mip);
            auto expected = mipTexels(shape, mip);
            for (uint32_t& value : expected)
            {
                value ^= 0xffffffff;
            }
            auto texels = context.memory.allocate<uint32_t>(expected.size());
            memcpy(texels.cpu, expected.data(), expected.size() * 4);
            const GpuViewDesc view = { .baseMip = static_cast<uint8_t>(mip) };
            RWTextureSet out = {};
            switch (shape.loadUse)
            {
            case USE_1D:
                out.tex1D = context.index<RWTex1D>(texture, view);
                break;
            case USE_2D:
                out.tex2D = context.index<RWTex2D>(texture, view);
                break;
            case USE_3D:
                out.tex3D = context.index<RWTex3D>(texture, view);
                break;
            case USE_1D_ARRAY:
                out.tex1DArray = context.index<RWTex1DArray>(texture, view);
                break;
            case USE_2D_ARRAY:
                out.tex2DArray = context.index<RWTex2DArray>(texture, view);
                break;
            }
            auto data = context.memory.allocate<StoreData>();
            *data.cpu = { .texels = texels.gpu, .textures = out, .use = shape.loadUse, .size = size };
            context.run([&](GpuCommandBuffer cb)
                        {
                            gpuSetPipeline(cb, context.store);
                            gpuDispatch(cb, data.gpu, size); });
            stored = stored && context.download(texture, expected.size() * 4, { .mip = static_cast<uint8_t>(mip) }) == expected;
        }
        check(stored, name + ": a shader writes every texel of every mip");

        // Mips made by blitting: each texel the average of the ones it covers in
        // the mip before, along every axis the mip halves.
        context.upload(texture, mipTexels(shape, 0));
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
                        for (uint8_t mip = 1; mip < shape.mipCount; mip++)
                        {
                            const uint8_t previous = mip - 1;
                            gpuBlitTexture(cb, texture, texture, { .mip = mip }, { .mip = previous }, FILTER_LINEAR);
                            gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
                        } });
        bool averaged = true;
        for (uint32_t mip = 1; mip < shape.mipCount; mip++)
        {
            const uint3 from = mipSize(shape, mip - 1), to = mipSize(shape, mip);
            const auto source = context.download(texture, size_t(4) * from.x * from.y * from.z, { .mip = static_cast<uint8_t>(mip - 1) });
            const auto result = context.download(texture, size_t(4) * to.x * to.y * to.z, { .mip = static_cast<uint8_t>(mip) });
            const uint3 step = { from.x / to.x, from.y / to.y, from.z / to.z };
            for (uint32_t i = 0; i < result.size(); i++)
            {
                const uint3 at = { i % to.x, i / to.x % to.y, i / to.x / to.y };
                float4 sum = {};
                for (uint32_t z = 0; z < step.z; z++)
                {
                    for (uint32_t y = 0; y < step.y; y++)
                    {
                        for (uint32_t x = 0; x < step.x; x++)
                        {
                            const float4 one = toFloat(source[(at.x * step.x + x) + from.x * ((at.y * step.y + y) + from.y * (at.z * step.z + z))]);
                            sum = { sum.x + one.x, sum.y + one.y, sum.z + one.z, sum.w + one.w };
                        }
                    }
                }
                const float n = static_cast<float>(step.x * step.y * step.z);
                averaged = averaged && near(toFloat(result[i]), { sum.x / n, sum.y / n, sum.z / n, sum.w / n });
            }
        }
        check(averaged, name + ": mips made by linear blits average the mip before");

        // Part of it: from memory with padding, to memory with padding.
        const uint3 whole = mipSize(shape, 0);
        const bool layers = shape.desc.type != TEXTURE_3D;
        const uint3 from = { 2, whole.y > 1 ? 1u : 0u, whole.z > 1 ? 1u : 0u };
        const uint3 size = { 5 < whole.x - 2 ? 5 : whole.x - 2, whole.y > 1 ? 2u : 1u, whole.z > 1 ? 2u : 1u };
        const GpuTextureRegion region = { .baseLayer = static_cast<uint16_t>(layers ? from.z : 0),
                                          .layerCount = static_cast<uint16_t>(layers ? size.z : 1),
                                          .offset = { from.x, from.y, layers ? 0 : from.z },
                                          .size = { size.x, size.y, layers ? 0 : size.z } };
        const GpuTextureLayout layout = { .rowPitch = 7 * 4, .slicePitch = 7 * 4 * 3 };
        std::vector<uint32_t> padded(7 * 3 * size.z, 0xCDCDCDCD);
        std::vector<uint32_t> expected(whole.x * whole.y * whole.z, 0);
        context.upload(texture, expected);
        for (uint32_t z = 0; z < size.z; z++)
        {
            for (uint32_t y = 0; y < size.y; y++)
            {
                for (uint32_t x = 0; x < size.x; x++)
                {
                    const uint32_t value = texel(x, y, z, 2);
                    padded[x + 7 * (y + 3 * z)] = value;
                    expected[(from.x + x) + whole.x * ((from.y + y) + whole.y * (from.z + z))] = value;
                }
            }
        }
        context.upload(texture, padded, region, layout);
        check(context.download(texture, expected.size() * 4) == expected, name + ": a region is copied in, from padded memory, and nothing around it");
        check(context.download(texture, padded.size() * 4, region, layout) == padded, name + ": a region is copied out, and the padding is left alone");
    }

    void testViews(Context& context)
    {
        const auto view = [&](uint32_t shapeIndex)
        {
            GpuTextureDesc desc = shapes[shapeIndex].desc;
            desc.format = FORMAT_RGBA8_UNORM;
            desc.mipCount = ALL_MIPS;
            desc.usage = COPIED;
            GpuTexture texture = context.texture(desc);
            for (uint32_t mip = 0; mip < shapes[shapeIndex].mipCount; mip++)
            {
                context.upload(texture, mipTexels(shapes[shapeIndex], mip), { .mip = static_cast<uint8_t>(mip) });
            }
            return texture;
        };
        const auto is = [](const std::vector<float4>& loaded, uint32_t expected)
        {
            return near(loaded[0], toFloat(expected));
        };
        const uint3 one = { 1, 1, 1 };
        GpuTexture texture2D = view(1), cube = view(3), array1D = view(4), array2D = view(5), cubeArray = view(6);

        check(is(context.loadTexels({ .tex2D = context.index<Tex2D>(cube, { .baseLayer = 4 }) }, USE_2D, one, 0), texel(0, 0, 4, 0)), "one face of a cube as a Tex2D");
        check(is(context.loadTexels({ .tex2D = context.index<Tex2D>(array2D, { .baseLayer = 3 }) }, USE_2D, one, 1), texel(0, 0, 3, 1)), "one layer of a 2D array as a Tex2D");
        check(is(context.loadTexels({ .tex1D = context.index<Tex1D>(array1D, { .baseLayer = 2 }) }, USE_1D, one, 0), texel(0, 0, 2, 0)), "one layer of a 1D array as a Tex1D");
        check(is(context.loadTexels({ .tex2DArray = context.index<Tex2DArray>(texture2D) }, USE_2D_ARRAY, one, 0), texel(0, 0, 0, 0)), "a 2D texture as a Tex2DArray");
        const float3 center = cubeDirection(3, 0.625f, 0.625f); // texel (2, 2) of 4 x 4
        check(is(context.sampleAt({ .cube = context.index<TexCube>(cubeArray, { .baseLayer = 6 }) }, USE_CUBE, { { center.x, center.y, center.z, 0 } }), texel(2, 2, 9, 0)), "one cube of a cube array as a TexCube");
        // Nine layers left from the fourth: one whole cube, whose fourth face is the seventh layer.
        check(is(context.sampleAt({ .cubeArray = context.index<TexCubeArray>(cubeArray, { .baseLayer = 3 }) }, USE_CUBE_ARRAY, { { center.x, center.y, center.z, 0 } }), texel(2, 2, 6, 0)), "a cube array from any layer, in whole cubes");
        check(is(context.loadTexels({ .tex2DArray = context.index<Tex2DArray>(array2D, { .baseLayer = 2, .layerCount = 2 }) }, USE_2D_ARRAY, one, 0), texel(0, 0, 2, 0)), "a range of layers starts at 0 in the shader");

        const Tex2D fromSecond = context.index<Tex2D>(texture2D, { .baseMip = 1, .mipCount = 2 });
        check(is(context.loadTexels({ .tex2D = fromSecond }, USE_2D, one, 0), texel(0, 0, 0, 1)), "a view's first mip is its baseMip");
        check(is(context.sampleAt({ .tex2D = fromSecond }, USE_2D, { { 0, 0, 0, 0 } }, 9.0f), texel(0, 0, 0, 2)), "and its last the last of its mipCount");

        // A texture as its sRGB or UNORM twin: 188 is about half as sRGB.
        for (auto [unorm, srgb] : { std::array{ FORMAT_RGBA8_UNORM, FORMAT_RGBA8_SRGB }, std::array{ FORMAT_BGRA8_UNORM, FORMAT_BGRA8_SRGB } })
        {
            for (FORMAT own : { unorm, srgb })
            {
                GpuTexture texture = context.texture({ .dimensions = { 4, 4 }, .format = own, .usage = COPIED | USAGE_STORAGE });
                context.upload(texture, std::vector<uint32_t>(16, 0xffbcbcbc));
                const float asUnorm = context.firstTexel(context.index<Tex2D>(texture, { .format = unorm })).x;
                const float asSrgb = context.firstTexel(context.index<Tex2D>(texture, { .format = srgb })).x;
                const float asOwn = context.firstTexel(context.index<Tex2D>(texture)).x;
                check(near(asUnorm, 188 / 255.0f) && near(asSrgb, 0.503f) && asOwn == (own == srgb ? asSrgb : asUnorm),
                      std::string(own == srgb ? "an sRGB" : "a UNORM") + (unorm == FORMAT_RGBA8_UNORM ? " RGBA8" : " BGRA8") + " texture viewed as itself and as its twin");
            }
        }

        // The same view is the same descriptor, from any thread. Views of other mips and layers
        // have others; one layer as TEXTURE_2D and as TEXTURE_2D_ARRAY may be the same to a GPU.
        const auto same = [](const GpuTextureDescriptor& a, const GpuTextureDescriptor& b)
        {
            return memcmp(&a, &b, sizeof(a)) == 0;
        };
        std::vector<std::array<GpuTextureDescriptor, 60>> found(8);
        std::vector<std::thread> threads;
        for (auto& descriptors : found)
        {
            threads.emplace_back([&]
                                 {
                                     for (uint32_t i = 0; i < descriptors.size(); i++)
                                     {
                                         descriptors[i] = gpuTextureViewDescriptor(cubeArray, { .baseMip = static_cast<uint8_t>(i / 24), .baseLayer = static_cast<uint16_t>(i % 12), .layerCount = 1, .type = i / 12 % 2 ? TEXTURE_2D_ARRAY : TEXTURE_2D });
                                     } });
        }
        for (auto& thread : threads)
        {
            thread.join();
        }
        bool shared = true, distinct = true;
        for (uint32_t i = 0; i < found[0].size(); i++)
        {
            for (auto& descriptors : found)
            {
                shared = shared && same(descriptors[i], found[0][i]);
            }
            for (uint32_t j = 0; j < i; j++)
            {
                const bool sameTexels = i / 24 == j / 24 && i % 12 == j % 12;
                distinct = distinct && (sameTexels || !same(found[0][i], found[0][j]));
            }
        }
        check(shared && distinct, "eight threads asking for 60 views each get the same 60, and other mips and layers are other views");
    }

    // Each format: that copies keep its bytes, and that a shader reads a known
    // texel (or solid block) as it should.
    void testFormats(Context& context)
    {
        struct Known
        {
            FORMAT format;
            const char* name;
            uint32_t bytes; // of a texel or block
            std::vector<uint32_t> value;
            float4 expected;
            bool compressed = false;
        };
        const float half = 128 / 255.0f, tenBits = 512 / 1023.0f;
        const uint32_t floatHalf = 0x3f000000, floatQuarter = 0x3e800000, floatOne = 0x3f800000;
        // Blocks of one colour, bit by bit: BC7's red and opaque.
        std::vector<uint32_t> bc7(4, 0), bc6h(4, 0);
        const auto put = [](std::vector<uint32_t>& block, uint32_t& at, uint32_t value, uint32_t bits)
        {
            for (uint32_t i = 0; i < bits; i++, at++)
            {
                block[at / 32] |= (value >> i & 1) << (at % 32);
            }
        };
        uint32_t at = 0;
        put(bc7, at, 0x40, 7); // mode 6
        for (uint32_t endpoint : { 127, 127, 0, 0, 0, 0, 127, 127 })
        {
            put(bc7, at, endpoint, 7); // R0 R1 G0 G1 B0 B1 A0 A1
        }
        put(bc7, at, 3, 2); // both low bits
        at = 0;
        put(bc6h, at, 3, 5); // mode 11: two endpoints of 10 bits a channel
        for (uint32_t endpoint : { 462, 0, 462, 462, 0, 462 })
        {
            put(bc6h, at, endpoint, 10); // half, 0, half, twice
        }

        const std::vector<Known> formats = {
            { FORMAT_R8_UNORM, "R8_UNORM", 1, { 0x80808080 }, { half, 0, 0, 1 } },
            { FORMAT_RG8_UNORM, "RG8_UNORM", 2, { 0xff80ff80 }, { half, 1, 0, 1 } },
            { FORMAT_RGBA8_UNORM, "RGBA8_UNORM", 4, { 0x80ff0080 }, { half, 0, 1, half } },
            { FORMAT_RGBA8_SRGB, "RGBA8_SRGB", 4, { 0x80ff00bc }, { 0.503f, 0, 1, half } },
            { FORMAT_BGRA8_UNORM, "BGRA8_UNORM", 4, { 0x80ff0080 }, { 1, 0, half, half } },
            { FORMAT_BGRA8_SRGB, "BGRA8_SRGB", 4, { 0x80ff00bc }, { 1, 0, 0.503f, half } },
            { FORMAT_R16_UNORM, "R16_UNORM", 2, { 0x80008000 }, { 0.5f, 0, 0, 1 } },
            { FORMAT_R16_FLOAT, "R16_FLOAT", 2, { 0x38003800 }, { 0.5f, 0, 0, 1 } },
            { FORMAT_RG16_FLOAT, "RG16_FLOAT", 4, { 0x34003800 }, { 0.5f, 0.25f, 0, 1 } },
            { FORMAT_RGBA16_FLOAT, "RGBA16_FLOAT", 8, { 0x34003800, 0x38003c00 }, { 0.5f, 0.25f, 1, 0.5f } },
            { FORMAT_R32_FLOAT, "R32_FLOAT", 4, { floatHalf }, { 0.5f, 0, 0, 1 } },
            { FORMAT_RG32_FLOAT, "RG32_FLOAT", 8, { floatHalf, floatQuarter }, { 0.5f, 0.25f, 0, 1 } },
            { FORMAT_RGBA32_FLOAT, "RGBA32_FLOAT", 16, { floatHalf, floatQuarter, floatOne, floatHalf }, { 0.5f, 0.25f, 1, 0.5f } },
            { FORMAT_RG11B10_FLOAT, "RG11B10_FLOAT", 4, { 0x380u | 0x340u << 11 | 0x1e0u << 22 }, { 0.5f, 0.25f, 1, 1 } },
            { FORMAT_RGB10_A2_UNORM, "RGB10_A2_UNORM", 4, { 512u | 1023u << 20 | 3u << 30 }, { tenBits, 0, 1, 1 } },
            { FORMAT_D32_FLOAT, "D32_FLOAT", 4, { floatHalf }, { 0.5f, 0, 0, 1 } },
            { FORMAT_D16_UNORM, "D16_UNORM", 2, { 0x80008000 }, { 0.5f, 0, 0, 1 } },
            { FORMAT_BC1_UNORM, "BC1_UNORM", 8, { 0xf800f800, 0 }, { 1, 0, 0, 1 }, true },
            { FORMAT_BC1_SRGB, "BC1_SRGB", 8, { 0xbdf7bdf7, 0 }, { 0.51f, 0.51f, 0.51f, 1 }, true },
            { FORMAT_BC3_UNORM, "BC3_UNORM", 16, { 0x00008080, 0, 0xf800f800, 0 }, { 1, 0, 0, half }, true },
            { FORMAT_BC3_SRGB, "BC3_SRGB", 16, { 0x00008080, 0, 0xbdf7bdf7, 0 }, { 0.51f, 0.51f, 0.51f, half }, true },
            { FORMAT_BC4_UNORM, "BC4_UNORM", 8, { 0x00008080, 0 }, { half, 0, 0, 1 }, true },
            { FORMAT_BC5_UNORM, "BC5_UNORM", 16, { 0x00008080, 0, 0x0000ffff, 0 }, { half, 1, 0, 1 }, true },
            { FORMAT_BC6H_UFLOAT, "BC6H_UFLOAT", 16, bc6h, { 0.5f, 0, 0.5f, 1 }, true },
            { FORMAT_BC7_UNORM, "BC7_UNORM", 16, bc7, { 1, 0, 0, 1 }, true },
            { FORMAT_BC7_SRGB, "BC7_SRGB", 16, bc7, { 1, 0, 0, 1 }, true },
            { FORMAT_R8_UINT, "R8_UINT", 1, {}, {} },
            { FORMAT_RGBA8_UINT, "RGBA8_UINT", 4, {}, {} },
            { FORMAT_R16_UINT, "R16_UINT", 2, {}, {} },
            { FORMAT_RG16_UINT, "RG16_UINT", 4, {}, {} },
            { FORMAT_RGBA16_UINT, "RGBA16_UINT", 8, {}, {} },
            { FORMAT_R32_UINT, "R32_UINT", 4, {}, {} },
            { FORMAT_R32_SINT, "R32_SINT", 4, {}, {} },
            { FORMAT_RG32_UINT, "RG32_UINT", 8, {}, {} },
            { FORMAT_RGBA32_UINT, "RGBA32_UINT", 16, {}, {} },
        };
        check(formats.size() + 1 == FORMAT_BC7_SRGB, "every format is tested here but RGB32_FLOAT, which few devices have textures of");

        for (const Known& known : formats)
        {
            const std::string name = known.name;
            const GpuTextureDesc desc = { .dimensions = { 8, 8 }, .mipCount = ALL_MIPS, .format = known.format, .usage = COPIED };
            if (!gpuTextureSupported(context.device, desc))
            {
                check(false, name + ": supported");
                continue;
            }
            GpuTexture texture = context.texture(desc);

            // 8 x 8, 4 x 4, 2 x 2 and 1 x 1 texels: 4, 1, 1 and 1 blocks.
            bool sizes = true, kept = true, read = true;
            const uint32_t units[] = { known.compressed ? 4u : 64u, known.compressed ? 1u : 16u, known.compressed ? 1u : 4u, 1u };
            for (uint8_t mip = 0; mip < 4; mip++)
            {
                const size_t bytes = size_t(units[mip]) * known.bytes;
                sizes = sizes && gpuTextureDataSize(desc, { .mip = mip }) == bytes;
                std::vector<uint8_t> data(bytes);
                for (size_t i = 0; i < bytes; i++)
                {
                    data[i] = known.value.empty() ? static_cast<uint8_t>(i * 37 + 11 * mip) : reinterpret_cast<const uint8_t*>(known.value.data())[i % (known.value.size() * 4)];
                }
                context.upload(texture, data, { .mip = mip });
                kept = kept && context.download<uint8_t>(texture, bytes, { .mip = mip }) == data;
            }
            if (!known.value.empty())
            {
                const Tex2D index = context.index<Tex2D>(texture);
                for (uint32_t mip = 0; mip < 4; mip++)
                {
                    for (const float4& value : context.loadTexels({ .tex2D = index }, USE_2D, { 8u >> mip, 8u >> mip, 1 }, mip))
                    {
                        read = read && near(value, known.expected);
                    }
                }
            }
            check(sizes && kept && read, name + (known.value.empty() ? ": sizes, and copies of every mip" : ": sizes, copies of every mip, and what a shader reads"));
        }

        // One block of a compressed texture alone.
        GpuTexture texture = context.texture({ .dimensions = { 8, 8 }, .format = FORMAT_BC1_UNORM, .usage = COPIED });
        const uint32_t red = 0xf800f800, blue = 0x001f001f;
        context.upload(texture, std::vector<uint32_t>{ red, 0, red, 0, red, 0, red, 0 });
        context.upload(texture, std::vector<uint32_t>{ blue, 0 }, { .offset = { 4, 4 }, .size = { 4, 4 } });
        check(context.download(texture, 32) == std::vector<uint32_t>{ red, 0, red, 0, red, 0, blue, 0 }, "one block of a compressed texture is copied, and nothing around it");
    }

    void testIntegers(Context& context)
    {
        const USAGE_FLAGS usage = COPIED | USAGE_STORAGE;
        GpuTexture in2D = context.texture({ .dimensions = { 2, 2 }, .format = FORMAT_R32_UINT, .usage = usage });
        GpuTexture in3D = context.texture({ .type = TEXTURE_3D, .dimensions = { 2, 2, 2 }, .format = FORMAT_RGBA8_UINT, .usage = usage });
        GpuTexture inSigned = context.texture({ .dimensions = { 2, 2 }, .format = FORMAT_R32_SINT, .usage = usage });
        GpuTexture out2D = context.texture({ .dimensions = { 2, 2 }, .format = FORMAT_R32_UINT, .usage = usage });
        GpuTexture out3D = context.texture({ .type = TEXTURE_3D, .dimensions = { 2, 2, 2 }, .format = FORMAT_RGBA8_UINT, .usage = usage });
        GpuTexture outSigned = context.texture({ .dimensions = { 2, 2 }, .format = FORMAT_R32_SINT, .usage = usage });
        context.upload(in2D, std::vector<uint32_t>(4, 0xfffffff0));
        context.upload(in3D, std::vector<uint32_t>(8, 0x04030201));
        context.upload(inSigned, std::vector<int32_t>(4, -7));

        auto results = context.memory.allocate<uint4>(3);
        auto data = context.memory.allocate<IntegerData>();
        *data.cpu = { .results = results.gpu,
                      .in2D = context.index<Tex2DUint>(in2D),
                      .in3D = context.index<Tex3DUint>(in3D),
                      .inSigned = context.index<Tex2DInt>(inSigned),
                      .out2D = context.index<RWTex2DUint>(out2D),
                      .out3D = context.index<RWTex3DUint>(out3D),
                      .outSigned = context.index<RWTex2DInt>(outSigned) };
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, context.integers);
                        gpuDispatch(cb, data.gpu, { 1, 1, 1 }); });
        check(results.cpu[0].x == 0xfffffff0 && results.cpu[1].x == 1 && results.cpu[1].w == 4 && static_cast<int32_t>(results.cpu[2].x) == -7, "shaders read integers exactly, signed ones too");
        check(context.download(out2D, 16)[0] == 0xfffffff1 && context.download(out3D, 32)[0] == 0x05040302 && context.download<int32_t>(outSigned, 16)[0] == -8, "and write them");
    }

    // Threads that run together, each with textures of its own.
    void testMixed(Context& context)
    {
        constexpr uint32_t COUNT = 64;
        auto textures = context.memory.allocate<Tex2D>(COUNT);
        auto outputs = context.memory.allocate<RWTex2D>(COUNT);
        auto results = context.memory.allocate<float4>(3 * COUNT);
        std::vector<GpuTexture> written;
        std::vector<float4> expected;
        for (uint32_t i = 0; i < COUNT; i++)
        {
            GpuTexture texture = context.texture({ .dimensions = { 1, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
            written.push_back(context.texture({ .dimensions = { 1, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_STORAGE | USAGE_TRANSFER_SRC }));
            const uint32_t value = texel(i % 8, i / 8, 1, 2);
            context.upload(texture, std::vector<uint32_t>{ value });
            expected.push_back(toFloat(value));
            textures.cpu[i] = context.index<Tex2D>(texture);
            outputs.cpu[i] = context.index<RWTex2D>(written[i]);
        }
        auto data = context.memory.allocate<MixedData>();
        *data.cpu = { .textures = textures.gpu, .outputs = outputs.gpu, .results = results.gpu };
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, context.mixed);
                        gpuDispatch(cb, data.gpu, { COUNT / 32, 1, 1 }); });
        bool sampled = true, loaded = true, throughHeap = true, stored = true;
        for (uint32_t i = 0; i < COUNT; i++)
        {
            const float4 e = expected[i];
            sampled = sampled && near(results.cpu[3 * i], e);
            loaded = loaded && near(results.cpu[3 * i + 1], e);
            throughHeap = throughHeap && near(results.cpu[3 * i + 2], e);
            const auto up = [](float value)
            {
                return std::min(value + 0.25f, 1.0f);
            };
            stored = stored && near(toFloat(context.download(written[i], 4)[0]), { up(e.x), up(e.y), up(e.z), up(e.w) });
        }
        check(sampled, "threads side by side sample a texture each");
        check(loaded, "and load from it");
        check(throughHeap, "and load from it by a plain index marked non-uniform");
        check(stored, "and write to one each");

        // The same for pixels of one triangle.
        constexpr uint32_t WIDTH = 8;
        constexpr GpuTextureDesc targetDesc = { .dimensions = { WIDTH, COUNT / WIDTH }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED | USAGE_COLOR_ATTACHMENT };
        GpuTexture targets[] = { context.texture(targetDesc), context.texture(targetDesc), context.texture(targetDesc) };
        ColorTarget formats[] = { { .format = FORMAT_RGBA8_UNORM }, { .format = FORMAT_RGBA8_UNORM }, { .format = FORMAT_RGBA8_UNORM } };
        const std::string shaders = std::string(NGAPI_TEST_SHADER_DIR) + "/tests/";
        auto vertexIR = loadIR(shaders + "RectVertex.spv"), pixelIR = loadIR(shaders + "MixedPixel.spv");
        GpuPipeline pipeline = gpuCreateGraphicsPipeline(context.device, vertexIR, pixelIR, { .colorTargets = formats });
        context.pipelines.push_back(pipeline);
        auto rect = context.memory.allocate<RectData>();
        *rect.cpu = { .rect = { -1, -1, 1, 1 } };
        auto indices = context.memory.allocate<uint32_t>(6);
        const uint32_t corners[] = { 0, 1, 2, 2, 1, 3 };
        memcpy(indices.cpu, corners, sizeof(corners));
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuBarrier(cb, STAGE_TRANSFER, STAGE_PIXEL_SHADER);
                        gpuSetPipeline(cb, pipeline);
                        gpuBeginRenderPass(cb, { .color = { { targets[0] }, { targets[1] }, { targets[2] } } });
                        gpuDrawIndexedInstanced(cb, rect.gpu, data.gpu, indices.gpu, 6, 1);
                        gpuEndRenderPass(cb);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        std::vector<uint32_t> colors;
        for (uint32_t i = 0; i < COUNT; i++)
        {
            colors.push_back(texel(i % 8, i / 8, 1, 2));
        }
        check(context.download(targets[0], COUNT * 4) == colors, "pixels side by side sample a texture each");
        check(context.download(targets[1], COUNT * 4) == colors, "and load from it");
        check(context.download(targets[2], COUNT * 4) == colors, "and load from it by a plain index marked non-uniform");
    }

    // Samplers with values that don't exist, or that are beyond what there is room for in Sampler.h's bits.
    void testSamplerLimits(Context& context)
    {
        // Three mips, as every device can add 2 to the lod. Each is of one color.
        GpuTexture mips = context.texture({ .dimensions = { 4, 4 }, .mipCount = 3, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        for (uint8_t mip = 0; mip < 3; mip++)
        {
            context.upload(mips, std::vector<uint32_t>(16 >> 2 * mip, texel(0, 0, 0, mip)), { .mip = mip });
        }
        GpuTexture corners = context.texture({ .type = TEXTURE_3D, .dimensions = { 2, 2, 2 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        std::vector<uint32_t> texels;
        for (uint32_t i = 0; i < 8; i++)
        {
            texels.push_back(texel(i & 1, i >> 1 & 1, i >> 2, 0));
        }
        context.upload(corners, texels);

        auto results = context.memory.allocate<float4>(LIMITED_LODS + LIMITED_MODES);
        auto data = context.memory.allocate<LimitsData>();
        *data.cpu = { .results = results.gpu, .mips = context.index<Tex2D>(mips), .corners = context.index<Tex3D>(corners) };
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetPipeline(cb, context.limits);
                        gpuDispatch(cb, data.gpu, { 1, 1, 1 }); });

        const std::pair<const char*, uint32_t> lods[LIMITED_LODS] = {
            { "a lodBias of 8 is the highest there is", 2 },
            { "and so is one of 100", 2 },
            { "a lodBias of -8.5 is the lowest there is", 0 },
            { "a minLod of 16 is the last mip", 2 },
            { "a minLod of -1 is 0", 1 },
            { "a maxLod of 15.97 is no limit", 2 },
            { "a maxLod of -1 is 0", 0 },
            { "a maxLod of 1 is mip 1", 1 },
        };
        for (uint32_t i = 0; i < LIMITED_LODS; i++)
        {
            check(near(results.cpu[i], toFloat(texel(0, 0, 0, lods[i].second))), lods[i].first);
        }
        const float4* modes = results.cpu + LIMITED_LODS;
        check(near(modes[0], toFloat(texels[0])) && near(modes[1], toFloat(texels[0])), "address modes that don't exist are WRAP, in both kinds of sampler");
        check(near(modes[2], { 0, 0, 0, 0 }), "a border color that doesn't exist is TRANSPARENT_BLACK");
        check(near(modes[3], toFloat(texels[7])), "a comparison that doesn't exist is COMPARE_NONE");
        check(near(modes[4], { 0, 0, 0, 0 }) && near(modes[5], { 0, 0, 0, 0 }), "a maxAnisotropy of 32 doesn't change the border color");
    }

    void testDepth(Context& context)
    {
        // Depths 0.25 and 0.75, in a texture and in the second layer of an array.
        const std::vector<float> depths = { 0.25f, 0.75f, 0.25f, 0.75f };
        for (FORMAT format : { FORMAT_D32_FLOAT, FORMAT_D16_UNORM })
        {
            const std::string name = format == FORMAT_D32_FLOAT ? "D32_FLOAT" : "D16_UNORM";
            const USAGE_FLAGS usage = COPIED | USAGE_DEPTH_STENCIL_ATTACHMENT;
            GpuTexture texture = context.texture({ .dimensions = { 2, 2 }, .mipCount = 2, .format = format, .usage = usage });
            GpuTexture array = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 2, 2 }, .layerCount = 3, .format = format, .usage = usage });
            const auto upload = [&](GpuTexture to, GpuTextureRegion region)
            {
                if (format == FORMAT_D32_FLOAT)
                {
                    context.upload(to, depths, region);
                }
                else
                {
                    context.upload(to, std::vector<uint16_t>{ 0x4000, 0xc000, 0x4000, 0xc000 }, region);
                }
            };
            upload(texture, {});
            upload(array, { .baseLayer = 1, .layerCount = 1 });

            const float4 positions[] = { { 0.25f, 0.5f, 1, 0.5f }, { 0.75f, 0.5f, 1, 0.5f } };
            auto at = context.memory.allocate<float4>(2);
            memcpy(at.cpu, positions, sizeof(positions));
            auto results = context.memory.allocate<float>(4);
            auto data = context.memory.allocate<CompareData>();
            *data.cpu = { .positions = at.gpu, .results = results.gpu, .tex2D = context.index<Tex2D>(texture), .tex2DArray = context.index<Tex2DArray>(array) };
            context.run([&](GpuCommandBuffer cb)
                        {
                            gpuSetPipeline(cb, context.compare);
                            gpuDispatch(cb, data.gpu, { 2, 1, 1 }); });
            check(results.cpu[0] == 0 && results.cpu[2] == 1 && results.cpu[1] == 0 && results.cpu[3] == 1, name + ": shadow comparisons, in a texture and an array's layer");

            // A depth blit is always nearest: 0.25 or 0.75, never their average.
            context.run([&](GpuCommandBuffer cb)
                        { gpuBlitTexture(cb, texture, texture, { .mip = 1 }, {}, FILTER_LINEAR); });
            const float blitted = context.firstTexel(context.index<Tex2D>(texture), 1).x;
            check(near(blitted, 0.25f) || near(blitted, 0.75f), name + ": blitted, unfiltered");
        }
    }

    void testBlits(Context& context)
    {
        const uint32_t black = 0xff000000, white = 0xffffffff, red = 0xff0000ff;
        GpuTexture source = context.texture({ .dimensions = { 2, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        GpuTexture target = context.texture({ .dimensions = { 4, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        context.upload(source, std::vector<uint32_t>{ black, white });
        const auto blit = [&](GpuTexture to, GpuTexture from, GpuTextureRegion toRegion, GpuTextureRegion fromRegion, FILTER filter)
        {
            context.run([&](GpuCommandBuffer cb)
                        { gpuBlitTexture(cb, to, from, toRegion, fromRegion, filter); });
        };
        blit(target, source, {}, {}, FILTER_NEAREST);
        check(context.download(target, 16) == std::vector<uint32_t>{ black, black, white, white }, "a nearest blit repeats texels");
        blit(target, source, {}, {}, FILTER_LINEAR);
        const auto mixed = context.download(target, 16);
        check(near(toFloat(mixed[1]).x, 0.25f) && near(toFloat(mixed[2]).x, 0.75f), "a linear one mixes them");
        blit(target, source, { .offset = { 1, 0 }, .size = { 2, 1 } }, { .offset = { 1, 0 } }, FILTER_NEAREST);
        const auto part = context.download(target, 16);
        check(part[0] == mixed[0] && part[1] == white && part[2] == white && part[3] == mixed[3], "part of a texture to part of another");

        GpuTexture square = context.texture({ .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        GpuTexture volume = context.texture({ .type = TEXTURE_3D, .dimensions = { 4, 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        GpuTexture cube = context.texture({ .type = TEXTURE_CUBE, .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        context.upload(square, std::vector<uint32_t>(16, red));
        context.upload(volume, std::vector<uint32_t>(64, black));
        context.upload(cube, std::vector<uint32_t>(96, black));
        blit(volume, square, { .offset = { 0, 0, 2 }, .size = { 0, 0, 1 } }, {}, FILTER_NEAREST);
        blit(cube, square, { .baseLayer = 5 }, {}, FILTER_NEAREST);
        std::vector<uint32_t> slices(64, black), faces(96, black);
        std::fill(slices.begin() + 32, slices.begin() + 48, red);
        std::fill(faces.begin() + 80, faces.end(), red);
        check(context.download(volume, 256) == slices, "a 2D texture to one slice of a 3D one");
        check(context.download(cube, 384) == faces, "and to one face of a cube");

        // Layers left out: as many as both have.
        GpuTexture two = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 4, 4 }, .layerCount = 2, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
        std::vector<uint32_t> layers(32, white);
        std::fill(layers.begin() + 16, layers.end(), red);
        context.upload(two, layers);
        blit(cube, two, { .baseLayer = 1 }, {}, FILTER_NEAREST);
        std::copy(layers.begin(), layers.end(), faces.begin() + 16);
        check(context.download(cube, 384) == faces, "two layers to a cube's second and third, its others left alone");

        GpuTexture integers = context.texture({ .dimensions = { 2, 1 }, .mipCount = 2, .format = FORMAT_R32_UINT, .usage = COPIED });
        context.upload(integers, std::vector<uint32_t>{ 10, 20 });
        blit(integers, integers, { .mip = 1 }, {}, FILTER_LINEAR);
        const uint32_t kept = context.download(integers, 4, { .mip = 1 })[0];
        check(kept == 10 || kept == 20, "integers are never mixed");
    }

    // Every mip of every layer, face or slice, each cleared to a colour of its
    // own by its own pass.
    void testTargets(Context& context)
    {
        for (const Shape& shape : shapes)
        {
            GpuTextureDesc desc = shape.desc;
            desc.mipCount = ALL_MIPS;
            desc.format = FORMAT_RGBA8_UNORM;
            desc.usage = COPIED | USAGE_COLOR_ATTACHMENT;
            GpuTexture texture = context.texture(desc);
            context.run([&](GpuCommandBuffer cb)
                        {
                            for (uint8_t mip = 0; mip < shape.mipCount; mip++)
                            {
                                for (uint16_t layer = 0; layer < mipSize(shape, mip).z; layer++)
                                {
                                    gpuBeginRenderPass(cb, { .color = { { .texture = texture, .mip = mip, .layer = layer, .clearColor = { (layer + 1) / 255.0f, (mip + 1) / 255.0f, 0, 1 } } } });
                                    gpuEndRenderPass(cb);
                                }
                            }
                            gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
            bool right = true;
            for (uint8_t mip = 0; mip < shape.mipCount; mip++)
            {
                const uint3 size = mipSize(shape, mip);
                const auto texels = context.download(texture, size_t(size.x) * size.y * size.z * 4, { .mip = mip });
                for (size_t i = 0; i < texels.size(); i++)
                {
                    right = right && texels[i] == (0xff000000 | (mip + 1u) << 8 | (i / (size.x * size.y) + 1));
                }
            }
            check(right, std::string("render passes to each mip and layer of a ") + shape.name + " texture");
        }

        // The depth of depth with stencil: copied, and read by a shader.
        GpuTexture depth = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 4, 4 }, .mipCount = 2, .layerCount = 3, .format = FORMAT_D32_FLOAT_S8_UINT, .usage = USAGE_SAMPLED | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST | USAGE_DEPTH_STENCIL_ATTACHMENT });
        context.run([&](GpuCommandBuffer cb)
                    {
                        for (uint16_t layer = 0; layer < 3; layer++)
                        {
                            for (uint8_t mip = 0; mip < 2; mip++)
                            {
                                gpuBeginRenderPass(cb, { .depth = { .texture = depth, .mip = mip, .layer = layer, .clearDepth = layer * 0.25f + mip * 0.125f, .clearStencil = 0xff } });
                                gpuEndRenderPass(cb);
                            }
                        }
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER);
                        gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_COMPUTE); });
        std::vector<float> expected(12, 0.125f);
        std::fill(expected.begin() + 4, expected.begin() + 8, 0.375f);
        std::fill(expected.begin() + 8, expected.end(), 0.625f);
        check(context.download<float>(depth, 48, { .mip = 1 }) == expected &&
                  context.firstTexel(context.index<Tex2D>(depth, { .baseLayer = 2, .layerCount = 1, .type = TEXTURE_2D })).x == 0.5f,
              "render passes to each mip and layer of depth with stencil");
        context.upload(depth, std::vector<float>(16, 0.75f), { .baseLayer = 1, .layerCount = 1 });
        check(context.download<float>(depth, 64, { .baseLayer = 1, .layerCount = 1 }) == std::vector<float>(16, 0.75f), "copying to depth with stencil");
    }

    // What can't be done: said so on stderr, and nothing invalid given to Vulkan.
    void testRefusals(Context& context)
    {
        std::cout << "  (the messages below are what is being tested)" << std::endl;
        const FORMAT rgba8 = FORMAT_RGBA8_UNORM;
        const std::pair<const char*, GpuTextureDesc> descs[] = {
            { "no format", { .dimensions = { 4, 4 } } },
            { "no usage", { .dimensions = { 4, 4 }, .format = rgba8, .usage = static_cast<USAGE_FLAGS>(0) } },
            { "no type", { .type = TEXTURE_NONE, .dimensions = { 4, 4 }, .format = rgba8 } },
            { "1D with a height", { .type = TEXTURE_1D, .dimensions = { 4, 4 }, .format = rgba8 } },
            { "2D with a depth", { .dimensions = { 4, 4, 4 }, .format = rgba8 } },
            { "2D with layers", { .dimensions = { 4, 4 }, .layerCount = 2, .format = rgba8 } },
            { "3D with layers", { .type = TEXTURE_3D, .dimensions = { 4, 4, 4 }, .layerCount = 2, .format = rgba8 } },
            { "an oblong cube", { .type = TEXTURE_CUBE, .dimensions = { 8, 4 }, .format = rgba8 } },
            { "a cube of 12 layers", { .type = TEXTURE_CUBE, .dimensions = { 4, 4 }, .layerCount = 12, .format = rgba8 } },
            { "a cube array of 8 layers", { .type = TEXTURE_CUBE_ARRAY, .dimensions = { 4, 4 }, .layerCount = 8, .format = rgba8 } },
            { "too many mips", { .dimensions = { 4, 4 }, .mipCount = 4, .format = rgba8 } },
            { "mips and samples", { .dimensions = { 4, 4 }, .mipCount = 2, .sampleCount = 4, .format = rgba8, .usage = USAGE_COLOR_ATTACHMENT } },
            { "3 samples", { .dimensions = { 4, 4 }, .sampleCount = 3, .format = rgba8, .usage = USAGE_COLOR_ATTACHMENT } },
            { "too large", { .dimensions = { 1u << 20, 4 }, .format = rgba8 } },
            { "drawing to a compressed one", { .dimensions = { 4, 4 }, .format = FORMAT_BC1_UNORM, .usage = USAGE_COLOR_ATTACHMENT } },
        };
        void* textureMemory = gpuMalloc(context.device, 1 << 16, MEMORY_GPU);
        for (const auto& [name, desc] : descs)
        {
            check(!gpuTextureSupported(context.device, desc) && gpuTextureSizeAlign(context.device, desc).size == 0 &&
                      gpuCreateTexture(context.device, desc, textureMemory) == nullptr,
                  std::string("no texture: ") + name);
        }
        gpuFree(context.device, textureMemory);
        check(gpuCreateTexture(context.device, { .dimensions = { 4, 4 }, .format = rgba8 }, nullptr) == nullptr, "no texture: without memory");

        const GpuTextureDesc aligned = { .dimensions = { 64, 64 }, .format = rgba8 };
        const auto [size, align] = gpuTextureSizeAlign(context.device, aligned);
        const char* layers = std::getenv("VK_INSTANCE_LAYERS");
        check(layers == nullptr || std::strstr(layers, "alignment_layer") == nullptr || align >= 65536, "the layer that asks for 64 KB is there, if it should be");
        char* alignedMemory = static_cast<char*>(gpuMalloc(context.device, size + align, align, MEMORY_GPU));
        check(gpuCreateTexture(context.device, aligned, alignedMemory + align / 2) == nullptr, "no texture: with memory that isn't at a multiple of its align");
        GpuTexture atSecond = gpuCreateTexture(context.device, aligned, alignedMemory + align);
        check(atSecond != nullptr, "a texture at another multiple of its align");
        gpuDestroyTexture(atSecond);
        gpuFree(context.device, alignedMemory);
        gpuDestroyTexture(nullptr);

        GpuTexture texture = context.texture({ .dimensions = { 4, 4 }, .mipCount = 2, .format = rgba8, .usage = COPIED });
        GpuTexture volume = context.texture({ .type = TEXTURE_3D, .dimensions = { 4, 4, 4 }, .format = rgba8, .usage = COPIED });
        GpuTexture cube = context.texture({ .type = TEXTURE_CUBE, .dimensions = { 4, 4 }, .format = rgba8, .usage = COPIED });
        GpuTexture array = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 4, 4 }, .layerCount = 6, .format = rgba8, .usage = COPIED });
        GpuTexture unsampled = context.texture({ .dimensions = { 4, 4 }, .format = rgba8, .usage = USAGE_TRANSFER_DST });
        const auto none = [](const GpuTextureDescriptor& descriptor)
        {
            const GpuTextureDescriptor empty = {};
            return memcmp(&descriptor, &empty, sizeof(empty)) == 0;
        };
        const std::tuple<const char*, GpuTexture, GpuViewDesc> views[] = {
            { "a 3D texture as 2D", volume, { .type = TEXTURE_2D } },
            { "a 2D texture as 3D", texture, { .type = TEXTURE_3D } },
            { "a 2D array as a cube", array, { .type = TEXTURE_CUBE } },
            { "another format", texture, { .format = FORMAT_R32_FLOAT } },
            { "a mip past the last", texture, { .baseMip = 2 } },
            { "more mips than there are", texture, { .baseMip = 1, .mipCount = 2 } },
            { "a layer past the last", array, { .baseLayer = 6 } },
            { "more layers than there are", array, { .baseLayer = 3, .layerCount = 4 } },
            { "one face as a cube", cube, { .baseLayer = 2, .layerCount = 1 } },
            { "without USAGE_SAMPLED", unsampled, {} },
            { "of no texture", nullptr, {} },
        };
        for (const auto& [name, of, view] : views)
        {
            check(none(gpuTextureViewDescriptor(of, view)), std::string("no view: ") + name);
        }
        check(none(gpuRWTextureViewDescriptor(texture, {})), "no view: written without USAGE_STORAGE");

        const std::vector<uint32_t> before(16, 0x11223344), other(64, 0);
        context.upload(texture, before);
        const std::tuple<const char*, GpuTextureRegion, GpuTextureLayout> copies[] = {
            { "a mip past the last", { .mip = 2 }, {} },
            { "a layer past the last", { .baseLayer = 1 }, {} },
            { "an offset past the edge", { .offset = { 4, 0, 0 } }, {} },
            { "a size past the edge", { .offset = { 2, 0, 0 }, .size = { 3, 1, 1 } }, {} },
            { "rows closer than their length", {}, { .rowPitch = 12 } },
            { "rows not a whole number of texels apart", {}, { .rowPitch = 18 } },
            { "slices not a whole number of rows apart", {}, { .rowPitch = 16, .slicePitch = 72 } },
        };
        for (const auto& [name, region, layout] : copies)
        {
            context.upload(texture, other, region, layout);
            check(context.download(texture, 64) == before, std::string("no copy: ") + name);
        }
        GpuTexture compressed = context.texture({ .dimensions = { 4, 4 }, .format = FORMAT_BC1_UNORM, .usage = COPIED });
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuBlitTexture(cb, compressed, texture);
                        gpuBlitTexture(cb, texture, cube, { .mip = 5 }); });
        check(context.download(texture, 64) == before, "no blit: to a compressed texture, or outside a texture");
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuBeginRenderPass(cb, { .color = { { texture } } });
                        gpuEndRenderPass(cb); });
        check(context.download(texture, 64) == before, "no drawing: to a texture without the usage");

        // Passes that would clear to green what they can't draw to, or only in part.
        const float4 green = { 0, 1, 0, 1 };
        const USAGE_FLAGS drawn = COPIED | USAGE_COLOR_ATTACHMENT;
        GpuTexture target = context.texture({ .dimensions = { 4, 4 }, .mipCount = 2, .format = rgba8, .usage = drawn });
        GpuTexture slices = context.texture({ .type = TEXTURE_3D, .dimensions = { 4, 4, 4 }, .mipCount = 2, .format = rgba8, .usage = drawn });
        GpuTexture small = context.texture({ .dimensions = { 2, 3 }, .format = rgba8, .usage = drawn });
        GpuTexture floats = context.texture({ .dimensions = { 4, 4 }, .format = FORMAT_RGBA16_FLOAT, .usage = drawn });
        GpuTexture samples = context.texture({ .dimensions = { 4, 4 }, .sampleCount = 4, .format = rgba8, .usage = USAGE_COLOR_ATTACHMENT });
        GpuTexture depth = context.texture({ .dimensions = { 4, 4 }, .format = FORMAT_D32_FLOAT, .usage = USAGE_DEPTH_STENCIL_ATTACHMENT | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST });
        GpuTexture depth16 = context.texture({ .dimensions = { 4, 4 }, .format = FORMAT_D16_UNORM, .usage = USAGE_DEPTH_STENCIL_ATTACHMENT | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST });
        const auto pass = [&](const GpuRenderPassDesc& desc)
        {
            context.run([&](GpuCommandBuffer cb)
                        {
                            gpuBarrier(cb, STAGE_TRANSFER, STAGE_RASTER_COLOR_OUT);
                            gpuBeginRenderPass(cb, desc);
                            gpuEndRenderPass(cb);
                            gpuBarrier(cb, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER); });
        };
        context.upload(target, before);
        const std::pair<const char*, GpuRenderPassDesc> passes[] = {
            { "to no target", {} },
            { "to a mip past the last", { .color = { { .texture = target, .mip = 2, .clearColor = green } } } },
            { "to a layer past the last", { .color = { { .texture = target, .layer = 1, .clearColor = green } } } },
            { "to a slice its mip doesn't have", { .color = { { .texture = slices, .mip = 1, .layer = 2 } } } },
            { "to depth as colour", { .color = { { depth } } } },
            { "to colour as depth", { .depth = { target } } },
        };
        for (const auto& [name, desc] : passes)
        {
            pass(desc);
            check(context.download(target, 64) == before, std::string("no drawing: ") + name);
        }
        pass({ .color = { { .texture = target, .clearColor = green }, { .texture = small, .clearColor = green } } });
        const auto partly = context.download(target, 64);
        bool shared = context.download(small, 24) == std::vector<uint32_t>(6, 0xff00ff00);
        for (uint32_t i = 0; i < 16; i++)
        {
            shared = shared && partly[i] == (i % 4 < 2 && i / 4 < 3 ? 0xff00ff00 : before[i]);
        }
        check(shared, "targets of different sizes: only what they share is drawn to");
        context.upload(target, before);
        pass({ .color = { { .texture = small, .resolve = { target } } } });
        pass({ .color = { { .texture = samples, .clearColor = green, .resolve = { floats } } } });
        pass({ .color = { { .texture = samples, .clearColor = green, .resolve = { samples } } } });
        pass({ .color = { { .texture = samples, .clearColor = green, .resolve = { target, 5 } } } });
        check(context.download(target, 64) == before, "no resolving: from one sample, to another format, to several samples, or outside a texture");
        context.run([&](GpuCommandBuffer cb)
                    {
                        gpuSetScissor(cb, {});
                        gpuSetViewport(cb, {});
                        gpuBlitTexture(cb, depth16, depth);
                        gpuBeginRenderPass(cb, { .color = { { target } } });
                        gpuSetViewport(cb, { .offset = { 4, 0 } });
                        gpuSetViewport(cb, { .size = { -4, 4 } });
                        gpuEndRenderPass(cb); });
        check(true, "no scissor or viewport outside a pass, no viewport without a width, no blit between depth formats");

        auto ir = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/RectVertex.spv"), pixelIR = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/RectPixel.spv");
        ColorTarget colorTargets[9];
        std::fill(std::begin(colorTargets), std::end(colorTargets), ColorTarget{ .format = rgba8 });
        check(gpuCreateGraphicsPipeline(context.device, ir, {}, { .colorTargets = Span<ColorTarget>(colorTargets, 1) }) == nullptr &&
                  gpuCreateGraphicsPipeline(context.device, ir, pixelIR, { .colorTargets = colorTargets }) == nullptr,
              "no pipeline: with a colour target but no pixel shader, or with 9 targets");
    }

    void testSizes()
    {
        const auto same = [](uint3 a, uint3 b)
        {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        check(gpuMipCount({ 1, 1, 1 }) == 1 && gpuMipCount({ 256 }) == 9 && gpuMipCount({ 5, 3 }) == 3 && gpuMipCount({ 4, 4, 64 }) == 7, "gpuMipCount");
        check(same(gpuMipDimensions({ 128, 128, 64 }, 1), { 64, 64, 32 }) && same(gpuMipDimensions({ 5, 3 }, 1), { 2, 1, 1 }) && same(gpuMipDimensions({ 8, 2, 4 }, 9), { 1, 1, 1 }), "gpuMipDimensions");
        const GpuTextureDesc bc7 = { .dimensions = { 10, 6 }, .mipCount = ALL_MIPS, .format = FORMAT_BC7_UNORM };
        check(gpuTextureDataSize(bc7) == 3 * 2 * 16 && gpuTextureDataSize(bc7, { .mip = 1 }) == 2 * 1 * 16 && gpuTextureDataSize(bc7, { .size = { 4, 4 } }) == 16, "gpuTextureDataSize counts whole blocks");
    }

    // More views than the heap has entries; and a heap no device has.
    void testHeapLimits(uint32_t deviceIndex)
    {
        GpuDevice device = gpuCreateDevice(deviceIndex, { .textureHeapSize = 20 });
        {
            Context context(device);
            GpuTexture array = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 1, 1 }, .layerCount = 30, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
            std::vector<uint32_t> texels(30);
            for (uint32_t i = 0; i < texels.size(); i++)
            {
                texels[i] = texel(i % 10, i / 10, 0, 0);
            }
            context.upload(array, texels);
            const auto fill = [&](GpuTexture texture)
            {
                bool same = true;
                for (uint16_t i = 0; i < 20; i++)
                {
                    same = same && near(context.firstTexel(gpuSetHeapTexture<Tex2D>(context.heap, i, texture, { .baseLayer = i })), toFloat(texels[i]));
                }
                return same;
            };
            check(fill(array), "20 views in a heap of 20");
            // Devices that use descriptors as they are have room for more. Where the
            // library patches them, one is an offset and 0 or 1, and must be refused.
            const auto extra = gpuTextureViewDescriptor(array, { .baseLayer = 25, .layerCount = 1, .type = TEXTURE_2D });
#ifdef NGAPI_METAL
            const bool room = true; // it has an ID for each texture, in a heap of its own
#else
            const bool room = extra.data[1] > 1;
#endif
            check(extra.data[0] == 0 || room, "one view more is refused where there is no room");
            check(fill(array), "and leaves those as they were");

            // Destroying the texture makes room for as many again.
            gpuDestroyTexture(array);
            context.textures.back().first = nullptr;
            GpuTexture next = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 1, 1 }, .layerCount = 30, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
            context.upload(next, texels);
            check(fill(next), "20 more once their texture is destroyed");
        }
        gpuDestroyDevice(device);

        device = gpuCreateDevice(deviceIndex, { .textureHeapSize = UINT32_MAX });
        check(device != nullptr, "a heap larger than the device allows is cut to what it does");
        gpuDestroyDevice(device);
    }

    // A device whose heap is as large as asked for.
    void testHeapSize(uint32_t deviceIndex)
    {
        for (uint32_t size : { 0u, 40000u })
        {
            GpuDevice device = size == 0 ? gpuCreateDevice(deviceIndex) : gpuCreateDevice(deviceIndex, { .textureHeapSize = size });
            const uint32_t entries = size == 0 ? GpuDeviceOptions().textureHeapSize : size;
            {
                Context context(device);
                GpuTexture texture = context.texture({ .dimensions = { 1, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
                context.upload(texture, std::vector<uint32_t>{ texel(3, 4, 5, 1) });
                gpuFree(device, context.heap);
                context.heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(device, entries * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR));
                const Tex2D last = gpuSetHeapTexture<Tex2D>(context.heap, entries - 1, texture);
                check(last.index == entries - 1 && near(context.firstTexel(last), toFloat(texel(3, 4, 5, 1))), "a shader reaches entry " + std::to_string(entries - 1) + " of a heap of " + std::to_string(entries));

                // More live views than the 1,024 there used to be room for.
                GpuTexture array = context.texture({ .type = TEXTURE_2D_ARRAY, .dimensions = { 1, 1 }, .layerCount = 1500, .format = FORMAT_RGBA8_UNORM, .usage = COPIED });
                std::vector<uint32_t> texels(1500);
                for (uint32_t i = 0; i < texels.size(); i++)
                {
                    texels[i] = i * 0x10101 | 0xff000000;
                }
                context.upload(array, texels);
                for (uint16_t i = 0; i < 1500; i++)
                {
                    gpuSetHeapTexture<Tex2D>(context.heap, i, array, { .baseLayer = i });
                }
                check(near(context.firstTexel(Tex2D{ 7 }), toFloat(texels[7])) && near(context.firstTexel(Tex2D{ 1499 }), toFloat(texels[1499])), "1,500 views at once");
            }
            gpuDestroyDevice(device);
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
        std::cerr << "FAIL [textures]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    {
        Context context(device);
        testSizes();
        for (const Shape& shape : shapes)
        {
            testShape(context, shape);
        }
        testViews(context);
        testFormats(context);
        testIntegers(context);
        testMixed(context);
        testSamplerLimits(context);
        testDepth(context);
        testBlits(context);
        testTargets(context);
        testRefusals(context);
    }
    gpuDestroyDevice(device);
    testHeapSize(args.device);
    testHeapLimits(args.device);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [textures]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [textures]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [textures]\n";
    return 0;
}
