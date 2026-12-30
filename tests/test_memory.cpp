// Headless checks of gpuMalloc's pools: the range allocator they hand memory
// out with (on its own, against a plain model of the same block), then
// gpuReserveMemory and gpuMemoryStats.
#include "test_common.h"

#include "RangeAllocator.h"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
        if (!ok)
        {
            failures++;
        }
    }

    void testRangeAllocator()
    {
        {
            RangeAllocator ranges(1024);
            const bool taken = ranges.allocate(1024, 1) == 0;
            check(taken && ranges.freeBytes() == 0 && ranges.largestFree() == 0 && ranges.allocate(1, 1) == RangeAllocator::kNone,
                  "RangeAllocator: a full block has no room");
            ranges.free(0, 1024);
            check(ranges.freeBytes() == 1024 && ranges.freeRanges() == 1, "RangeAllocator: a freed block is whole again");
        }
        {
            // Three neighbours, the middle one freed last: one range again.
            RangeAllocator ranges(300);
            const uint64_t a = ranges.allocate(100, 1);
            const uint64_t b = ranges.allocate(100, 1);
            const uint64_t c = ranges.allocate(100, 1);
            ranges.free(a, 100);
            ranges.free(c, 100);
            const bool apart = ranges.freeRanges() == 2 && ranges.largestFree() == 100;
            ranges.free(b, 100);
            check(apart && ranges.freeRanges() == 1 && ranges.largestFree() == 300, "RangeAllocator: a freed range joins both its neighbours");
        }
        {
            // The smallest range that fits is used, though a larger one is first.
            RangeAllocator ranges(1000);
            ranges.allocate(500, 1);
            ranges.allocate(10, 1);
            const uint64_t small = ranges.allocate(100, 1);
            ranges.allocate(390, 1);
            ranges.free(0, 500);
            ranges.free(small, 100);
            check(ranges.allocate(80, 1) == small, "RangeAllocator: the smallest range that fits is used");
        }
        {
            // More free ranges that alignment rules out than it tries one by one.
            RangeAllocator ranges(64 * 1024);
            std::vector<uint64_t> offsets;
            ranges.allocate(8, 1); // so that none of the ranges below is aligned
            for (uint32_t i = 0; i < 64; i++)
            {
                offsets.push_back(ranges.allocate(256, 1));
                ranges.allocate(256, 1);
            }
            for (uint64_t offset : offsets)
            {
                ranges.free(offset, 256);
            }
            const uint64_t at = ranges.allocate(256, 256);
            check(at != RangeAllocator::kNone && at % 256 == 0, "RangeAllocator: an aligned range is found past many that can't hold it");
        }

        // Random use against a map of what's live: nothing handed out twice or
        // outside the block, and every byte accounted for.
        constexpr uint64_t SIZE = 1 << 16;
        RangeAllocator ranges(SIZE);
        std::map<uint64_t, uint64_t> live;
        std::mt19937 random(1);
        uint64_t used = 0;
        bool sound = true;
        uint32_t refused = 0;
        for (uint32_t step = 0; step < 50000 && sound; step++)
        {
            if (live.empty() || random() % 100 < 55)
            {
                const uint64_t bytes = 1 + random() % 2048;
                const uint64_t align = 1ull << (random() % 10);
                const uint64_t at = ranges.allocate(bytes, align);
                if (at == RangeAllocator::kNone)
                {
                    refused++;
                    sound = ranges.largestFree() < bytes + align - 1; // it would have fitted anywhere in that one
                    continue;
                }
                auto next = live.lower_bound(at);
                sound = at % align == 0 && at + bytes <= SIZE && (next == live.end() || at + bytes <= next->first) &&
                        (next == live.begin() || std::prev(next)->first + std::prev(next)->second <= at);
                live[at] = bytes;
                used += bytes;
            }
            else
            {
                auto it = std::next(live.begin(), random() % live.size());
                ranges.free(it->first, it->second);
                used -= it->second;
                live.erase(it);
            }
            sound = sound && ranges.freeBytes() == SIZE - used;
        }
        check(sound && refused > 0, "RangeAllocator: 50,000 random steps hand out no byte twice");
        for (auto& [offset, bytes] : live)
        {
            ranges.free(offset, bytes);
        }
        check(ranges.freeBytes() == SIZE && ranges.freeRanges() == 1, "RangeAllocator: everything freed is one range");
    }

    void testPools(GpuDevice device)
    {
        constexpr uint64_t MB = 1ull << 20;
        const MEMORY kinds[] = { MEMORY_DEFAULT, MEMORY_GPU, MEMORY_READBACK };
        const char* names[] = { "MEMORY_DEFAULT", "MEMORY_GPU", "MEMORY_READBACK" };
        for (uint32_t k = 0; k < 3; k++)
        {
            const MEMORY memory = kinds[k];
            const std::string name = names[k];

            // The device has allocations of its own in the pools by now.
            const GpuMemoryStats before = gpuMemoryStats(device, memory);
            gpuReserveMemory(device, memory, before.reserved + 3 * MB);
            const GpuMemoryStats reserved = gpuMemoryStats(device, memory);
            check(reserved.reserved >= before.reserved + 3 * MB && reserved.blocks > before.blocks && reserved.grown == before.grown &&
                      reserved.used == before.used,
                  name + ": gpuReserveMemory makes blocks up front");
            gpuReserveMemory(device, memory, MB);
            check(gpuMemoryStats(device, memory).reserved == reserved.reserved, name + ": reserving less than there is does nothing");

            void* a = gpuMalloc(device, MB, memory);
            void* b = gpuMalloc(device, 1000, 4096, memory);
            const GpuMemoryStats during = gpuMemoryStats(device, memory);
            check(a != nullptr && b != nullptr && during.allocations == reserved.allocations + 2 && during.used >= reserved.used + MB + 1000 &&
                      during.peak >= during.used && during.grown == reserved.grown && during.reserved == reserved.reserved,
                  name + ": allocations come from the reserved blocks");
            const uint64_t address = reinterpret_cast<uint64_t>(memory == MEMORY_GPU ? b : gpuHostToDevicePointer(device, b));
            check(address % 4096 == 0, name + ": an allocation has the alignment asked for");

            gpuFree(device, a);
            gpuFree(device, b);
            const GpuMemoryStats after = gpuMemoryStats(device, memory);
            check(after.used == reserved.used && after.allocations == reserved.allocations && after.peak >= during.used &&
                      after.largestFree == reserved.largestFree && after.freeRanges == reserved.freeRanges,
                  name + ": freeing gives the memory back");

            // More than any free range has: the pool grows, by a block that size.
            void* large = gpuMalloc(device, after.largestFree + MB, memory);
            const GpuMemoryStats grown = gpuMemoryStats(device, memory);
            check(large != nullptr && grown.grown == after.grown + 1 && grown.blocks == after.blocks + 1, name + ": a pool with no room grows");
            gpuFree(device, large);
        }

        const GpuMemoryStats none = gpuMemoryStats(device, MEMORY_DESCRIPTOR);
        gpuReserveMemory(device, MEMORY_DESCRIPTOR, MB);
        check(none.reserved == 0 && gpuMemoryStats(device, MEMORY_DESCRIPTOR).reserved == 0, "MEMORY_DESCRIPTOR has no pool");
    }

    int messages = 0;
    std::string lastMessage;

    void onMessage(const char* message)
    {
        if (test::saysFullBarriers(message))
        {
            return;
        }
        messages++;
        lastMessage = message;
    }

    // More than there can be: refused with a message, and without asking Vulkan for what it doesn't allow.
    void testTooMuch(GpuDevice device)
    {
        gpuSetMessageHook(onMessage);
        const std::pair<MEMORY, const char*> kinds[] = { { MEMORY_DEFAULT, "MEMORY_DEFAULT" }, { MEMORY_GPU, "MEMORY_GPU" }, { MEMORY_READBACK, "MEMORY_READBACK" }, { MEMORY_DESCRIPTOR, "MEMORY_DESCRIPTOR" } };
        for (const auto& [memory, name] : kinds)
        {
            const GpuMemoryStats before = gpuMemoryStats(device, memory);
            bool refused = true;
            messages = 0;
            const size_t sizes[] = { size_t(1) << 50, SIZE_MAX / 2, SIZE_MAX - 300, SIZE_MAX };
            for (size_t bytes : sizes)
            {
                refused = refused && gpuMalloc(device, bytes, memory) == nullptr;
            }
            check(refused && messages == 4, std::string(name) + ": more than there can be is refused, with a message");
            messages = 0;
            check(gpuMalloc(device, 256, size_t(1) << 50, memory) == nullptr && messages == 1, std::string(name) + ": and so is such an alignment");

            // About what some devices allow at once: there is memory, or a message.
            bool either = true;
            std::string which;
            const size_t large[] = { (size_t(2) << 30) - 1000, size_t(2) << 30, size_t(3) << 30 };
            for (size_t bytes : large)
            {
                messages = 0;
                void* ptr = gpuMalloc(device, bytes, memory);
                either = either && messages == (ptr != nullptr ? 0 : 1);
                which += ptr != nullptr ? " yes" : " no";
                gpuFree(device, ptr);
            }
            check(either, std::string(name) + ": just under 2 GB, 2 GB and 3 GB at once:" + which);
            void* small = gpuMalloc(device, 1000, memory);
            check(small != nullptr && !test::validationFailed(), std::string(name) + ": there is memory after that, and nothing invalid was asked for");
            gpuFree(device, small);
            const GpuMemoryStats after = gpuMemoryStats(device, memory);
            check(after.used == before.used && after.allocations == before.allocations, std::string(name) + ": and none of it is left in use");
        }
        gpuSetMessageHook(nullptr);
    }

    // gpuMalloc's names: in messages, and in the list of what was never freed.
    void testNames(uint32_t deviceIndex)
    {
        gpuSetMessageHook(onMessage);
        const auto has = [](const std::string& part)
        { return lastMessage.find(part) != std::string::npos; };

        auto device = gpuCreateDevice(deviceIndex);
        messages = 0;
        {
            std::string name = "shadow map"; // which doesn't live as long
            gpuMalloc(device, 5000, MEMORY_GPU, name.c_str());
            name = "overwritten";
        }
        check(gpuMalloc(device, size_t(1) << 50, MEMORY_GPU, "too large") == nullptr && messages == 1 && has("\"too large\""), "names: in the message about too much memory");
        check(gpuMalloc(device, size_t(1) << 50, MEMORY_DESCRIPTOR, "too many") == nullptr && messages == 2 && has("\"too many\""), "names: and that of MEMORY_DESCRIPTOR");

        const GpuTextureDesc desc = { .dimensions = { 64, 64 }, .format = FORMAT_RGBA8_UNORM };
        const auto [size, align] = gpuTextureSizeAlign(device, desc);
        char* memory = static_cast<char*>(gpuMalloc(device, size + align, align, MEMORY_GPU, "a texture's"));
        check(gpuCreateTexture(device, desc, memory + align / 2) == nullptr && messages == 3 && has("\"a texture's\""), "names: in the message about a texture's alignment");
        gpuFree(device, memory);

        gpuMalloc(device, 300000, 4096, MEMORY_DEFAULT, "vertices");
        gpuMalloc(device, 100, MEMORY_READBACK);
        gpuMalloc(device, 700000, MEMORY_DESCRIPTOR, "texture heap");
        gpuFree(device, gpuMalloc(device, 100000, MEMORY_DEFAULT, "freed"));
        gpuFree(device, gpuMalloc(device, 100000, MEMORY_DESCRIPTOR, "freed"));
        gpuDestroyDevice(device);
        check(messages == 4 && lastMessage == "never freed: 4 allocations"
                                              "\n  \"texture heap\", 700000 bytes of MEMORY_DESCRIPTOR"
                                              "\n  \"vertices\", 300032 bytes of MEMORY_DEFAULT"
                                              "\n  \"shadow map\", 5120 bytes of MEMORY_GPU"
                                              "\n  without a name, 256 bytes of MEMORY_READBACK",
              "names: what was never freed is listed, the largest first");

        device = gpuCreateDevice(deviceIndex);
        for (int i = 0; i < 12; i++)
        {
            gpuMalloc(device, 1000);
        }
        gpuDestroyDevice(device);
        check(messages == 5 && has("never freed: 12 allocations") && has("and 2 more"), "names: a long list is cut short");

        // All queues have the library's own memory by then.
        device = gpuCreateDevice(deviceIndex);
        for (QUEUE kind : { QUEUE_GRAPHICS, QUEUE_COMPUTE, QUEUE_TRANSFER })
        {
            gpuDestroyQueue(gpuCreateQueue(device, kind));
        }
        gpuDestroyDevice(device);
        check(messages == 5, "names: there is no message if all was freed, as for what the library allocates itself");
        gpuSetMessageHook(nullptr);
    }
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);

    testRangeAllocator();

    gpuCreateInstance();
    test::beginValidationCapture();

    auto device = gpuCreateDevice(args.device);
    if (!device)
    {
        std::cerr << "FAIL [memory]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    testPools(device);
    testTooMuch(device);
    gpuDestroyDevice(device);
    testNames(args.device);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [memory]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [memory]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [memory]\n";
    return 0;
}
