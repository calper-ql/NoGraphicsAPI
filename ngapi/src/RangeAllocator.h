#pragma once

// Vega: the ranges of one memory block (gpuMalloc's pools, docs/profiling.md "GPU memory"): which
// bytes are free, the smallest free range that takes a request at its alignment handed out, a freed
// range joined to the free ones beside it. Each operation O(log n) in the free ranges. Plain C++: no
// Vulkan, tested on its own (vega_profiler_tests, "[gpu_pool]").

#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <utility>

class RangeAllocator
{
public:
    static constexpr uint64_t kNone = UINT64_MAX;

    explicit RangeAllocator(uint64_t size = 0) : size_(size)
    {
        if (size > 0)
        {
            insert(0, size);
        }
    }

    uint64_t size() const { return size_; }
    uint64_t freeBytes() const { return free_; }
    uint64_t largestFree() const { return bySize_.empty() ? 0 : std::prev(bySize_.end())->first; }
    size_t freeRanges() const { return byOffset_.size(); }

    // The offset of `bytes` at `align` (a power of two), or kNone when no free range takes it.
    uint64_t allocate(uint64_t bytes, uint64_t align)
    {
        if (bytes == 0)
        {
            bytes = 1;
        }
        if (align == 0)
        {
            align = 1;
        }
        // The smallest ranges first; one whose start the alignment pushes too far is passed over.
        // Past a few of those, the first that holds bytes + align - 1 always fits.
        auto it = bySize_.lower_bound({ bytes, 0 });
        for (int tries = 0; it != bySize_.end(); ++it, ++tries)
        {
            if (tries == 16)
            {
                it = bySize_.lower_bound({ bytes + align - 1, 0 });
                if (it == bySize_.end())
                {
                    return kNone;
                }
            }
            const uint64_t start = it->second;
            const uint64_t length = it->first;
            const uint64_t aligned = (start + align - 1) & ~(align - 1);
            const uint64_t pad = aligned - start;
            if (pad + bytes > length)
            {
                continue;
            }
            erase(start, length);
            if (pad > 0)
            {
                insert(start, pad);
            }
            if (length - pad - bytes > 0)
            {
                insert(aligned + bytes, length - pad - bytes);
            }
            return aligned;
        }
        return kNone;
    }

    // Gives back [offset, offset + bytes), as allocate handed it out.
    void free(uint64_t offset, uint64_t bytes)
    {
        if (bytes == 0)
        {
            bytes = 1;
        }
        uint64_t start = offset;
        uint64_t length = bytes;
        auto next = byOffset_.lower_bound(offset);
        if (next != byOffset_.begin())
        {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset)
            {
                start = prev->first;
                length += prev->second;
                erase(prev->first, prev->second);
            }
        }
        next = byOffset_.lower_bound(offset);
        if (next != byOffset_.end() && next->first == offset + bytes)
        {
            length += next->second;
            erase(next->first, next->second);
        }
        insert(start, length);
    }

private:
    void insert(uint64_t start, uint64_t length)
    {
        byOffset_.emplace(start, length);
        bySize_.emplace(length, start);
        free_ += length;
    }

    void erase(uint64_t start, uint64_t length)
    {
        byOffset_.erase(start);
        bySize_.erase({ length, start });
        free_ -= length;
    }

    uint64_t size_ = 0;
    uint64_t free_ = 0;
    std::map<uint64_t, uint64_t> byOffset_;     // a free range's start -> its length
    std::set<std::pair<uint64_t, uint64_t>> bySize_;  // (its length, its start)
};
