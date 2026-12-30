#ifndef NGAPI_TEST_QUEUES_LAYER_H
#define NGAPI_TEST_QUEUES_LAYER_H

#include <cstdint>
#include <vector>

// What queues_layer.cpp saw the library do. Not to be read while other threads submit.
struct QueuesLayerLog
{
    struct Semaphore
    {
        uint64_t handle;
        uint64_t value;
    };
    struct Submission
    {
        uint32_t family;
        uint32_t index; // in the family
        uint32_t commandBuffers;
        std::vector<Semaphore> waits;
        std::vector<Semaphore> signals;
    };
    std::vector<Submission> submissions;
    // Buffers and images made to be shared by queue families, and not.
    uint32_t sharedBuffers = 0;
    uint32_t ownBuffers = 0;
    uint32_t sharedImages = 0;
    uint32_t ownImages = 0;
    uint32_t commandPools = 0;
    uint32_t mostSignals = 0; // of a batch, whose signals have no order
    uint32_t stuck = 0;       // submissions waiting for something that was never submitted
    uint32_t staleEvents = 0; // events set again without being reset: waiting for them doesn't wait
    uint32_t commands = 0;    // recorded, that use memory: copies, dispatches, builds and render passes
    uint32_t waitForAll = 0;  // those with a barrier for everything since the one before
};

// Exported by the layer, by this name.
using QueuesLayerLogFunction = QueuesLayerLog* (*)();
#define NGAPI_TEST_QUEUES_LAYER_LOG "queuesLayerLog"

#endif // NGAPI_TEST_QUEUES_LAYER_H
