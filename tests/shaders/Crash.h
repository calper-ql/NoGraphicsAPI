#ifndef TESTS_SHADERS_CRASH_H
#define TESTS_SHADERS_CRASH_H

#include "NoGraphicsAPI.h"

struct alignas(16) CrashData
{
    uint* pointer; // what is wrong
    uint* result;
};

#endif // TESTS_SHADERS_CRASH_H
