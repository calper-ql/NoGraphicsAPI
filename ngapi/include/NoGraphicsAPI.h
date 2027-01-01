#ifndef NO_GRAPHICS_API_H
#define NO_GRAPHICS_API_H

// The version, for C++ and shaders; CMake reads it from here (cmake/Version.cmake). What changed in
// each, and when which number goes up, is in CHANGELOG.md.
#define NGAPI_VERSION_MAJOR 0
#define NGAPI_VERSION_MINOR 1
#define NGAPI_VERSION_PATCH 3

#ifdef __cplusplus

#include "NoGraphicsAPI_Impl.h"

#define AccelerationStructure void*

#else
#define alignas(x) // do nothing in shader

#define AccelerationStructure uint64_t

#ifdef NGAPI_METAL
// Metal can't make an acceleration structure of its address, so the library writes Metal's handle of it there.
RaytracingAccelerationStructure ngapiAccelerationStructure(uint64_t address)
{
    return *((DescriptorHandle<RaytracingAccelerationStructure>*)address);
}
#define RaytracingAccelerationStructure(address) ngapiAccelerationStructure(address)
#endif

#endif

// The texture heap, and typed indices into it: Tex2D, Tex3D, RWTex2D, ...
#include "Texture.h"

// Software samplers: plain-data sampler state with shader-code filtering.
#include "Sampler.h"

#endif // NO_GRAPHICS_API_H