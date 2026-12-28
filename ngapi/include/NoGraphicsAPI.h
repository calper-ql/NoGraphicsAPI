#ifndef NO_GRAPHICS_API_H
#define NO_GRAPHICS_API_H

#ifdef __cplusplus

#include "NoGraphicsAPI_Impl.h"

#define AccelerationStructure void*

#else
#define alignas(x) // do nothing in shader

#define AccelerationStructure uint64_t

#endif

// The texture heap, and typed indices into it: Tex2D, Tex3D, RWTex2D, ...
#include "Texture.h"

// Software samplers: plain-data sampler state with shader-code filtering.
#include "Sampler.h"

#endif // NO_GRAPHICS_API_H