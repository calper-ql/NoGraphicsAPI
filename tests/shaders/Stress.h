#ifndef TESTS_SHADERS_STRESS_H
#define TESTS_SHADERS_STRESS_H

#include "NoGraphicsAPI.h"

// A tile's width and height in pixels.
#define STRESS_TILE 16

// How a tile's texture is read.
#define STRESS_1D 0
#define STRESS_2D 1
#define STRESS_3D 2
#define STRESS_1D_ARRAY 3
#define STRESS_2D_ARRAY 4

// The simulation's state, and the image it draws.
#define STRESS_STATE 1024
#define STRESS_IMAGE 64

// What is in a texture: RGBA8, different for every texel of every texture. `slice` is the layer, or
// the depth in a 3D texture.
inline uint stressTexel(uint texture, uint mip, uint slice, uint x, uint y)
{
    uint h = texture * 0x9E3779B1u + mip * 0x85EBCA77u + slice * 0xC2B2AE3Du + x * 0x27D4EB2Fu + y * 0x165667B1u;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}

// The simulation: what one of its two dispatches makes of a number.
inline uint stressStep(uint number, uint i)
{
    return number * 1664525u + 1013904223u + i;
}

// StressPixel: a pixel shows texel (at + its place in the tile) of a mip, wrapped around at `size`.
struct alignas(16) StressTile
{
    uint index; // in the texture heap
    uint use;
    uint mip;
    uint layer;
    uint4 at;
    uint4 size;
};

// simulate: to[i] = stressStep(from[i]), or of 0 without `from`.
struct alignas(16) StressSimulateData
{
    uint* from;
    uint* to;
};

// paint: the texels of texture `id`, mip 0.
struct alignas(16) StressPaintData
{
    RWTex2D image;
    uint id;
};

// post: copies a texture.
struct alignas(16) StressPostData
{
    Tex2D from;
    RWTex2D to;
    uint2 size;
};

#endif // TESTS_SHADERS_STRESS_H
