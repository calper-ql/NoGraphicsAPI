#ifndef TESTS_SHADERS_TEXTURES_H
#define TESTS_SHADERS_TEXTURES_H

#include "NoGraphicsAPI.h"

// Which member of TextureSet a shader uses.
#define USE_1D 0
#define USE_2D 1
#define USE_3D 2
#define USE_1D_ARRAY 3
#define USE_2D_ARRAY 4
#define USE_CUBE 5
#define USE_CUBE_ARRAY 6

struct TextureSet
{
    Tex1D tex1D;
    Tex2D tex2D;
    Tex3D tex3D;
    Tex1DArray tex1DArray;
    Tex2DArray tex2DArray;
    TexCube cube;
    TexCubeArray cubeArray;
};

struct RWTextureSet
{
    RWTex1D tex1D;
    RWTex2D tex2D;
    RWTex3D tex3D;
    RWTex1DArray tex1DArray;
    RWTex2DArray tex2DArray;
};

// loadTexels: results[i] = the texel at (x, y, z), i counting x first, of one mip.
// Dispatched with `size` groups; z is the layer in an array.
struct alignas(16) LoadData
{
    float4* results;
    TextureSet textures;
    uint3 size;
    uint use;
    uint mip;
    uint bySubscript; // textures[at] rather than textures.Load(at, mip)
};

// storeTexels: writes texels[i] (RGBA8) to the texel at (x, y, z).
struct alignas(16) StoreData
{
    uint* texels;
    RWTextureSet textures;
    uint use;
    uint3 size;
};

// sampleTexture: results[i] = the texture sampled at positions[i].
struct alignas(16) SampleData
{
    float4* positions;
    float4* results;
    TextureSet textures;
    uint use;
    float lod;
    uint linear;
};

// compareDepth: results[i] = positions[i].w compared (less or equal) with the depth at positions[i].xyz.
struct alignas(16) CompareData
{
    float4* positions;
    float* results;
    Tex2D tex2D;
    Tex2DArray tex2DArray;
};

// integers: out[at] = in[at] + 1, and in[at] to results.
struct alignas(16) IntegerData
{
    uint4* results;
    Tex2DUint in2D;
    Tex3DUint in3D;
    Tex2DInt inSigned;
    RWTex2DUint out2D;
    RWTex3DUint out3D;
    RWTex2DInt outSigned;
};

// mixedTextures: neighbouring threads each use a texture of their own. Three results for each,
// its texel sampled, loaded and loaded through the heap; and texel + 0.25 to its output.
struct alignas(16) MixedData
{
    Tex2D* textures;
    RWTex2D* outputs;
    float4* results;
};

// samplerLimits: samplers with values beyond what there is. Their lod, rounded, comes back from `mips`, and
// with the others results[i] = a position of 1.25 in `corners`.
#define LIMITED_LODS 8
#define LIMITED_MODES 6
struct alignas(16) LimitsData
{
    float4* results;
    Tex2D mips;
    Tex3D corners;
};

#endif // TESTS_SHADERS_TEXTURES_H
