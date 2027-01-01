#ifndef NO_GRAPHICS_API_H
// Always part of NoGraphicsAPI.h, whichever of the two is included.
#include "NoGraphicsAPI.h"
#elif !defined(NO_GRAPHICS_API_TEXTURE_H)
#define NO_GRAPHICS_API_TEXTURE_H

// Textures, as C++ and shaders share them.
//
// Every texture a shader uses is in one heap, whatever its type, and is known by its index there.
// The structs below are such an index (4 bytes) that also says what is at it, so that the compiler
// catches a 3D texture read as a 2D one. Put them in the data a shader is given:
//
//   struct Data { Tex2D albedo; Tex3D fog; RWTex3D fogOut; };
//
//   C++      data->albedo = gpuSetHeapTexture<Tex2D>(heap, 0, albedoTexture);
//            data->fog    = gpuSetHeapTexture<Tex3D>(heap, 1, fogTexture);
//            data->fogOut = gpuSetHeapTexture<RWTex3D>(heap, 2, fogTexture, { .baseMip = 1 });
//
//   shader   float4 a = linearWrap().Sample(data->albedo, uv);   // filtered (see Sampler.h)
//            float4 b = data->fog[cell];                         // one texel of mip 0
//            float4 c = data->fog.Load(int4(cell, mip));         // one texel of any mip
//            data->fogOut[cell] = b + c;
//            data->fog.get()                                     // the Texture3D<float4> itself
//
// Tex2D and the like read any format as float4, except the integer ones (_UINT and _SINT): those are
// read and written through Tex2DUint, RWTex2DInt and so on, as uint4 and int4. Cubes can't be written
// as cubes: RWTex2DArray writes their faces, one per layer, in the order +X -X +Y -Y +Z -Z.
//
// Threads or pixels side by side may each use a texture of their own, as with a material per triangle.
//
// A plain uint and the heaps (textureHeap[i], textureHeap3D[i], ...) work too, but nothing then checks
// that the name used matches the texture at that index, and an i that differs between threads side by
// side has to be marked, or some of them get another's texture: textureHeap[NonUniformResourceIndex(i)].

#ifdef __cplusplus

#define NGAPI_TEXTURE_INDEX(textureType, isWritable) \
    uint index;                                      \
    static constexpr TEXTURE type = textureType;     \
    static constexpr bool writable = isWritable;
#define NGAPI_TEXTURE(type, heap, texture, texel, coord, loadCoord) NGAPI_TEXTURE_INDEX(type, false)
#define NGAPI_TEXTURE_CUBE(type, heap, texture, texel) NGAPI_TEXTURE_INDEX(type, false)
#define NGAPI_TEXTURE_RW(type, heap, texture, texel, coord) NGAPI_TEXTURE_INDEX(type, true)

#else

// The heaps: one array of descriptors, declared once for each type of texture in it. Slang would warn
// that they overlap, which is the idea.
#define NGAPI_TEXTURE_HEAP(texture, name, nameUint, nameInt) \
    [[vk::binding(0, 0)]] texture<float4> name[];            \
    [[vk::binding(0, 0)]] texture<uint4> nameUint[];         \
    [[vk::binding(0, 0)]] texture<int4> nameInt[];
#define NGAPI_RW_TEXTURE_HEAP(texture, name, nameUint, nameInt)                      \
    [[vk::binding(0, 1)]] [[vk::image_format("unknown")]] texture<float4> name[];    \
    [[vk::binding(0, 1)]] [[vk::image_format("unknown")]] texture<uint4> nameUint[]; \
    [[vk::binding(0, 1)]] [[vk::image_format("unknown")]] texture<int4> nameInt[];

#pragma warning(push)
#pragma warning(disable : 39001)
// clang-format off
NGAPI_TEXTURE_HEAP(Texture1D,      textureHeap1D,      textureHeap1DUint,      textureHeap1DInt)
NGAPI_TEXTURE_HEAP(Texture2D,      textureHeap,        textureHeapUint,        textureHeapInt)
NGAPI_TEXTURE_HEAP(Texture3D,      textureHeap3D,      textureHeap3DUint,      textureHeap3DInt)
NGAPI_TEXTURE_HEAP(Texture1DArray, textureHeap1DArray, textureHeap1DArrayUint, textureHeap1DArrayInt)
NGAPI_TEXTURE_HEAP(Texture2DArray, textureHeap2DArray, textureHeap2DArrayUint, textureHeap2DArrayInt)
[[vk::binding(0, 0)]] TextureCube<float4> textureHeapCube[];
[[vk::binding(0, 0)]] TextureCubeArray<float4> textureHeapCubeArray[];

NGAPI_RW_TEXTURE_HEAP(RWTexture1D,      rwTextureHeap1D,      rwTextureHeap1DUint,      rwTextureHeap1DInt)
NGAPI_RW_TEXTURE_HEAP(RWTexture2D,      rwTextureHeap,        rwTextureHeapUint,        rwTextureHeapInt)
NGAPI_RW_TEXTURE_HEAP(RWTexture3D,      rwTextureHeap3D,      rwTextureHeap3DUint,      rwTextureHeap3DInt)
NGAPI_RW_TEXTURE_HEAP(RWTexture1DArray, rwTextureHeap1DArray, rwTextureHeap1DArrayUint, rwTextureHeap1DArrayInt)
NGAPI_RW_TEXTURE_HEAP(RWTexture2DArray, rwTextureHeap2DArray, rwTextureHeap2DArrayUint, rwTextureHeap2DArrayInt)
// clang-format on
#pragma warning(pop)

#define NGAPI_TEXTURE(type, heap, texture, texel, coord, loadCoord) \
    uint index;                                                     \
    texture<texel> get()                                            \
    {                                                               \
        return heap[NonUniformResourceIndex(index)];                \
    }                                                               \
    texel Load(loadCoord at)                                        \
    {                                                               \
        return heap[NonUniformResourceIndex(index)].Load(at);       \
    }                                                               \
    __subscript(coord at)->texel                                    \
    {                                                               \
        get                                                         \
        {                                                           \
            return heap[NonUniformResourceIndex(index)][at];        \
        }                                                           \
    }
#define NGAPI_TEXTURE_CUBE(type, heap, texture, texel) \
    uint index;                                        \
    texture<texel> get()                               \
    {                                                  \
        return heap[NonUniformResourceIndex(index)];   \
    }
#define NGAPI_TEXTURE_RW(type, heap, texture, texel, coord)                        \
    uint index;                                                                    \
    texture<texel> get()                                                           \
    {                                                                              \
        return heap[NonUniformResourceIndex(index)];                               \
    }                                                                              \
    __subscript(coord at)->texel                                                   \
    {                                                                              \
        get                                                                        \
        {                                                                          \
            return heap[NonUniformResourceIndex(index)][at];                       \
        }                                                                          \
        [nonmutating] set { heap[NonUniformResourceIndex(index)][at] = newValue; } \
    }

#endif // __cplusplus

// clang-format off

// To read. `[coord]` is a texel of mip 0, `Load` one of any mip: its last coordinate is the mip. In an
// array, the layer comes after the position: Tex2DArray[uint3(x, y, layer)].
struct Tex1D          { NGAPI_TEXTURE(TEXTURE_1D,       textureHeap1D,          Texture1D,      float4, uint,  int2) };
struct Tex2D          { NGAPI_TEXTURE(TEXTURE_2D,       textureHeap,            Texture2D,      float4, uint2, int3) };
struct Tex3D          { NGAPI_TEXTURE(TEXTURE_3D,       textureHeap3D,          Texture3D,      float4, uint3, int4) };
struct Tex1DArray     { NGAPI_TEXTURE(TEXTURE_1D_ARRAY, textureHeap1DArray,     Texture1DArray, float4, uint2, int3) };
struct Tex2DArray     { NGAPI_TEXTURE(TEXTURE_2D_ARRAY, textureHeap2DArray,     Texture2DArray, float4, uint3, int4) };
struct TexCube        { NGAPI_TEXTURE_CUBE(TEXTURE_CUBE,       textureHeapCube,      TextureCube,      float4) };
struct TexCubeArray   { NGAPI_TEXTURE_CUBE(TEXTURE_CUBE_ARRAY, textureHeapCubeArray, TextureCubeArray, float4) };

struct Tex1DUint      { NGAPI_TEXTURE(TEXTURE_1D,       textureHeap1DUint,      Texture1D,      uint4,  uint,  int2) };
struct Tex2DUint      { NGAPI_TEXTURE(TEXTURE_2D,       textureHeapUint,        Texture2D,      uint4,  uint2, int3) };
struct Tex3DUint      { NGAPI_TEXTURE(TEXTURE_3D,       textureHeap3DUint,      Texture3D,      uint4,  uint3, int4) };
struct Tex1DArrayUint { NGAPI_TEXTURE(TEXTURE_1D_ARRAY, textureHeap1DArrayUint, Texture1DArray, uint4,  uint2, int3) };
struct Tex2DArrayUint { NGAPI_TEXTURE(TEXTURE_2D_ARRAY, textureHeap2DArrayUint, Texture2DArray, uint4,  uint3, int4) };

struct Tex1DInt       { NGAPI_TEXTURE(TEXTURE_1D,       textureHeap1DInt,       Texture1D,      int4,   uint,  int2) };
struct Tex2DInt       { NGAPI_TEXTURE(TEXTURE_2D,       textureHeapInt,         Texture2D,      int4,   uint2, int3) };
struct Tex3DInt       { NGAPI_TEXTURE(TEXTURE_3D,       textureHeap3DInt,       Texture3D,      int4,   uint3, int4) };
struct Tex1DArrayInt  { NGAPI_TEXTURE(TEXTURE_1D_ARRAY, textureHeap1DArrayInt,  Texture1DArray, int4,   uint2, int3) };
struct Tex2DArrayInt  { NGAPI_TEXTURE(TEXTURE_2D_ARRAY, textureHeap2DArrayInt,  Texture2DArray, int4,   uint3, int4) };

// To read and write: one mip, chosen by the view.
struct RWTex1D          { NGAPI_TEXTURE_RW(TEXTURE_1D,       rwTextureHeap1D,          RWTexture1D,      float4, uint) };
struct RWTex2D          { NGAPI_TEXTURE_RW(TEXTURE_2D,       rwTextureHeap,            RWTexture2D,      float4, uint2) };
struct RWTex3D          { NGAPI_TEXTURE_RW(TEXTURE_3D,       rwTextureHeap3D,          RWTexture3D,      float4, uint3) };
struct RWTex1DArray     { NGAPI_TEXTURE_RW(TEXTURE_1D_ARRAY, rwTextureHeap1DArray,     RWTexture1DArray, float4, uint2) };
struct RWTex2DArray     { NGAPI_TEXTURE_RW(TEXTURE_2D_ARRAY, rwTextureHeap2DArray,     RWTexture2DArray, float4, uint3) };

struct RWTex1DUint      { NGAPI_TEXTURE_RW(TEXTURE_1D,       rwTextureHeap1DUint,      RWTexture1D,      uint4,  uint) };
struct RWTex2DUint      { NGAPI_TEXTURE_RW(TEXTURE_2D,       rwTextureHeapUint,        RWTexture2D,      uint4,  uint2) };
struct RWTex3DUint      { NGAPI_TEXTURE_RW(TEXTURE_3D,       rwTextureHeap3DUint,      RWTexture3D,      uint4,  uint3) };
struct RWTex1DArrayUint { NGAPI_TEXTURE_RW(TEXTURE_1D_ARRAY, rwTextureHeap1DArrayUint, RWTexture1DArray, uint4,  uint2) };
struct RWTex2DArrayUint { NGAPI_TEXTURE_RW(TEXTURE_2D_ARRAY, rwTextureHeap2DArrayUint, RWTexture2DArray, uint4,  uint3) };

struct RWTex1DInt       { NGAPI_TEXTURE_RW(TEXTURE_1D,       rwTextureHeap1DInt,       RWTexture1D,      int4,   uint) };
struct RWTex2DInt       { NGAPI_TEXTURE_RW(TEXTURE_2D,       rwTextureHeapInt,         RWTexture2D,      int4,   uint2) };
struct RWTex3DInt       { NGAPI_TEXTURE_RW(TEXTURE_3D,       rwTextureHeap3DInt,       RWTexture3D,      int4,   uint3) };
struct RWTex1DArrayInt  { NGAPI_TEXTURE_RW(TEXTURE_1D_ARRAY, rwTextureHeap1DArrayInt,  RWTexture1DArray, int4,   uint2) };
struct RWTex2DArrayInt  { NGAPI_TEXTURE_RW(TEXTURE_2D_ARRAY, rwTextureHeap2DArrayInt,  RWTexture2DArray, int4,   uint3) };

// clang-format on

#ifdef __cplusplus

// Puts a view of `texture` at heap[index], and returns that index as the T it now is: T, one of the
// structs above, decides the view's type and whether shaders may write to it. `heap` is the CPU
// pointer. The view is all of the texture unless `view` says otherwise, or, for a T without layers,
// one layer: gpuSetHeapTexture<Tex2D>(heap, i, cube, { .baseLayer = 2 }) is a cube's third face.
template <typename T>
T gpuSetHeapTexture(GpuTextureDescriptor* heap, uint32_t index, GpuTexture texture, GpuViewDesc view = {})
{
    view.type = T::type;
    heap[index] = T::writable ? gpuRWTextureViewDescriptor(texture, view) : gpuTextureViewDescriptor(texture, view);
    return T{ index };
}

#endif // __cplusplus

#endif // NO_GRAPHICS_API_TEXTURE_H
