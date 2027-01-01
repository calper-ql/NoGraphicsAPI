# Textures

Every texture a shader uses is in one heap, whatever its type, and shaders know
it by its index there. `Tex2D`, `Tex3D` and the like are such an index, 4 bytes,
that also says what is at it.

- [Types](#types)
- [Creating one](#creating-one)
- [Copying to and from memory](#copying-to-and-from-memory)
- [Mips](#mips)
- [Giving it to a shader](#giving-it-to-a-shader)
- [In a shader](#in-a-shader)
- [Views: part of a texture](#views-part-of-a-texture)
- [Formats](#formats)
- [The heap](#the-heap)
- [When something isn't possible](#when-something-isnt-possible)

## Types

| Texture | `dimensions` | Read as | Written as |
| --- | --- | --- | --- |
| `TEXTURE_1D` | `{ w }` | `Tex1D` | `RWTex1D` |
| `TEXTURE_2D` | `{ w, h }` | `Tex2D` | `RWTex2D` |
| `TEXTURE_3D` | `{ w, h, d }` | `Tex3D` | `RWTex3D` |
| `TEXTURE_CUBE` | `{ w, w }` | `TexCube` | `RWTex2DArray`, a face per layer |
| `TEXTURE_1D_ARRAY` | `{ w }`, and `layerCount` | `Tex1DArray` | `RWTex1DArray` |
| `TEXTURE_2D_ARRAY` | `{ w, h }`, and `layerCount` | `Tex2DArray` | `RWTex2DArray` |
| `TEXTURE_CUBE_ARRAY` | `{ w, w }`, and `layerCount`, 6 per cube | `TexCubeArray` | `RWTex2DArray` |

These are for formats that read as floats, which includes `_UNORM` and `_SRGB`.
Integer formats have types of their own: `Tex2DUint` and `RWTex3DUint` for
`_UINT`, `Tex2DInt` and `RWTex3DInt` for `_SINT`, and so on for each type but
cubes.

A 3D texture and a 2D array look alike in memory, but a 3D one is filtered
between its slices and halves in depth with each mip; an array does neither.

## Creating one

Describe it, ask how much memory it takes, and create it there:

```cpp
GpuTextureDesc desc = {
    .type = TEXTURE_3D,
    .dimensions = { 128, 128, 64 },
    .mipCount = ALL_MIPS,
    .format = FORMAT_RGBA16_FLOAT,
    .usage = USAGE_SAMPLED | USAGE_STORAGE | USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC
};
GpuTextureSizeAlign size = gpuTextureSizeAlign(device, desc);
void* fogMemory = gpuMalloc(device, size.size, size.align, MEMORY_GPU);
GpuTexture fog = gpuCreateTexture(device, desc, fogMemory);
```

`usage` has to name everything that will be done with it:

| Usage | For |
| --- | --- |
| `USAGE_SAMPLED` | Reading in shaders: `Tex2D` and so on |
| `USAGE_STORAGE` | Writing in shaders: `RWTex2D` and so on |
| `USAGE_COLOR_ATTACHMENT` | [Drawing](drawing.md#render-passes) to it |
| `USAGE_DEPTH_STENCIL_ATTACHMENT` | Using it as a depth target |
| `USAGE_TRANSFER_DST` | `gpuCopyToTexture`, and being the destination of a blit |
| `USAGE_TRANSFER_SRC` | `gpuCopyFromTexture`, and being the source of a blit |

Destroy it before freeing its memory, once the GPU is done with it:

```cpp
gpuDestroyTexture(fog);
gpuFree(device, fogMemory);
```

Creating a texture doesn't wait for the GPU: the next `gpuSubmit` sets it up. A
texture can be destroyed as soon as the work that uses it is done.

## Copying to and from memory

```cpp
gpuCopyToTexture(commandBuffer, pixels, albedo);
gpuCopyFromTexture(commandBuffer, readback, albedo);
```

`pixels` and `readback` are GPU pointers. That copies all of mip 0, with the
texels tightly packed: row after row, then slice after slice, then layer after
layer. `gpuTextureDataSize` tells how many bytes it is.

A `GpuTextureRegion` picks a mip, layers and a box in them. What it leaves out
means all there is:

```cpp
gpuCopyToTexture(commandBuffer, face, cube, { .baseLayer = 3, .layerCount = 1 });
gpuCopyToTexture(commandBuffer, tile, albedo, { .offset = { 64, 0 }, .size = { 16, 16 } });
gpuCopyToTexture(commandBuffer, smaller, albedo, { .mip = 1 });
```

If the rows in memory have gaps between them, a `GpuTextureLayout` says how far
apart they start, in bytes:

```cpp
gpuCopyToTexture(commandBuffer, padded, albedo, {}, { .rowPitch = 2048 });
```

The faces of a cube are its layers, in the order +X, -X, +Y, -Y, +Z, -Z.

## Mips

`.mipCount = ALL_MIPS` makes room for every mip, down to 1 x 1 x 1. To fill them,
copy each from memory, or make each from the one before:

```cpp
for (uint8_t mip = 1; mip < gpuMipCount(desc.dimensions); mip++)
{
    const uint8_t previous = mip - 1;
    gpuBarrier(commandBuffer, STAGE_TRANSFER, STAGE_TRANSFER);
    gpuBlitTexture(commandBuffer, fog, fog, { .mip = mip }, { .mip = previous }, FILTER_LINEAR);
}
gpuBarrier(commandBuffer, STAGE_TRANSFER, STAGE_COMPUTE);
```

That works for every type, in every layer at once. The device has to be able to
blit the format: compressed ones can't be, so bring their mips from a file.

`gpuBlitTexture` scales any region to any other, also between textures and
formats, and from a 2D texture to a slice of a 3D one or a face of a cube. It
can't filter integers or depth, and takes the nearest texel for those. Depth can
only go to the same format.

## Giving it to a shader

Put the index in the [data the shader gets](memory.md#giving-a-shader-its-data):

```cpp
struct alignas(16) FogData
{
    Tex2D albedo;
    Tex3D fog;      // read
    RWTex3D fogOut; // written
};
```

`gpuSetHeapTexture` puts a texture in the heap and returns its index:

```cpp
auto heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR));

data->albedo = gpuSetHeapTexture<Tex2D>(heap, 0, albedo);
data->fog = gpuSetHeapTexture<Tex3D>(heap, 1, fog);
data->fogOut = gpuSetHeapTexture<RWTex3D>(heap, 2, nextFog);
```

Each command buffer that uses textures needs the heap, before its first render
pass or dispatch:

```cpp
gpuSetActiveTextureHeapPtr(commandBuffer, gpuHostToDevicePointer(device, heap));
```

## In a shader

The index is the texture:

```hlsl
float4 a = linearClamp().SampleLevel(data->albedo, uv, 0); // filtered
float4 b = data->fog[cell];                                // one texel, of mip 0
float4 c = data->fog.Load(int4(cell, mip));                // one texel, of any mip
data->fogOut[cell] = b + c;
```

- `[ ]` takes the texel's position; in an array, the layer comes after it:
  `data->layers[uint3(x, y, layer)]`. `Load` takes the mip after that.
- Cubes can only be sampled. To load a texel, view the cube as a `Tex2DArray`.
- Sampling is in [Samplers](samplers.md).
- `data->fog.get()` is slang's own `Texture3D<float4>`, for the rest of what it
  can do, such as `GetDimensions`.
- Using an index as another type of texture, or with the wrong number of
  coordinates, doesn't compile.
- Neighbouring pixels or threads may each use a different texture, as with a
  material per triangle. (Not with slang 2026.4 to 2026.10.2, which compile that
  wrongly.)
- Atomic operations don't work on textures. Use a buffer.

After writing a texture, a [barrier](synchronization.md#barriers) is needed
before reading it. There is nothing else to track: no layouts or states.

## Views: part of a texture

A `GpuViewDesc` puts part of a texture in the heap, or shows it as something
else:

```cpp
gpuSetHeapTexture<Tex2D>(heap, 3, cube, { .baseLayer = 4 });                // one face
gpuSetHeapTexture<Tex2DArray>(heap, 4, cube);                               // all six, as layers
gpuSetHeapTexture<RWTex3D>(heap, 5, fog, { .baseMip = 1 });                 // one mip, to write
gpuSetHeapTexture<Tex2D>(heap, 6, albedo, { .format = FORMAT_RGBA8_SRGB }); // UNORM read as sRGB
```

- To read, a view has every mip from `baseMip` on, unless `mipCount` says fewer.
  To write, it has one: `baseMip`.
- In the shader, the view's first mip and first layer are 0.
- A 1D texture can be viewed as 1D or 1D array, a 3D one only as 3D, and the
  rest as 2D or 2D array. Only cubes can be viewed as cubes.
- `format` can only change between a `_UNORM` format and its `_SRGB` twin. Few
  devices write to sRGB formats, so write to them through the `_UNORM` one.

`gpuTextureViewDescriptor` and `gpuRWTextureViewDescriptor` make the heap entry
without the typed index.

## Formats

| Formats | Notes |
| --- | --- |
| `R8`, `RG8`, `RGBA8`, `BGRA8`, `R16`, `RGB10_A2` `_UNORM` | Read as 0 to 1 |
| `RGBA8_SRGB`, `BGRA8_SRGB` | Colour images. Read as linear, filtered correctly. |
| `R16`, `RG16`, `RGBA16`, `R32`, `RG32`, `RGBA32`, `RG11B10` `_FLOAT` | HDR colour and data. Not every device can filter the 32-bit ones. |
| `R8`, `RGBA8`, `R16`, `RG16`, `RGBA16`, `R32`, `RG32`, `RGBA32` `_UINT`, `R32_SINT` | Never filtered; read through `Tex2DUint`, `Tex2DInt`, ... |
| `D32_FLOAT`, `D16_UNORM` | Depth targets. Read as the first component. |
| `D32_FLOAT_S8_UINT` | The same with a [stencil](drawing.md#stencil), which shaders and copies don't see. |
| `BC1`, `BC3`, `BC7` `_UNORM` and `_SRGB`, `BC4_UNORM`, `BC5_UNORM`, `BC6H_UFLOAT` | Compressed, in blocks of 4 x 4 texels. Only read and copied. |
| `RGB32_FLOAT` | For [vertices](raytracing.md); few devices have such textures |

What can be done with each differs between devices. Desktop ones have all of them
but `RGB32_FLOAT`; ask with `gpuTextureSupported`.

A region of a compressed texture starts and ends at whole blocks, or at the edge
of the mip. Pitches are from one row of blocks to the next.

## The heap

The heap is an array of `GpuTextureDescriptor` in `MEMORY_DESCRIPTOR`. Have as
many as you like, and set one per command buffer.

- Shaders reach 65,536 entries. `gpuCreateDevice(0, { .textureHeapSize = n })`
  changes that, up to what the device allows.
- Don't change an entry that work still on the GPU may use. Write a new one, or
  [wait](synchronization.md#submitting-and-waiting).
- Shaders must not use an entry that is empty, or whose texture was destroyed.
  That can crash the program or lose the device.

Plain `uint` indices work too, with `textureHeap[i]` for 2D, `textureHeap3D[i]`,
`rwTextureHeap[i]` and so on, but nothing then checks that the name matches the
texture. An index that differs between neighbouring pixels or threads must also
be marked, or some get another's texture:
`textureHeap[NonUniformResourceIndex(i)]`. `Tex2D` and the like do that
themselves. All the names are in
[`ngapi/include/Texture.h`](../ngapi/include/Texture.h).

On some devices the library has to convert the heap each time it is set. There,
`textureHeapSize` is also how many different views can exist at once, and it
takes memory: about 16 MB for 65,536.

## When something isn't possible

`gpuTextureSupported(device, desc)` says whether the device has such a texture.
If not, `gpuCreateTexture` returns `nullptr`.

The texture calls check what they are given. A mistake, such as a view of a mip
that isn't there or a region outside the texture, is explained in
[a message](errors.md#messages):

```
NoGraphicsAPI: can't create the cube texture (RGBA8_UNORM, 8 x 4 x 1, 1 mips, 6 layers): a cube's faces are square
```

Nothing is done then, so a refused view leaves its heap entry empty.
