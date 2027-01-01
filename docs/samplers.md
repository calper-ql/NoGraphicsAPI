# Samplers

There is no sampler object and no call to create one. A sampler is declared in
the shader code that uses it, with its whole definition, and runs on a real
hardware sampler that the library makes when it creates the pipeline.

Declared by name, outside any function, with every field:

```hlsl
//             name         min     mag     mip     U     V     W     aniso  border             compare       bias minLod maxLod
STATIC_SAMPLER(aniso16Wrap, LINEAR, LINEAR, LINEAR, WRAP, WRAP, WRAP, 16,    TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0,   LOD_UNBOUNDED)
```

The name is then a function that returns the sampler:

```hlsl
float4 color = aniso16Wrap().Sample(data->albedo, uv);         // picks the mip itself; pixel shaders only
float4 level = aniso16Wrap().SampleLevel(data->albedo, uv, 2); // from mip 2
```

Or inline, inside a function, without the three lod fields:

```hlsl
HwSampler sampler = INLINE_SAMPLER(LINEAR, LINEAR, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE);
float4 color = sampler.SampleLevel(data->albedo, uv, 0);
```

## Positions

What the position is depends on the type of the texture:

| Texture | Position |
| --- | --- |
| `Tex1D` | `float`, 0 to 1 |
| `Tex2D` | `float2`, 0 to 1 |
| `Tex3D` | `float3`, 0 to 1 |
| `Tex1DArray` | `float2`: x, then the layer (0, 1, 2, ...) |
| `Tex2DArray` | `float3`: x, y, then the layer |
| `TexCube` | `float3`: a direction, of any length |
| `TexCubeArray` | `float4`: a direction, then the cube |

Integer textures can't be sampled, only [loaded](textures.md#in-a-shader).

## Shadow maps

A sampler with a `compare` compares instead of reading: the result is 1 where
`depth <= stored`, here, 0 where not, and in between where it filters.

```hlsl
STATIC_SAMPLER(shadow, LINEAR, LINEAR, NEAREST, CLAMP, CLAMP, CLAMP, 1, OPAQUE_WHITE, COMPARE_LESS_EQUAL, 0.0, 0.0, LOD_UNBOUNDED)
```

```hlsl
float lit = shadow().SampleCmpLevelZero(data->shadowMap, uv, depth); // from mip 0
```

`SampleCmp` does the same but picks the mip itself, so only in pixel shaders. Both
take a `Tex2D`, `Tex2DArray`, `TexCube` or `TexCubeArray`.

## The fields

- **minFilter / magFilter**: `NEAREST` or `LINEAR`; how texels blend when the
  texture is minified (smaller on screen) or magnified.
- **mipFilter**: `NEAREST` takes the closest mip, `LINEAR` blends the two around
  it (trilinear).
- **addressU / addressV / addressW**: what is outside 0 to 1, along each axis.
  `WRAP` repeats, `CLAMP` extends the edge texel, `MIRROR` reflects, `BORDER`
  gives the border color, `MIRROR_CLAMP` reflects once and then clamps.
- **maxAnisotropy**: 1 is off. Up to 16 keeps surfaces seen at an angle sharp;
  more is the same as 16. Only with `Sample` and `SampleCmp`.
- **borderColor**: `TRANSPARENT_BLACK`, `OPAQUE_BLACK` or `OPAQUE_WHITE`, for
  `BORDER`.
- **compare**: `COMPARE_NONE`, or an operation such as `COMPARE_LESS_EQUAL` for
  the `SampleCmp` functions.
- **lodBias**: added to the mip; from -8 to 7.9375, in steps of 1/16.
- **minLod / maxLod**: the range of mips to use, 0 to 15.9375 in steps of 1/16.
  `LOD_UNBOUNDED` is no upper limit.

Of these three, what is beyond the range becomes the closest value in it.

## How it works

The declaration packs the definition into a number, which the library finds in
the compiled shader when it creates the pipeline: a specialization constant's
default for `STATIC_SAMPLER`, a tagged literal for `INLINE_SAMPLER`. It makes the
sampler, or reuses one that is the same, and puts the sampler's place in its own
heap where the number was. A device can have 1,023 different ones. The details are in
[`ngapi/include/Sampler.h`](../ngapi/include/Sampler.h).
