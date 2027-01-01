#include "Textures.h"

STATIC_SAMPLER(nearestClamp, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(linearClamp, LINEAR, LINEAR, LINEAR, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(lessEqual, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_LESS_EQUAL, 0.0, 0.0, LOD_UNBOUNDED)

// Values beyond what a sampler can have: see testSamplerLimits.
#define LOD_SAMPLER(name, lodBias, minLod, maxLod) \
    STATIC_SAMPLER(name, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, lodBias, minLod, maxLod)
LOD_SAMPLER(biasHigh, 8.0, 0.0, LOD_UNBOUNDED)
LOD_SAMPLER(biasHigher, 100.0, 0.0, LOD_UNBOUNDED)
LOD_SAMPLER(biasLow, -8.5, 0.0, LOD_UNBOUNDED)
LOD_SAMPLER(minHigh, 0.0, 16.0, LOD_UNBOUNDED)
LOD_SAMPLER(minLow, 0.0, -1.0, LOD_UNBOUNDED)
LOD_SAMPLER(maxHigh, 0.0, 0.0, 15.97)
LOD_SAMPLER(maxLow, 0.0, 0.0, -1.0)
LOD_SAMPLER(within, -0.5, 0.0, 1.0)
STATIC_SAMPLER(noMode, NEAREST, NEAREST, NEAREST, 5, 6, 7, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(noColor, NEAREST, NEAREST, NEAREST, BORDER, BORDER, BORDER, 1, 3, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(anisotropyHigh, NEAREST, NEAREST, NEAREST, BORDER, BORDER, BORDER, 32, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(noComparison, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, 9, 0.0, 0.0, LOD_UNBOUNDED)

[numthreads(1, 1, 1)] void loadTexels(uint3 at : SV_DispatchThreadID, LoadData* data)
{
    TextureSet textures = data->textures;
    int mip = int(data->mip);
    bool bySubscript = data->bySubscript != 0;
    float4 texel = float4(-1.0);
    switch (data->use)
    {
    case USE_1D:
        texel = bySubscript ? textures.tex1D[at.x] : textures.tex1D.Load(int2(at.x, mip));
        break;
    case USE_2D:
        texel = bySubscript ? textures.tex2D[at.xy] : textures.tex2D.Load(int3(at.xy, mip));
        break;
    case USE_3D:
        texel = bySubscript ? textures.tex3D[at] : textures.tex3D.Load(int4(at, mip));
        break;
    case USE_1D_ARRAY:
        texel = bySubscript ? textures.tex1DArray[at.xz] : textures.tex1DArray.Load(int3(at.xz, mip));
        break;
    case USE_2D_ARRAY:
        texel = bySubscript ? textures.tex2DArray[at] : textures.tex2DArray.Load(int4(at, mip));
        break;
    }
    data->results[at.x + data->size.x * (at.y + data->size.y * at.z)] = texel;
}

    [numthreads(1, 1, 1)] void storeTexels(uint3 at : SV_DispatchThreadID, StoreData* data)
{
    RWTextureSet textures = data->textures;
    uint packed = data->texels[at.x + data->size.x * (at.y + data->size.y * at.z)];
    float4 texel = float4(uint4(packed, packed >> 8, packed >> 16, packed >> 24) & 0xff) / 255.0;
    switch (data->use)
    {
    case USE_1D:
        textures.tex1D[at.x] = texel;
        break;
    case USE_2D:
        textures.tex2D[at.xy] = texel;
        break;
    case USE_3D:
        textures.tex3D[at] = texel;
        break;
    case USE_1D_ARRAY:
        textures.tex1DArray[at.xz] = texel;
        break;
    case USE_2D_ARRAY:
        textures.tex2DArray[at] = texel;
        break;
    }
}

[numthreads(1, 1, 1)] void sampleTexture(uint3 at : SV_DispatchThreadID, SampleData* data)
{
    TextureSet textures = data->textures;
    HwSampler sampler = data->linear != 0 ? linearClamp() : nearestClamp();
    float4 position = data->positions[at.x];
    float lod = data->lod;
    float4 color = float4(-1.0);
    switch (data->use)
    {
    case USE_1D:
        color = sampler.SampleLevel(textures.tex1D, position.x, lod);
        break;
    case USE_2D:
        color = sampler.SampleLevel(textures.tex2D, position.xy, lod);
        break;
    case USE_3D:
        color = sampler.SampleLevel(textures.tex3D, position.xyz, lod);
        break;
    case USE_1D_ARRAY:
        color = sampler.SampleLevel(textures.tex1DArray, position.xz, lod);
        break;
    case USE_2D_ARRAY:
        color = sampler.SampleLevel(textures.tex2DArray, position.xyz, lod);
        break;
    case USE_CUBE:
        color = sampler.SampleLevel(textures.cube, position.xyz, lod);
        break;
    case USE_CUBE_ARRAY:
        color = sampler.SampleLevel(textures.cubeArray, position, lod);
        break;
    }
    data->results[at.x] = color;
}

    [numthreads(1, 1, 1)] void compareDepth(uint3 at : SV_DispatchThreadID, CompareData* data)
{
    float4 position = data->positions[at.x];
    data->results[2 * at.x] = lessEqual().SampleCmpLevelZero(data->tex2D, position.xy, position.w);
    data->results[2 * at.x + 1] = lessEqual().SampleCmpLevelZero(data->tex2DArray, position.xyz, position.w);
}

[numthreads(1, 1, 1)] void integers(uint3 at : SV_DispatchThreadID, IntegerData* data)
{
    data->results[0] = data->in2D[at.xy];
    data->results[1] = data->in3D.Load(int4(at, 0));
    data->results[2] = uint4(data->inSigned[at.xy]);
    data->out2D[at.xy] = data->in2D[at.xy] + 1;
    data->out3D[at] = data->in3D[at] + 1;
    data->outSigned[at.xy] = data->inSigned[at.xy] - 1;
}

    [numthreads(32, 1, 1)] void mixedTextures(uint3 at : SV_DispatchThreadID, MixedData* data)
{
    Tex2D texture = data->textures[at.x];
    data->results[3 * at.x] = nearestClamp().SampleLevel(texture, float2(0.5), 0);
    data->results[3 * at.x + 1] = texture[uint2(0)];
    data->results[3 * at.x + 2] = textureHeap[NonUniformResourceIndex(texture.index)].Load(int3(0));
    data->outputs[at.x][uint2(0)] = texture[uint2(0)] + 0.25;
}

[numthreads(1, 1, 1)] void samplerLimits(uint3 at : SV_DispatchThreadID, LimitsData* data)
{
    float2 middle = float2(0.5);
    data->results[0] = biasHigh().SampleLevel(data->mips, middle, 0);
    data->results[1] = biasHigher().SampleLevel(data->mips, middle, 0);
    data->results[2] = biasLow().SampleLevel(data->mips, middle, 2);
    data->results[3] = minHigh().SampleLevel(data->mips, middle, 0);
    data->results[4] = minLow().SampleLevel(data->mips, middle, 1);
    data->results[5] = maxHigh().SampleLevel(data->mips, middle, 2);
    data->results[6] = maxLow().SampleLevel(data->mips, middle, 2);
    data->results[7] = within().SampleLevel(data->mips, middle, 3);

    float3 outside = float3(1.25);
    HwSampler noInlineMode = INLINE_SAMPLER(NEAREST, NEAREST, NEAREST, 7, 5, 6, 1, TRANSPARENT_BLACK, COMPARE_NONE);
    data->results[LIMITED_LODS] = noMode().SampleLevel(data->corners, outside, 0);
    data->results[LIMITED_LODS + 1] = noInlineMode.SampleLevel(data->corners, outside, 0);
    data->results[LIMITED_LODS + 2] = noColor().SampleLevel(data->corners, outside, 0);
    data->results[LIMITED_LODS + 3] = noComparison().SampleLevel(data->corners, outside, 0);
    HwSampler inlineAnisotropyHigh = INLINE_SAMPLER(NEAREST, NEAREST, NEAREST, BORDER, BORDER, BORDER, 32, TRANSPARENT_BLACK, COMPARE_NONE);
    data->results[LIMITED_LODS + 4] = anisotropyHigh().SampleLevel(data->corners, outside, 0);
    data->results[LIMITED_LODS + 5] = inlineAnisotropyHigh.SampleLevel(data->corners, outside, 0);
}
