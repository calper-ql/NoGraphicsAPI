#include "Textures.h"

STATIC_SAMPLER(nearestClamp, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(linearClamp, LINEAR, LINEAR, LINEAR, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)
STATIC_SAMPLER(lessEqual, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_LESS_EQUAL, 0.0, 0.0, LOD_UNBOUNDED)

[numthreads(1, 1, 1)] void loadTexels(uint3 at : SV_DispatchThreadID, LoadData* data)
{
    TextureSet* textures = &data->textures;
    int mip = int(data->mip);
    bool bySubscript = data->bySubscript != 0;
    float4 texel = float4(-1.0);
    switch (data->use)
    {
    case USE_1D:
        texel = bySubscript ? textures->tex1D[at.x] : textures->tex1D.Load(int2(at.x, mip));
        break;
    case USE_2D:
        texel = bySubscript ? textures->tex2D[at.xy] : textures->tex2D.Load(int3(at.xy, mip));
        break;
    case USE_3D:
        texel = bySubscript ? textures->tex3D[at] : textures->tex3D.Load(int4(at, mip));
        break;
    case USE_1D_ARRAY:
        texel = bySubscript ? textures->tex1DArray[at.xz] : textures->tex1DArray.Load(int3(at.xz, mip));
        break;
    case USE_2D_ARRAY:
        texel = bySubscript ? textures->tex2DArray[at] : textures->tex2DArray.Load(int4(at, mip));
        break;
    }
    data->results[at.x + data->size.x * (at.y + data->size.y * at.z)] = texel;
}

    [numthreads(1, 1, 1)] void storeTexels(uint3 at : SV_DispatchThreadID, StoreData* data)
{
    RWTextureSet* textures = &data->textures;
    uint packed = data->texels[at.x + data->size.x * (at.y + data->size.y * at.z)];
    float4 texel = float4(uint4(packed, packed >> 8, packed >> 16, packed >> 24) & 0xff) / 255.0;
    switch (data->use)
    {
    case USE_1D:
        textures->tex1D[at.x] = texel;
        break;
    case USE_2D:
        textures->tex2D[at.xy] = texel;
        break;
    case USE_3D:
        textures->tex3D[at] = texel;
        break;
    case USE_1D_ARRAY:
        textures->tex1DArray[at.xz] = texel;
        break;
    case USE_2D_ARRAY:
        textures->tex2DArray[at] = texel;
        break;
    }
}

[numthreads(1, 1, 1)] void sampleTexture(uint3 at : SV_DispatchThreadID, SampleData* data)
{
    TextureSet* textures = &data->textures;
    HwSampler sampler = data->linear != 0 ? linearClamp() : nearestClamp();
    float4 position = data->positions[at.x];
    float lod = data->lod;
    float4 color = float4(-1.0);
    switch (data->use)
    {
    case USE_1D:
        color = sampler.SampleLevel(textures->tex1D, position.x, lod);
        break;
    case USE_2D:
        color = sampler.SampleLevel(textures->tex2D, position.xy, lod);
        break;
    case USE_3D:
        color = sampler.SampleLevel(textures->tex3D, position.xyz, lod);
        break;
    case USE_1D_ARRAY:
        color = sampler.SampleLevel(textures->tex1DArray, position.xz, lod);
        break;
    case USE_2D_ARRAY:
        color = sampler.SampleLevel(textures->tex2DArray, position.xyz, lod);
        break;
    case USE_CUBE:
        color = sampler.SampleLevel(textures->cube, position.xyz, lod);
        break;
    case USE_CUBE_ARRAY:
        color = sampler.SampleLevel(textures->cubeArray, position, lod);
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
