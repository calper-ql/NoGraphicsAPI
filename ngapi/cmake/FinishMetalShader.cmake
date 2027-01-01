# cmake -DIN=<slangc's .metal> -DREFLECTION=<slangc's .json> -DOUT=<file> -P FinishMetalShader.cmake
#
# What the library has to know about a shader made for Metal, but can't read there, goes into comments
# on its first lines: each entry point, its stage, its threads per group, and its name in the slang file.
# That is also what the program calls it, except that a file's only one is "main", as in SPIR-V.
#
# slangc gives each entry point of a file a buffer number of its own for its data, and a few dozen of
# them have more than Metal has buffers. The library always uses number 1.
#
# Metal's vertex_id has the draw's vertexOffset in it, and SV_VertexID doesn't. slangc takes firstInstance out of
# instance_id, but leaves this to us.

file(READ "${IN}" source)
file(READ "${REFLECTION}" reflection)

set(header "// NoGraphicsAPI shader for Metal\n")
string(JSON count LENGTH "${reflection}" entryPoints)
math(EXPR last "${count} - 1")
foreach(i RANGE ${last})
    string(JSON name GET "${reflection}" entryPoints ${i} name)
    string(JSON stage GET "${reflection}" entryPoints ${i} stage)
    set(size 1 1 1)
    string(JSON threads ERROR_VARIABLE none GET "${reflection}" entryPoints ${i} threadGroupSize)
    if(NOT none)
        string(JSON x GET "${threads}" 0)
        string(JSON y GET "${threads}" 1)
        string(JSON z GET "${threads}" 2)
        set(size ${x} ${y} ${z})
    endif()
    string(REPLACE ";" " " size "${size}")
    set(called "${name}")
    if(count EQUAL 1)
        set(called main)
    endif()
    string(APPEND header "// entry ${called} ${stage} ${size} ${name}\n")
endforeach()

string(REGEX REPLACE "(entryPointParams_[0-9]+ \\[\\[buffer\\()[0-9]+" "\\11" source "${source}")
string(REGEX REPLACE "uint ([A-Za-z0-9_]+) \\[\\[vertex_id\\]\\]([^{]*){"
    "uint \\1_offset [[vertex_id]], uint \\1_start [[base_vertex]]\\2{\n    uint \\1 = \\1_offset - \\1_start;" source "${source}")
# Once is all it may be asked for, and SV_StartVertexLocation does too.
string(REGEX REPLACE "uint ([A-Za-z0-9_]+) (\\[\\[base_vertex\\]\\][^{]*), uint ([A-Za-z0-9_]+) \\[\\[base_vertex\\]\\]([^{]*){"
    "uint \\1 \\2\\4{\n    uint \\3 = \\1;" source "${source}")
file(WRITE "${OUT}" "${header}${source}")
