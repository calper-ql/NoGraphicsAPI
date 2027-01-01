# Headless rendering tests. No window — they reuse the core API, the shared
# sample utilities, and the compiled shaders, render a fixed deterministic
# sequence of frames offscreen, and compare the readback against a golden PNG.

add_library(test-common STATIC test_common.cpp)
target_include_directories(test-common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test-common PUBLIC ngapi::ngapi PRIVATE stb)
if(NOT NGAPI_METAL_BACKEND)
    target_link_libraries(test-common PRIVATE Vulkan::Vulkan)
endif()
target_compile_definitions(test-common PUBLIC
    NGAPI_TEST_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/reference"
    NGAPI_TEST_SHADER_DIR="${NGAPI_SHADER_OUTPUT_DIR}"
    NGAPI_TEST_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")

# The C++/GPU layout check (NGAPI_SHADER_LAYOUT_CHECK) must reject structs laid
# out differently in C++ than on the GPU. Not built by default: ci-run.sh
# builds this target and expects it to fail with the check's messages.
if(NGAPI_SHADER_LAYOUT_CHECK)
    set(NGAPI_SHADER_OUTPUTS "")
    compile_shader(SOURCE layout/Mismatch.slang STAGE compute OUTPUT tests/LayoutMismatch.spv
        EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/layout/Mismatch.h")
    add_custom_target(test_layout_mismatch DEPENDS ${NGAPI_SHADER_OUTPUTS})
endif()

# add_render_test(<target> <source> <sample-include-dir>)
function(add_render_test name source sample_dir)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE test-common ngapi-samples-common stb glm::glm)
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/${sample_dir}")
    add_dependencies(${name} shaders)
endfunction()

add_render_test(test_compute    test_compute.cpp    samples/compute)
add_render_test(test_graphics   test_graphics.cpp   samples/graphics)
add_render_test(test_heaps      test_heaps.cpp      samples/common) # no golden; texture-heap checks
add_render_test(test_textures   test_textures.cpp   samples/common) # no golden; every type and format
add_render_test(test_commands   test_commands.cpp   samples/common) # no golden; draws, passes, builds
add_render_test(test_raytracing test_raytracing.cpp samples/raytracing)
add_render_test(test_msdf       test_msdf.cpp       samples/common)

# Crashes the GPU when told to. Not a test: ci-run.sh doesn't run it.
add_render_test(crash crash.cpp samples/common)

# API contract checks: no golden image and no shaders.
add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE test-common)

# Submissions, and what the library adds to them.
if(NOT NGAPI_METAL_BACKEND)
    add_executable(test_submit test_submit.cpp)
    target_link_libraries(test_submit PRIVATE test-common Vulkan::Vulkan ${CMAKE_DL_LIBS})
    if(UNIX AND NOT APPLE)
        target_link_options(test_submit PRIVATE "LINKER:--wrap=dlsym") # to make submissions fail
        target_compile_definitions(test_submit PRIVATE NGAPI_TEST_WRAP_DLSYM)
    endif()
endif()

# Queues of every kind, signals and timestamps; also on queues made up by a Vulkan layer.
add_render_test(test_queues test_queues.cpp samples/common) # no golden
if(UNIX AND NOT APPLE)
    # add_test_layer(<name> <description>): a Vulkan layer from <name>.cpp, called VK_LAYER_NGAPI_<name>.
    set(TEST_LAYER_DIR "${CMAKE_CURRENT_BINARY_DIR}/layers")
    function(add_test_layer name description)
        add_library(${name} MODULE ${name}.cpp)
        target_include_directories(${name} PRIVATE $<TARGET_PROPERTY:Vulkan::Vulkan,INTERFACE_INCLUDE_DIRECTORIES>)
        target_compile_features(${name} PRIVATE cxx_std_20)
        file(GENERATE OUTPUT "${TEST_LAYER_DIR}/${name}.json" CONTENT
"{ \"file_format_version\": \"1.1.2\", \"layer\": { \"name\": \"VK_LAYER_NGAPI_${name}\", \"type\": \"GLOBAL\",
  \"library_path\": \"$<TARGET_FILE:${name}>\", \"api_version\": \"1.4.0\",
  \"implementation_version\": \"1\", \"description\": \"${description}\" } }
")
    endfunction()

    add_test_layer(queues_layer "Queues the driver doesn't have")
    add_dependencies(test_queues queues_layer)
    target_link_libraries(test_queues PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(test_queues PRIVATE
        NGAPI_TEST_QUEUES_LAYER="$<TARGET_FILE:queues_layer>"
        NGAPI_TEST_LAYER_DIR="${TEST_LAYER_DIR}")

    # For every test and sample that ci-run.sh runs.
    add_test_layer(alignment_layer "Textures that need memory at multiples of 64 KB")
endif()

# gpuMalloc's pools. RangeAllocator is internal to the library.
add_executable(test_memory test_memory.cpp)
target_link_libraries(test_memory PRIVATE test-common)
target_include_directories(test_memory PRIVATE "${PROJECT_SOURCE_DIR}/ngapi/src")

# Needs a window system, and the windowing backend that comes with the samples.
if(NGAPI_BUILD_SAMPLES)
    add_render_test(test_swapchain test_swapchain.cpp samples/common)
    target_sources(test_swapchain PRIVATE test_window.cpp)
    target_link_libraries(test_swapchain PRIVATE ngapi-platform)

    # All of it at once, as in a game, for as long as asked.
    add_render_test(test_stress test_stress.cpp samples/common) # no golden
    target_sources(test_stress PRIVATE test_window.cpp)
    target_link_libraries(test_stress PRIVATE ngapi-platform)
    if(UNIX AND NOT APPLE)
        add_dependencies(test_stress queues_layer)
        target_compile_definitions(test_stress PRIVATE
            NGAPI_TEST_QUEUES_LAYER="$<TARGET_FILE:queues_layer>"
            NGAPI_TEST_LAYER_DIR="${TEST_LAYER_DIR}")
    endif()

    # What the library does when something fails, which a Vulkan layer makes it do.
    if(UNIX AND NOT APPLE)
        add_test_layer(faults_layer "Calls that fail when a test says so")
        target_include_directories(faults_layer PRIVATE "${PROJECT_SOURCE_DIR}/ngapi/src")
        add_render_test(test_errors test_errors.cpp samples/common) # no golden
        target_sources(test_errors PRIVATE test_window.cpp)
        add_dependencies(test_errors faults_layer queues_layer)
        target_link_libraries(test_errors PRIVATE ngapi-platform ${CMAKE_DL_LIBS})
        target_include_directories(test_errors PRIVATE "${PROJECT_SOURCE_DIR}/ngapi/src")
        target_compile_definitions(test_errors PRIVATE
            NGAPI_TEST_FAULTS_LAYER="$<TARGET_FILE:faults_layer>"
            NGAPI_TEST_LAYER_DIR="${TEST_LAYER_DIR}")
    endif()
endif()

if(NGAPI_METAL_BACKEND)
    return() # the rest is about Vulkan
endif()

# The library must also compile with either extension in Config.h turned off.
# Defining Config.h's include guard empties it, so that these choose instead.
function(add_config_check name)
    add_library(${name} OBJECT "${PROJECT_SOURCE_DIR}/ngapi/src/NoGraphicsAPI_Impl.cpp")
    target_compile_definitions(${name} PRIVATE NO_GRAPHICS_API_CONFIG_H ${ARGN})
    target_include_directories(${name} PRIVATE "${NGAPI_INCLUDE_DIR}" "${PROJECT_SOURCE_DIR}/ngapi/src" "${PROJECT_SOURCE_DIR}/ngapi/shaders")
    target_link_libraries(${name} PRIVATE Vulkan::Vulkan vk-bootstrap::vk-bootstrap)
    target_compile_features(${name} PRIVATE cxx_std_20)
endfunction()
add_config_check(ngapi-without-ray-tracing GPU_SURFACE_EXTENSION)
add_config_check(ngapi-without-surface     GPU_RAY_TRACING_EXTENSION)

# LD_PRELOADed by ci-run.sh to run test_api as on a host without a window system.
if(UNIX AND NOT APPLE)
    add_library(no_wsi MODULE no_wsi.cpp)
    target_include_directories(no_wsi PRIVATE $<TARGET_PROPERTY:Vulkan::Vulkan,INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(no_wsi PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(no_wsi PRIVATE -fno-sanitize=all) # see its dlsym
endif()
