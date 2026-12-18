project(sepia-filter-ds)

# The sample reads and writes images with stb_image.h and stb_image_write.h of stb
# (https://github.com/nothings/stb). They are downloaded from a fixed commit and checked
# against known hashes. To build without network access, set STB_INCLUDE_DIR to a directory
# that contains stb/stb_image.h and stb/stb_image_write.h.
set(STB_INCLUDE_DIR "" CACHE PATH
    "Directory that contains stb/stb_image.h and stb/stb_image_write.h (downloaded if empty)")
if (STB_INCLUDE_DIR)
    set(_stb_include_dir "${STB_INCLUDE_DIR}")
else ()
    set(_stb_commit 21866938dc8288aec83f31bb02e655a0d3847cd7)
    set(_stb_sha256_stb_image.h dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020)
    set(_stb_sha256_stb_image_write.h 5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b)
    set(_stb_include_dir "${CMAKE_CURRENT_BINARY_DIR}/_deps/stb")
    foreach (_stb_file stb_image.h stb_image_write.h)
        file(DOWNLOAD "https://raw.githubusercontent.com/nothings/stb/${_stb_commit}/${_stb_file}"
             "${_stb_include_dir}/stb/${_stb_file}"
             EXPECTED_HASH SHA256=${_stb_sha256_${_stb_file}}
             TLS_VERIFY ON
             STATUS _stb_status)
        list(GET _stb_status 0 _stb_code)
        if (NOT _stb_code EQUAL 0)
            list(GET _stb_status 1 _stb_message)
            message(FATAL_ERROR "Cannot download ${_stb_file} of stb: ${_stb_message}\n"
                    "To build without network access, set STB_INCLUDE_DIR to a directory that contains "
                    "stb/stb_image.h and stb/stb_image_write.h.")
        endif ()
    endforeach ()
endif ()

add_executable(sepia_sycl src/sepia_sycl.cpp)
add_executable (sepia_policies src/sepia_policies.cpp)

target_include_directories(sepia_sycl PRIVATE "${_stb_include_dir}")
target_include_directories(sepia_policies PRIVATE "${_stb_include_dir}")

target_link_libraries(sepia_sycl oneDPL)
target_link_libraries(sepia_policies oneDPL)

add_test(NAME sepia_sycl
	COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_CURRENT_SOURCE_DIR} $<TARGET_FILE:sepia_sycl> 1000 2)
add_test(NAME sepia_policies
	COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_CURRENT_SOURCE_DIR} $<TARGET_FILE:sepia_policies> 1000 2 1)
