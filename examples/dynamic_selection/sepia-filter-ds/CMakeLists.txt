project(sepia-filter-ds)

# The sample reads and writes images with stb_image.h and stb_image_write.h of
# https://github.com/nothings/stb. By default they are downloaded from a fixed commit
# into the build directory and checked against known hashes; to use existing copies
# instead, e.g. without network access, set STB_INCLUDE_DIR.
set(STB_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR} CACHE PATH
    "Directory that contains stb/stb_image.h and stb/stb_image_write.h (downloaded by default)")
if (STB_INCLUDE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    set(_stb_url https://raw.githubusercontent.com/nothings/stb/21866938dc8288aec83f31bb02e655a0d3847cd7)
    file(DOWNLOAD ${_stb_url}/stb_image.h ${STB_INCLUDE_DIR}/stb/stb_image.h
         EXPECTED_HASH SHA256=dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020)
    file(DOWNLOAD ${_stb_url}/stb_image_write.h ${STB_INCLUDE_DIR}/stb/stb_image_write.h
         EXPECTED_HASH SHA256=5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b)
endif ()

add_executable(sepia_sycl src/sepia_sycl.cpp)
add_executable (sepia_policies src/sepia_policies.cpp)

target_include_directories(sepia_sycl PRIVATE ${STB_INCLUDE_DIR})
target_include_directories(sepia_policies PRIVATE ${STB_INCLUDE_DIR})

target_link_libraries(sepia_sycl oneDPL)
target_link_libraries(sepia_policies oneDPL)

add_test(NAME sepia_sycl
	COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_CURRENT_SOURCE_DIR} $<TARGET_FILE:sepia_sycl> 1000 2)
add_test(NAME sepia_policies
	COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_CURRENT_SOURCE_DIR} $<TARGET_FILE:sepia_policies> 1000 2 1)
