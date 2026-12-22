project(sepia-filter-ds)

add_executable(sepia_sycl src/sepia_sycl.cpp)
add_executable (sepia_policies src/sepia_policies.cpp)

target_link_libraries(sepia_sycl oneDPL)
target_link_libraries(sepia_policies oneDPL)

target_include_directories(sepia_sycl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
target_include_directories(sepia_policies PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../common)

# The samples read input/*.bmp and write out*.bmp relative to the working directory.
if (CMAKE_RUNTIME_OUTPUT_DIRECTORY)
	file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/input DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
else()
	file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/input DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

# Each test runs in its own directory so parallel runs don't share output files.
function(add_sepia_test name target)
	set(work_dir ${CMAKE_CURRENT_BINARY_DIR}/${name})
	file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/input DESTINATION ${work_dir})
	add_test(NAME ${name} COMMAND $<TARGET_FILE:${target}> ${ARGN} WORKING_DIRECTORY ${work_dir})
endfunction()

add_sepia_test(sepia_sycl sepia_sycl 1000 2)
add_sepia_test(sepia_policies sepia_policies 1000 2 1)
add_sepia_test(sepia_policies_mixed sepia_policies 100 3 1)
