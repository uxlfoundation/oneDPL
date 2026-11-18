##===-- CMakeLists.txt ----------------------------------------------------===##
#
# Copyright (C) Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# This file incorporates work covered by the following copyright and permission
# notice:
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
#
##===----------------------------------------------------------------------===##

option(ONEDPL_TEST_ENABLE_KT_ESIMD "Enable ESIMD-based kernel template tests")
option(ONEDPL_TEST_ENABLE_KT_SYCL "Enable SYCL-based kernel template tests")

# SYCL_EXT_ONEAPI_BFLOAT16 feature test macro was added only in 2026.0
if (INTEL_LLVM_COMPILER AND NOT INTEL_LLVM_COMPILER_VERSION VERSION_LESS 2026.0)
    set(_bfloat16_key_type_supported TRUE)
else()
    set(_bfloat16_key_type_supported FALSE) # Skip silently in order not to spam the output
endif()

# Kernel Template configurations and types covered by the SYCL-based sort tests
set(_kt_sycl_data_per_work_item_all "1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15" "16")
set(_kt_sycl_work_group_size_all "1024" "512")
set(_kt_sycl_type_all "char" "uint16_t" "int" "uint64_t" "float" "double" "sycl::half")
if (_bfloat16_key_type_supported)
    list(APPEND _kt_sycl_type_all "sycl::ext::oneapi::bfloat16")
endif()

function(_generate_test _target_name _test_path)
    add_executable(${_target_name} EXCLUDE_FROM_ALL ${_test_path})

    target_link_libraries(${_target_name} PRIVATE oneDPL)
    set_target_properties(${_target_name} PROPERTIES CXX_EXTENSIONS NO)

    add_test(NAME ${_target_name} COMMAND ${CMAKE_CURRENT_BINARY_DIR}/${_target_name})
    set_tests_properties(${_target_name} PROPERTIES SKIP_RETURN_CODE 77)

    add_custom_target(run-${_target_name}
        COMMAND "${CMAKE_CTEST_COMMAND}" -R ^${_target_name}$$ --output-on-failure --no-label-summary
        USES_TERMINAL
        DEPENDS ${_target_name}
        COMMENT "Build and run test ${_target_name}")
endfunction(_generate_test)

function(_generate_test_randomly _target_name _test_path _probability_permille)
    string(RANDOM LENGTH 3 ALPHABET "0123456789" _random)
    if ((${_random} LESS ${_probability_permille}) AND (NOT TARGET ${_target_name}))
        _generate_test(${_target_name} ${_test_path})
    endif()
endfunction()

# Arguments with special treatment:
#   _val_type. Treated as absent for values: "" (empty string).
#              If absent, key sort test is generated, otherwise key-value sort test
#   _variant. Must be "esimd" or "sycl" to specify which kernel variant to use
function(_generate_sort_test _variant _base_file _data_per_work_item _work_group_size _key_type _val_type _probability_permille)
    if ((NOT TARGET build-${_variant}-sort-tests) AND (NOT TARGET run-${_variant}-sort-tests))
        string(TOUPPER ${_variant} _variant_upper)
        add_custom_target(build-${_variant}-sort-tests COMMENT "Build all ${_variant_upper}-based kernel template tests")
        add_custom_target(run-${_variant}-sort-tests
            COMMAND "${CMAKE_CTEST_COMMAND}" -R "^run-${_variant}-sort-tests$" --output-on-failure --no-label-summary
            DEPENDS build-${_variant}-sort-tests
            COMMENT "Build and run all ${_variant_upper} tests")
    endif()

    string(REPLACE "_t" "" _key_type_short ${_key_type})
    string(REPLACE "::" "_" _key_type_short ${_key_type_short})
    if (NOT "${_val_type}" STREQUAL "")
        string(REPLACE "_t" "" _val_type_short ${_val_type})
        string(REPLACE "::" "_" _val_type_short ${_val_type_short})
        set(_target_name "${_variant}_${_base_file}_dpwi${_data_per_work_item}_wgs${_work_group_size}_${_key_type_short}_${_val_type_short}.pass")
    else()
        set(_target_name "${_variant}_${_base_file}_dpwi${_data_per_work_item}_wgs${_work_group_size}_${_key_type_short}.pass")
    endif()
    # Use unified test file without variant prefix
    set(_test_path "${_base_file}.cpp")

    _generate_test_randomly(${_target_name} ${_test_path} ${_probability_permille})
    if(TARGET ${_target_name})
        add_dependencies(build-${_variant}-sort-tests ${_target_name})
        add_dependencies(run-${_variant}-sort-tests ${_target_name})

        # Define backend macro based on variant
        string(TOUPPER ${_variant} _variant_upper)
        string(REGEX REPLACE "^KT_" "" _variant_upper ${_variant_upper}) # e.g. KT_ESIMD -> ESIMD
        target_compile_definitions(${_target_name} PRIVATE TEST_KT_BACKEND_${_variant_upper})

        target_compile_definitions(${_target_name} PRIVATE TEST_DATA_PER_WORK_ITEM=${_data_per_work_item})
        target_compile_definitions(${_target_name} PRIVATE TEST_WORK_GROUP_SIZE=${_work_group_size})
        target_compile_definitions(${_target_name} PRIVATE TEST_KEY_TYPE=${_key_type})
        if (NOT "${_val_type}" STREQUAL "")
            target_compile_definitions(${_target_name} PRIVATE TEST_VALUE_TYPE=${_val_type})
        endif()
    endif()
endfunction()

# Tests for Sort Kernel Templates are randomly generated.
# Purpose:
# - Cover as much as possible cases with limited resources by running different sets during each session.
# - Get more fine-grained results and thus better debuggability.
# - Allow parallel compilation and thus speed up testing process.
# - Provide convenient compilation and execution times of an individual test during development.
#
# Strategy: generate a test randomly basing on a subset of its parameters.
# All possible parameters:
# 1. Kernel Template configuration:
#     - data_per_workitem
#     - workgroup_size
# 2. Algorithm-specific parameters:
#     - sorting order
#     - radix_bits
# 3. Input sequence type (e.g. sycl::buffer, USM and etc.).
# 4. Input data type: key type or a combination of key-value types.
# 5. Number of elements.
# Parameters #1 and #4 were selected for generation to allow compilation and execution of a test within ~5 minutes
function(_generate_sort_tests _variant _key_value_pairs)
    set(_base_file_all "radix_sort" "radix_sort_out_of_place")
    set(_base_file_by_key_all "radix_sort_by_key" "radix_sort_by_key_out_of_place")

    # Variant-specific configurations
    if ("${_variant}" STREQUAL "kt_sycl")
        set(_data_per_work_item_all ${_kt_sycl_data_per_work_item_all})
        set(_work_group_size_all ${_kt_sycl_work_group_size_all})
        set(_type_all ${_kt_sycl_type_all})
    else() # kt_esimd
        set(_data_per_work_item_all "32" "64" "96" "128" "160" "192" "224" "256" "288" "320" "352" "384" "416" "448" "480" "512")
        set(_work_group_size_all "64")
        set(_type_all "char" "uint16_t" "int" "uint64_t" "float" "double" "sycl::half")
    endif()

    foreach (_data_per_work_item ${_data_per_work_item_all})
        foreach (_work_group_size ${_work_group_size_all})
            foreach (_key_type ${_type_all})
                if(_key_value_pairs)
                    foreach (_base_file ${_base_file_by_key_all})
                        foreach (_val_type ${_type_all})
                            # ~1-2 tests: (2/1000) * (16 * 6 * 6 * 2)
                            _generate_sort_test(${_variant} ${_base_file} ${_data_per_work_item} ${_work_group_size} ${_key_type} ${_val_type} 2)
                        endforeach()
                    endforeach()
                else()
                    foreach (_base_file ${_base_file_all})
                        # ~1-2 test: (10/1000) * (16 * 6 * 2)
                        _generate_sort_test(${_variant} ${_base_file} ${_data_per_work_item} ${_work_group_size} ${_key_type} "" 10)
                    endforeach()
                endif()
            endforeach()
        endforeach()
    endforeach()
endfunction()

if (ONEDPL_TEST_ENABLE_KT_ESIMD)
    _generate_sort_tests("kt_esimd" FALSE) # radix_sort, random
    _generate_sort_tests("kt_esimd" TRUE) # radix_sort_by_key, random

    # Pin some cases to track them
    _generate_sort_test("kt_esimd" "radix_sort_by_key_out_of_place" "96" "64" "uint32_t" "uint32_t" 1000)
    _generate_sort_test("kt_esimd" "radix_sort_by_key" "96" "64" "sycl::half" "uint32_t" 1000)
    _generate_sort_test("kt_esimd" "radix_sort" "384" "64" "int32_t" "" 1000)
endif()

if (ONEDPL_TEST_ENABLE_KT_SYCL)
    _generate_sort_tests("kt_sycl" FALSE) # radix_sort, random
    _generate_sort_tests("kt_sycl" TRUE) # radix_sort_by_key, random

    # Pin some cases to track them
    _generate_sort_test("kt_sycl" "radix_sort_by_key_out_of_place" "3" "1024" "uint32_t" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_by_key" "5" "512" "float" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "radix_sort" "12" "1024" "int32_t" "" 1000)
    if (_bfloat16_key_type_supported)
        _generate_sort_test("kt_sycl" "radix_sort_by_key" "7" "512" "sycl::ext::oneapi::bfloat16" "uint32_t" 1000)
    endif()

    # Add configurations which reserve > 128 KiB SLM and launch more tiles than work-groups which can be resident at
    # once, checking that the cooperative onesweep kernel does not hang.
    _generate_sort_test("kt_sycl" "radix_sort_residency" "22" "1024" "sycl::half" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_residency" "17" "512" "uint64_t" "uint64_t" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_residency" "24" "1024" "uint64_t" "" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_residency" "33" "512" "double" "" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_residency" "32" "1024" "uint32_t" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "radix_sort_residency" "20" "1024" "uint64_t" "uint64_t" 1000)

    _generate_test("kt_sycl_cooperative_groups_estimate.pass" "implementation_details/cooperative_groups_estimate.cpp")
    add_dependencies(build-kt_sycl-sort-tests kt_sycl_cooperative_groups_estimate.pass)
    add_dependencies(run-kt_sycl-sort-tests kt_sycl_cooperative_groups_estimate.pass)
endif()

# merge_wg_resident_tag and radix_wg_resident_tag accept any multiple of 32 work-items up to 1024, and
# radix_multi_wg_tag only 512 or 1024
function(_generate_batched_stable_sort_tests _test_name _work_group_size_all)
    foreach (_data_per_work_item ${_kt_sycl_data_per_work_item_all})
        foreach (_work_group_size ${_work_group_size_all})
            foreach (_key_type ${_kt_sycl_type_all})
                # ~1-3 tests: (5/1000) * (16 * {2, 5} * 7)
                _generate_sort_test("kt_sycl" ${_test_name} ${_data_per_work_item} ${_work_group_size} ${_key_type} "" 5)
                foreach (_val_type ${_kt_sycl_type_all})
                    # ~1-4 tests: (1/1000) * (16 * {2, 5} * 7 * 7)
                    _generate_sort_test("kt_sycl" ${_test_name} ${_data_per_work_item} ${_work_group_size} ${_key_type} ${_val_type} 1)
                endforeach()
            endforeach()
        endforeach()
    endforeach()
endfunction()

if (ONEDPL_TEST_ENABLE_KT_SYCL)
    _generate_batched_stable_sort_tests("batched_stable_sort_radix_multi_wg" "${_kt_sycl_work_group_size_all}")
    _generate_batched_stable_sort_tests("batched_stable_sort_radix_wg_resident" "64;128;192;256;512;1024")
    _generate_batched_stable_sort_tests("batched_stable_sort_merge_wg_resident" "64;128;192;256;512;1024")
    _generate_test("kt_sycl_batched_stable_sort_non_arithmetic.pass" "batched_stable_sort_non_arithmetic.cpp")
    add_dependencies(build-kt_sycl-sort-tests kt_sycl_batched_stable_sort_non_arithmetic.pass)
    add_dependencies(run-kt_sycl-sort-tests kt_sycl_batched_stable_sort_non_arithmetic.pass)
    _generate_test("kt_sycl_batched_stable_sort_non_default_constructible.pass"
                   "batched_stable_sort_non_default_constructible.cpp")
    add_dependencies(build-kt_sycl-sort-tests kt_sycl_batched_stable_sort_non_default_constructible.pass)
    add_dependencies(run-kt_sycl-sort-tests kt_sycl_batched_stable_sort_non_default_constructible.pass)

    # Pin some cases to track them
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "8" "512" "uint32_t" "" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "3" "1024" "float" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "12" "512" "int32_t" "uint64_t" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "1" "512" "uint8_t" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "4" "512" "sycl::half" "uint32_t" 1000)
    if (_bfloat16_key_type_supported)
        _generate_sort_test("kt_sycl" "batched_stable_sort_radix_multi_wg" "5" "512" "sycl::ext::oneapi::bfloat16" "uint32_t" 1000)
    endif()
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_wg_resident" "8" "512" "uint32_t" "" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_wg_resident" "4" "256" "sycl::half" "" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_wg_resident" "3" "128" "float" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_radix_wg_resident" "6" "192" "uint64_t" "uint32_t" 1000)
    if (_bfloat16_key_type_supported)
        _generate_sort_test("kt_sycl" "batched_stable_sort_radix_wg_resident" "7" "512" "sycl::ext::oneapi::bfloat16" "uint32_t" 1000)
    endif()
    _generate_sort_test("kt_sycl" "batched_stable_sort_merge_wg_resident" "4" "256" "sycl::half" "" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_merge_wg_resident" "3" "128" "uint32_t" "uint32_t" 1000)
    _generate_sort_test("kt_sycl" "batched_stable_sort_merge_wg_resident" "16" "256" "int32_t" "uint32_t" 1000)
    if (_bfloat16_key_type_supported)
        _generate_sort_test("kt_sycl" "batched_stable_sort_merge_wg_resident" "3" "512" "sycl::ext::oneapi::bfloat16" "uint32_t" 1000)
    endif()
endif()

function (_generate_gpu_scan_test _data_per_work_item _work_group_size _type _probability_permille)
    if ((NOT TARGET build-kt_sycl-scan-tests) AND (NOT TARGET run-kt_sycl-scan-tests))
        add_custom_target(build-kt_sycl-scan-tests COMMENT "Build all scan kernel template tests")
        add_custom_target(run-kt_sycl-scan-tests
            COMMAND "${CMAKE_CTEST_COMMAND}" -R "^run-kt_sycl-scan-tests$" --output-on-failure --no-label-summary
            DEPENDS build-kt_sycl-scan-tests
            COMMENT "Build and run all scan kernel template tests")
    endif()

    string(REPLACE "_t" "" _type_short ${_type})
    set(_target_name "kt_sycl_inclusive_scan_dpwi${_data_per_work_item}_wgs${_work_group_size}_${_type_short}.pass")
    set(_test_path "single_pass_scan.cpp")

    _generate_test_randomly(${_target_name} ${_test_path} ${_probability_permille})
    if(TARGET ${_target_name})
        add_dependencies(build-kt_sycl-scan-tests ${_target_name})
        add_dependencies(run-kt_sycl-scan-tests ${_target_name})

        target_compile_definitions(${_target_name} PRIVATE TEST_DATA_PER_WORK_ITEM=${_data_per_work_item})
        target_compile_definitions(${_target_name} PRIVATE TEST_WORK_GROUP_SIZE=${_work_group_size})
        target_compile_definitions(${_target_name} PRIVATE TEST_TYPE=${_type})
    endif()
endfunction()

function(_generate_gpu_scan_tests)
    set(_data_per_work_item_all "1" "2" "4" "8" "16" "32")
    set(_work_group_size_all "64" "128" "256" "512" "1024")
    set(_type_all "uint8_t" "uint16_t" "uint32_t" "int32_t" "float" "int64_t" "uint64_t" "double")

    foreach (_data_per_work_item ${_data_per_work_item_all})
        foreach (_work_group_size ${_work_group_size_all})
            foreach (_type ${_type_all})
                # ~1-2 test: (10/1000) * (6 * 5 * 6)
                _generate_gpu_scan_test(${_data_per_work_item} ${_work_group_size} ${_type} 10)
            endforeach()
        endforeach()
    endforeach()
endfunction()

if (ONEDPL_TEST_ENABLE_KT_SYCL)
    _generate_gpu_scan_tests()

    # Pin some cases to track them
    _generate_gpu_scan_test("8" "512" "uint32_t" 1000)
    _generate_gpu_scan_test("4" "256" "float" 1000)
    _generate_gpu_scan_test("16" "64" "int64_t" 1000)
    _generate_gpu_scan_test("16" "1024" "uint16_t" 1000)
    _generate_gpu_scan_test("32" "512" "uint8_t" 1000)
endif()
