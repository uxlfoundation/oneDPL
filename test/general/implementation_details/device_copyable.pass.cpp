// -*- C++ -*-
//===-- device_copyable.pass.cpp ------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// This file incorporates work covered by the following copyright and permission
// notice:
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)
#include _PSTL_TEST_HEADER(numeric)
#include _PSTL_TEST_HEADER(iterator)

#include "support/utils.h"
using namespace TestUtils;

#if TEST_DPCPP_BACKEND_PRESENT

#    include "support/utils_device_copyable.h"
#    include "support/utils_sycl_defs.h"

void
test_device_copyable()
{
    //check that our testing types are non-trivially copyable but device copyable
    static_assert(!std::is_trivially_copy_constructible_v<int_device_copyable>,
                  "int_device_copyable is not trivially copy constructible");
    static_assert(!std::is_trivially_copy_constructible_v<noop_device_copyable>,
                  "noop_device_copyable is not trivially copy constructible");
    static_assert(!std::is_trivially_copy_constructible_v<constant_iterator_device_copyable>,
                  "constant_iterator_device_copyable is not trivially copy constructible");
    static_assert(!std::is_trivially_copy_constructible_v<range_device_copyable>,
                  "range_device_copyable is not trivially copy constructible");

    static_assert(sycl::is_device_copyable_v<int_device_copyable>, "int_device_copyable is not device copyable");
    static_assert(sycl::is_device_copyable_v<noop_device_copyable>, "noop_device_copyable is not device copyable");
    static_assert(sycl::is_device_copyable_v<constant_iterator_device_copyable>,
                  "constant_iterator_device_copyable is not device copyable");

    //__custom_brick
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::internal::__custom_brick<
                      noop_device_copyable, int_device_copyable, oneapi::dpl::internal::search_algorithm::lower_bound>>,
                  "__custom_brick is not device copyable with device copyable types");
    //__replace_if_fun
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__internal::__replace_if_fun<int_device_copyable, noop_device_copyable>>,
        "__replace_if_fun is not device copyable with device copyable types");
    //__segmented_scan_fun
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__segmented_scan_fun<
                      int_non_device_copyable, int_device_copyable, noop_device_copyable>>,
                  "__segmented_scan_fun is not device copyable with device copyable types");
    //scatter_and_accumulate_fun
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::scatter_and_accumulate_fun<int_device_copyable, int_device_copyable>>,
                  "scatter_and_accumulate_fun is not device copyable with device copyable types");

    //walk_n
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::unseq_backend::walk_n<noop_device_copyable>>,
                  "walk_n is not device copyable with device copyable types");
    //walk_n_vectors_or_scalars
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::walk_n_vectors_or_scalars<noop_device_copyable>>,
        "walk_n_vectors_or_scalars is not device copyable with device copyable types");
    //walk_adjacent_difference
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::walk_adjacent_difference<noop_device_copyable>>,
        "walk_adjacent_difference is not device copyable with device copyable types");
    //transform_reduce
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::transform_reduce<noop_device_copyable,
                                                         noop_device_copyable, int_device_copyable, std::true_type, 4>>,
        "transform_reduce is not device copyable with device copyable types");
    //reduce_over_group
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::reduce_over_group<
                      noop_device_copyable, int_device_copyable>>,
                  "reduce_over_group is not device copyable with device copyable types");
    //single_match_pred_by_idx
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::single_match_pred_by_idx<noop_device_copyable>>,
        "single_match_pred_by_idx is not device copyable with device copyable types");
    //single_match_pred
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::single_match_pred<noop_device_copyable>>,
        "single_match_pred is not device copyable with device copyable types");
    //adjacent_match_pred
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::adjacent_match_pred<noop_device_copyable>>,
        "adjacent_match_pred is not device copyable with device copyable types");
    //multiple_match_pred
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::multiple_match_pred<noop_device_copyable>>,
        "multiple_match_pred is not device copyable with device copyable types");
    //n_elem_match_pred
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::n_elem_match_pred<
                      noop_device_copyable, int_device_copyable, int_device_copyable>>,
                  "n_elem_match_pred is not device copyable with device copyable types");
    //first_match_pred
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::unseq_backend::first_match_pred<noop_device_copyable>>,
                  "first_match_pred is not device copyable with device copyable types");
    // __brick_includes
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::__brick_includes<
                      noop_device_copyable, int_device_copyable, int_device_copyable, int_device_copyable, int_device_copyable>>,
                  "__brick_includes is not device copyable with device copyable types");
    // __brick_reduce_idx
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::unseq_backend::__brick_reduce_idx<noop_device_copyable, int_device_copyable>>,
                  "__brick_reduce_idx is not device copyable with device copyable types");

    //__gen_transform_input
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::__par_backend_hetero::__gen_transform_input<noop_device_copyable, int_device_copyable>>,
        "__gen_transform_input is not device copyable with device copyable types");

    //__gen_red_by_seg_reduce_input
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_reduce_input<binary_op_device_copyable>>,
                  "__gen_red_by_seg_reduce_input is not device copyable with device copyable types");

    //__gen_red_by_seg_scan_input
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_scan_input<binary_op_device_copyable>>,
                  "__gen_red_by_seg_scan_input is not device copyable with device copyable types");

    //__gen_scan_by_seg_reduce_input
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_reduce_input<binary_op_device_copyable>>,
                  "__gen_scan_by_seg_reduce_input is not device copyable with device copyable types");

    //__gen_scan_by_seg_scan_input
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_scan_input<binary_op_device_copyable>>,
                  "__gen_scan_by_seg_scan_input is not device copyable with device copyable types");

    //__gen_mask
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_mask<noop_device_copyable>>,
                  "__gen_mask is not device copyable with device copyable types");

    //__gen_unique_mask
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_unique_mask<binary_op_device_copyable>>,
        "__gen_unique_mask is not device copyable with device copyable types");

    //__gen_count_mask
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_count_mask<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_device_copyable>, int>>,
                  "__gen_count_mask is not device copyable with device copyable types");

    //__gen_expand_count_mask
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_device_copyable>, int>>,
                  "__gen_expand_count_mask is not device copyable with device copyable types");

    //__gen_count_mask_and_copy
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_count_mask_and_copy<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_device_copyable>, int>>,
                  "__gen_count_mask_and_copy is not device copyable with device copyable types");

    //__gen_expand_count_mask_from_copy
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask_from_copy<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_device_copyable>, int>>,
                  "__gen_expand_count_mask_from_copy is not device copyable with device copyable types");

    //__gen_set_balanced_path
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path<
                      oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
                      oneapi::dpl::__par_backend_hetero::__get_bounds_simple, int, binary_op_device_copyable,
                      binary_op_device_copyable, binary_op_device_copyable>>,
                  "__gen_set_balanced_path is not device copyable with device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__partition_set_balanced_path_submitter
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__partition_set_balanced_path_submitter<
                      oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path<
                          oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
                          oneapi::dpl::__par_backend_hetero::__get_bounds_simple, int, binary_op_device_copyable,
                          binary_op_device_copyable, binary_op_device_copyable>,
                      oneapi::dpl::execution::DefaultKernelName>>,
                  "__partition_set_balanced_path_submitter is not device copyable with device copyable types");
#endif

    //__gen_set_op_from_known_balanced_path
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_set_op_from_known_balanced_path<
            oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
            oneapi::dpl::__internal::__ignore_call_op, int, binary_op_device_copyable,
            binary_op_device_copyable, binary_op_device_copyable>>,
        "__gen_set_op_from_known_balanced_path is not device copyable with device copyable types");

    //__write_to_id_if
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__write_to_id_if<0, assign_device_copyable>>,
        "__write_to_id_if is not device copyable with device copyable types");

    //__write_red_by_seg
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__write_red_by_seg<binary_op_device_copyable>>,
        "__write_red_by_seg is not device copyable with device copyable types");

    //__write_scan_by_seg
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__write_scan_by_seg<true, int_device_copyable,
                                                                                          binary_op_device_copyable>>,
        "__write_scan_by_seg is not device copyable with device copyable types");

    // __early_exit_find_or
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::__par_backend_hetero::__early_exit_find_or<noop_device_copyable, /*__vector_size=*/4>>,
        "__early_exit_find_or is not device copyable with device copyable types");

    // __leaf_sorter
    // Note that the use of noop_device_copyable/noop_non_device_copyable is valid in this context because
    // sycl::is_device_copyable specialization for __leaf_sorter does not require instantiation of
    // __leaf_sorter with the provided types. See [temp.inst]/1 of C++17 spec for the details.
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__leaf_sorter<range_device_copyable,
                                                                                    noop_device_copyable>>,
        "__leaf_sorter is not device copyable with device copyable types");

    //__red_by_seg_op
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__red_by_seg_op<binary_op_device_copyable>>,
        "__red_by_seg_op is not device copyable with device copyable types");

    //__scan_by_seg_op
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_device_copyable>>,
        "__scan_by_seg_op is not device copyable with device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__parallel_reduce_then_scan_reduce_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_reduce_submitter<
            true, false,
            oneapi::dpl::__par_backend_hetero::__slm_or_subgroup_tag<int_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_reduce_input<binary_op_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_device_copyable>,
            oneapi::dpl::unseq_backend::__no_init_value<int_device_copyable>,
            oneapi::dpl::execution::DefaultKernelName>>,
        "__parallel_reduce_then_scan_reduce_submitter is not device copyable with device copyable types");

    //__parallel_reduce_then_scan_scan_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_scan_submitter<
            /*_Bounded*/ false, true, false,
            oneapi::dpl::__par_backend_hetero::__slm_or_subgroup_tag<int_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_scan_input<binary_op_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__get_zeroth_element,
            oneapi::dpl::__par_backend_hetero::__write_scan_by_seg<
                true, oneapi::dpl::unseq_backend::__init_value<int_device_copyable>, binary_op_device_copyable>,
            oneapi::dpl::unseq_backend::__no_init_value<int_device_copyable>,
            oneapi::dpl::execution::DefaultKernelName>>,
        "__parallel_reduce_then_scan_scan_submitter is not device copyable with device copyable types");
#endif

    //__not_pred
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__not_pred<noop_device_copyable>>,
                  "__not_pred is not device copyable with device copyable types");
    //__reorder_pred
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__reorder_pred<noop_device_copyable>>,
                  "__reorder_pred is not device copyable with device copyable types");
    //__pred_at_index
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__pred_at_index<noop_device_copyable>>,
                  "__pred_at_index is not device copyable with device copyable types");
    //__unique_at_index
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__unique_at_index<noop_device_copyable>>,
                  "__unique_at_index is not device copyable with device copyable types");
    //__equal_value
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__equal_value<int_device_copyable>>,
                  "__equal_value is not device copyable with device copyable types");
    //__not_equal_value
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__not_equal_value<int_device_copyable>>,
                  "__not_equal_value is not device copyable with device copyable types");
#if _ONEDPL_CPP20_RANGES_PRESENT
    //__ranges_equal_value
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__ranges_equal_value<int_device_copyable, noop_device_copyable>>,
                  "__ranges_equal_value is not device copyable with device copyable types");
#endif
    //__transform_functor
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__transform_functor<noop_device_copyable>>,
                  "__transform_functor is not device copyable with device copyable types");
    //__transform_if_unary_functor
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__transform_if_unary_functor<noop_device_copyable, noop_device_copyable>>,
        "__transform_if_unary_functor is not device copyable with device copyable types");
    //__transform_if_binary_functor
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__transform_if_binary_functor<noop_device_copyable, noop_device_copyable>>,
        "__transform_if_binary_functor is not device copyable with device copyable types");
    //__replace_functor
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__replace_functor<int_device_copyable, noop_device_copyable>>,
                  "__replace_functor is not device copyable with device copyable types");
    //__replace_copy_functor
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__replace_copy_functor<int_device_copyable, noop_device_copyable>>,
                  "__replace_copy_functor is not device copyable with device copyable types");
    //generate_functor
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::generate_functor<int_device_copyable>>,
                  "generate_functor is not device copyable with device copyable types");

    using hetero_device_tag = oneapi::dpl::__internal::__hetero_tag<oneapi::dpl::__internal::__device_backend_tag>;
    //__brick_fill
    static_assert(
        sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__brick_fill<hetero_device_tag, int_device_copyable>>,
        "__brick_fill is not device copyable with device copyable types");
    //__brick_fill_n
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__brick_fill_n<
                      hetero_device_tag, int_device_copyable>>,
                  "__brick_fill_n is not device copyable with device copyable types");
    //__search_n_unary_predicate
    static_assert(sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__search_n_unary_predicate<int_device_copyable, noop_device_copyable>>,
                  "__search_n_unary_predicate is not device copyable with device copyable types");
    //__is_heap_check
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__is_heap_check<noop_device_copyable>>,
                  "__is_heap_check is not device copyable with device copyable types");
    //tuple
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::tuple<int_device_copyable, int_device_copyable>>,
                  "tuple is not device copyable with device copyable types");
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__internal::tuple<std::tuple<int_device_copyable, int_device_copyable>,
                                                                  int_device_copyable, int_device_copyable>>,
        "tuple is not device copyable with device copyable types");

    //__unary_op
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__unary_op<noop_device_copyable,
                  noop_device_copyable>>, "__unary_op is not device copyable with device copyable types");

    //__binary_op
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::__internal::__binary_op<noop_device_copyable,
                  noop_device_copyable, noop_device_copyable>>,
                  "__binary_op is not device copyable with device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__segmented_reduce_flat_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_tuning>>,
        "__segmented_reduce_flat_submitter is not device copyable with device copyable types");
    //__segmented_reduce_work_group_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning>>,
        "__segmented_reduce_work_group_submitter is not device copyable with device copyable types");
    //__segmented_reduce_sub_group_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning>>,
        "__segmented_reduce_sub_group_submitter is not device copyable with device copyable types");
    //__segmented_reduce_lane_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_lane_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_lane_tuning>>,
        "__segmented_reduce_lane_submitter is not device copyable with device copyable types");
    //__segmented_reduce_fixed_lane_submitter
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_lane_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_device_copyable>>,
        "__segmented_reduce_fixed_lane_submitter is not device copyable with device copyable types");
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int_device_copyable, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_device_copyable, 1>>,
        "fixed sub-group submitter is not device copyable with device copyable types");
    static_assert(
        sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int_device_copyable, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_device_copyable, 2>>,
        "fixed paired sub-group submitter is not device copyable with device copyable types");
#    endif

    // ignore_copyable
    static_assert(sycl::is_device_copyable_v<oneapi::dpl::internal::ignore_copyable>,
                  "ignore_copyable is device copyable");

}

void
test_non_device_copyable()
{
    //first check that our testing types defined as non-device copyable are in fact non-device copyable
    static_assert(!sycl::is_device_copyable_v<noop_non_device_copyable>, "functor is device copyable");
    static_assert(!sycl::is_device_copyable_v<int_non_device_copyable>, "struct is device copyable");
    static_assert(!sycl::is_device_copyable_v<constant_iterator_non_device_copyable>, "iterator is device copyable");
    static_assert(!sycl::is_device_copyable_v<range_non_device_copyable>,
                  "range_non_device_copyable is device copyable");

    //__custom_brick
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::internal::__custom_brick<
            noop_device_copyable, int_non_device_copyable, oneapi::dpl::internal::search_algorithm::lower_bound>>,
        "__custom_brick is device copyable with non device copyable types");
    //__replace_if_fun
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__replace_if_fun<int_device_copyable, noop_non_device_copyable>>,
                  "__replace_if_fun is device copyable with non device copyable types");
    //__segmented_scan_fun
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__internal::__segmented_scan_fun<int_device_copyable, int_device_copyable,
                                                                                  noop_non_device_copyable>>,
        "__segmented_scan_fun is device copyable with non device copyable types");
    //scatter_and_accumulate_fun
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::scatter_and_accumulate_fun<int_non_device_copyable, int_device_copyable>>,
                  "scatter_and_accumulate_fun is device copyable with non device copyable types");

    //walk_n
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::walk_n<noop_non_device_copyable>>,
                  "walk_n is device copyable with non device copyable types");
    //walk_n_vectors_or_scalars
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::walk_n_vectors_or_scalars<noop_non_device_copyable>>,
        "walk_n_vectors_or_scalars is device copyable with non device copyable types");
    //walk_adjacent_difference
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::unseq_backend::walk_adjacent_difference<noop_non_device_copyable>>,
        "walk_adjacent_difference is device copyable with non device copyable types");
    //transform_reduce
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::transform_reduce<
                      noop_non_device_copyable, noop_device_copyable, int_device_copyable, std::true_type, 4>>,
                  "transform_reduce is device copyable with non device copyable types");
    //reduce_over_group
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::unseq_backend::reduce_over_group<noop_non_device_copyable, int_device_copyable>>,
                  "reduce_over_group is device copyable with non device copyable types");
    //single_match_pred_by_idx
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::single_match_pred_by_idx<noop_non_device_copyable>>,
        "single_match_pred_by_idx is device copyable with non device copyable types");
    //single_match_pred
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::single_match_pred<noop_non_device_copyable>>,
                  "single_match_pred is device copyable with non device copyable types");
    //adjacent_match_pred
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::adjacent_match_pred<noop_non_device_copyable>>,
        "adjacent_match_pred is device copyable with non device copyable types");
    //multiple_match_pred
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::multiple_match_pred<noop_non_device_copyable>>,
        "multiple_match_pred is device copyable with non device copyable types");
    //n_elem_match_pred
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::n_elem_match_pred<
                      noop_device_copyable, int_non_device_copyable, int_device_copyable>>,
                  "n_elem_match_pred is device copyable with non device copyable types");
    //first_match_pred
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::first_match_pred<noop_non_device_copyable>>,
                  "first_match_pred is device copyable with non device copyable types");
    //__brick_includes
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::unseq_backend::__brick_includes<
                      noop_non_device_copyable, int_device_copyable, int_device_copyable, int_device_copyable,
                      int_device_copyable>>,
                  "__brick_includes is device copyable with non device copyable types");
    //__brick_reduce_idx
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::unseq_backend::__brick_reduce_idx<noop_device_copyable, int_non_device_copyable>>,
                  "__brick_reduce_idx is device copyable with non device copyable types");

    //__gen_transform_input
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__par_backend_hetero::__gen_transform_input<noop_non_device_copyable, int_device_copyable>>,
        "__gen_transform_input is device copyable with non device copyable types");

    //__gen_red_by_seg_reduce_input
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_reduce_input<binary_op_non_device_copyable>>,
                  "__gen_red_by_seg_reduce_input is device copyable with non device copyable types");

    //__gen_red_by_seg_scan_input
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_red_by_seg_scan_input<binary_op_non_device_copyable>>,
                  "__gen_red_by_seg_scan_input is device copyable with non device copyable types");

    //__gen_scan_by_seg_reduce_input
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_reduce_input<binary_op_non_device_copyable>>,
                  "__gen_scan_by_seg_reduce_input is device copyable with non device copyable types");

    //__gen_scan_by_seg_scan_input
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_scan_input<binary_op_non_device_copyable>>,
                  "__gen_scan_by_seg_scan_input is device copyable with non device copyable types");

    //__gen_mask
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_mask<noop_non_device_copyable>>,
                  "__gen_mask is device copyable with non device copyable types");

    //__gen_unique_mask
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__gen_unique_mask<binary_op_non_device_copyable>>,
                  "__gen_unique_mask is device copyable with non device copyable types");

    //__gen_count_mask
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_count_mask<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_non_device_copyable>, int>>,
                  "__gen_count_mask is device copyable with non device copyable types");

    //__gen_expand_count_mask
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_non_device_copyable>, int>>,
                  "__gen_expand_count_mask is device copyable with non device copyable types");

    //__gen_count_mask_and_copy
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_count_mask_and_copy<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_non_device_copyable>, int>>,
                  "__gen_count_mask_and_copy is device copyable with non device copyable types");

    //__gen_expand_count_mask_from_copy
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask_from_copy<
                      oneapi::dpl::__par_backend_hetero::__gen_mask<noop_non_device_copyable>, int>>,
                  "__gen_expand_count_mask_from_copy is device copyable with non device copyable types");

    //__gen_set_balanced_path
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path<
                      oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
                      oneapi::dpl::__par_backend_hetero::__get_bounds_simple, int, binary_op_non_device_copyable,
                      binary_op_non_device_copyable, binary_op_non_device_copyable>>,
                  "__gen_set_balanced_path is device copyable with non device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    // __partition_set_balanced_path_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__partition_set_balanced_path_submitter<
            oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path<
                oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
                oneapi::dpl::__par_backend_hetero::__get_bounds_simple, int, binary_op_non_device_copyable,
                binary_op_non_device_copyable, binary_op_non_device_copyable>,
            oneapi::dpl::execution::DefaultKernelName>>,
        "__partition_set_balanced_path_submitter is device copyable with non device copyable types");
#endif

    //__gen_set_op_from_known_balanced_path
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__gen_set_op_from_known_balanced_path<
            oneapi::dpl::__par_backend_hetero::__set_operation<oneapi::dpl::unseq_backend::_IntersectionTag>,
            oneapi::dpl::__internal::__ignore_call_op, int, binary_op_non_device_copyable,
            binary_op_non_device_copyable, binary_op_non_device_copyable>>,
        "__gen_set_op_from_known_balanced_path is device copyable with non device copyable types");

    //__write_to_id_if
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__write_to_id_if<0, assign_non_device_copyable>>,
        "__write_to_id_if is device copyable with non device copyable types");

    //__write_red_by_seg
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__par_backend_hetero::__write_red_by_seg<binary_op_non_device_copyable>>,
                  "__write_red_by_seg is device copyable with non device copyable types");

    //__write_scan_by_seg
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__write_scan_by_seg<
                      true, int_non_device_copyable, binary_op_non_device_copyable>>,
                  "__write_scan_by_seg is device copyable with non device copyable types");

    // __early_exit_find_or
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__par_backend_hetero::__early_exit_find_or<noop_non_device_copyable, /*__vector_size=*/4>>,
        "__early_exit_find_or is device copyable with non device copyable types");

    // __leaf_sorter
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__par_backend_hetero::__leaf_sorter<range_non_device_copyable, noop_non_device_copyable>>,
        "__leaf_sorter is device copyable with non device copyable types");

    //__red_by_seg_op
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__red_by_seg_op<binary_op_non_device_copyable>>,
        "__red_by_seg_op is device copyable with non device copyable types");

    //__scan_by_seg_op
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_non_device_copyable>>,
        "__scan_by_seg_op is device copyable with non device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__parallel_reduce_then_scan_reduce_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_reduce_submitter<
            true, false,
            oneapi::dpl::__par_backend_hetero::__slm_only_tag<int_non_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_reduce_input<binary_op_non_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_non_device_copyable>,
            oneapi::dpl::unseq_backend::__no_init_value<int_non_device_copyable>,
            oneapi::dpl::execution::DefaultKernelName>>,
        "__parallel_reduce_then_scan_reduce_submitter is device copyable with non device copyable types");

    //__parallel_reduce_then_scan_scan_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__parallel_reduce_then_scan_scan_submitter<
            /*_Bounded*/ false, true, false,
            oneapi::dpl::__par_backend_hetero::__slm_only_tag<int_non_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__scan_by_seg_op<binary_op_non_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__gen_scan_by_seg_scan_input<binary_op_non_device_copyable>,
            oneapi::dpl::__par_backend_hetero::__get_zeroth_element,
            oneapi::dpl::__par_backend_hetero::__write_scan_by_seg<
                true, oneapi::dpl::unseq_backend::__init_value<int_non_device_copyable>, binary_op_non_device_copyable>,
            oneapi::dpl::unseq_backend::__no_init_value<int_non_device_copyable>,
            oneapi::dpl::execution::DefaultKernelName>>,
        "__parallel_reduce_then_scan_scan_submitter is device copyable with non device copyable types");
#endif

    //__not_pred
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__not_pred<noop_non_device_copyable>>,
                  "__not_pred is device copyable with non device copyable types");
    //__reorder_pred
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__reorder_pred<noop_non_device_copyable>>,
                  "__reorder_pred is device copyable with non device copyable types");
    //__pred_at_index
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__pred_at_index<noop_non_device_copyable>>,
                  "__pred_at_index is device copyable with non device copyable types");
    //__unique_at_index
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__unique_at_index<noop_non_device_copyable>>,
                  "__unique_at_index is device copyable with non device copyable types");
    //__equal_value
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__equal_value<int_non_device_copyable>>,
                  "__equal_value is device copyable with non device copyable types");

    //__not_equal_value
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__not_equal_value<int_non_device_copyable>>,
                  "__not_equal_value is device copyable with non device copyable types");

#if _ONEDPL_CPP20_RANGES_PRESENT
    //__ranges_equal_value
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__ranges_equal_value<int_non_device_copyable, noop_device_copyable>>,
                  "__ranges_equal_value is device copyable with non device copyable types");
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__ranges_equal_value<int_device_copyable, noop_non_device_copyable>>,
                  "__ranges_equal_value is device copyable with non device copyable types");
#endif

    //__transform_functor
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__transform_functor<noop_non_device_copyable>>,
                  "__transform_functor is device copyable with non device copyable types");

    //__transform_if_unary_functor
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__transform_if_unary_functor<noop_non_device_copyable, noop_non_device_copyable>>,
        "__transform_if_unary_functor is device copyable with non device copyable types");

    //__transform_if_binary_functor
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__transform_if_binary_functor<noop_non_device_copyable, noop_non_device_copyable>>,
        "__transform_if_binary_functor is device copyable with non device copyable types");

    //__replace_functor
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__replace_functor<int_device_copyable, noop_non_device_copyable>>,
                  "__replace_functor is device copyable with non device copyable types");

    //__replace_copy_functor
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__replace_copy_functor<int_device_copyable, noop_non_device_copyable>>,
                  "__replace_copy_functor is device copyable with non device copyable types");

    //generate_functor
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::generate_functor<int_non_device_copyable>>,
                  "generate_functor is device copyable with non device copyable types");

    using hetero_device_tag = oneapi::dpl::__internal::__hetero_tag<oneapi::dpl::__internal::__device_backend_tag>;
    //__brick_fill
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__internal::__brick_fill<hetero_device_tag, int_non_device_copyable>>,
        "__brick_fill is device copyable with non device copyable types");

    //__brick_fill_n
    static_assert(!sycl::is_device_copyable_v<
                      oneapi::dpl::__internal::__brick_fill_n<hetero_device_tag, int_non_device_copyable>>,
                  "__brick_fill_n is device copyable with non device copyable types");

    //__search_n_unary_predicate
    static_assert(
        !sycl::is_device_copyable_v<
            oneapi::dpl::__internal::__search_n_unary_predicate<int_device_copyable, noop_non_device_copyable>>,
        "__search_n_unary_predicate is device copyable with non device copyable types");

    //__is_heap_check
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__is_heap_check<noop_non_device_copyable>>,
                  "__is_heap_check is device copyable with non device copyable types");

    //tuple
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__internal::tuple<int_non_device_copyable, int_device_copyable>>,
        "tuple is device copyable with non device copyable types");
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::tuple<
                      std::tuple<int_non_device_copyable, int_device_copyable>, int_device_copyable>>,
                  "tuple is device copyable with non device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__segmented_reduce_fixed_lane_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_lane_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_non_device_copyable>>,
        "__segmented_reduce_fixed_lane_submitter is device copyable with non device copyable types");
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            1>>,
        "fixed sub-group submitter accepts a non-device-copyable operation");
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            2>>,
        "fixed paired sub-group submitter accepts a non-device-copyable operation");
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int_non_device_copyable, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_device_copyable, 1>>,
        "fixed sub-group submitter accepts a non-device-copyable accumulator");
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_fixed_sub_group_submitter<
            int_non_device_copyable, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            binary_op_device_copyable, 2>>,
        "fixed paired sub-group submitter accepts a non-device-copyable accumulator");
#    endif

    //__unary_op
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__unary_op<noop_non_device_copyable,
                  noop_non_device_copyable>>, "__unary_op is device copyable with non device copyable types");

    //__binary_op
    static_assert(!sycl::is_device_copyable_v<oneapi::dpl::__internal::__binary_op<noop_non_device_copyable,
                  noop_non_device_copyable, noop_non_device_copyable>>,
                  "__binary_op is device copyable with non device copyable types");

#if !_PSTL_ICPX_DEVICE_COPYABLE_SUBMITTER_BROKEN
    //__segmented_reduce_flat_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_flat_tuning>>,
        "__segmented_reduce_flat_submitter is device copyable with non device copyable types");
    //__segmented_reduce_work_group_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_work_group_tuning>>,
        "__segmented_reduce_work_group_submitter is device copyable with non device copyable types");
    //__segmented_reduce_sub_group_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_sub_group_tuning>>,
        "__segmented_reduce_sub_group_submitter is device copyable with non device copyable types");
    //__segmented_reduce_lane_submitter
    static_assert(
        !sycl::is_device_copyable_v<oneapi::dpl::__par_backend_hetero::__segmented_reduce_lane_submitter<
            int, oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>,
            oneapi::dpl::__par_backend_hetero::__internal::__optional_kernel_name<>, binary_op_non_device_copyable,
            oneapi::dpl::__par_backend_hetero::__segmented_reduce_lane_tuning>>,
        "__segmented_reduce_lane_submitter is device copyable with non device copyable types");
#endif
}

#endif // TEST_DPCPP_BACKEND_PRESENT

std::int32_t
main()
{
#if TEST_DPCPP_BACKEND_PRESENT
    test_device_copyable();
    test_non_device_copyable();
#endif // TEST_DPCPP_BACKEND_PRESENT
    return done(TEST_DPCPP_BACKEND_PRESENT);
}
