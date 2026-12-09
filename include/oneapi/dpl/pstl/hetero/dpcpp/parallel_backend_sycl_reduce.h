// -*- C++ -*-
//===-- parallel_backend_sycl_reduce.h --------------------------------===//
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

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_H

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "sycl_defs.h"
#include "parallel_backend_sycl_utils.h"
#include "execution_sycl_defs.h"
#include "unseq_backend_sycl.h"
#include "utils_ranges_sycl.h"
#include "sycl_traits.h" //SYCL traits specialization for some oneDPL types.

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

template <typename... _Name>
class __reduce_small_kernel;

template <typename... _Name>
class __reduce_mid_device_kernel;

template <typename... _Name>
class __reduce_mid_work_group_kernel;

template <typename... _Name>
class __reduce_kernel;

// Adjust number of sequential operations per work-item based on the vector size. Single elements are kept to
// improve performance of small arrays or remainder loops.
template <std::uint8_t _VecSize, typename _Size>
_Size
__adjust_iters_per_work_item(_Size __iters_per_work_item)
{
    if (__iters_per_work_item > 1)
        return oneapi::dpl::__internal::__dpl_ceiling_div(__iters_per_work_item, _VecSize) * _VecSize;
    return __iters_per_work_item;
}

// Single work group kernel that transforms and reduces __n elements to the single result.
template <typename _Tp, typename _NDItemId, typename _Size, typename _TransformPattern, typename _ReducePattern,
          typename _InitType, typename _AccLocal, typename _Res, typename... _Acc>
void
__work_group_reduce_kernel(const _NDItemId __item, const _Size __n, const _Size __iters_per_work_item,
                           const bool __is_full, _TransformPattern __transform_pattern, _ReducePattern __reduce_pattern,
                           _InitType __init, const _AccLocal& __local_mem, _Res* __res_ptr, const _Acc&... __acc)
{
    auto __local_idx = __item.get_local_id(0);
    const _Size __group_size = __item.get_local_range().size();
    oneapi::dpl::__internal::__lazy_ctor_storage<_Tp> __result;
    // 1. Initialization (transform part). Fill local memory
    __transform_pattern(__item, __n, __iters_per_work_item, /*global_offset*/ (_Size)0, __is_full,
                        /*__n_groups*/ (_Size)1, __result, __acc...);

    const _Size __n_items = __transform_pattern.output_size(__n, __group_size, __iters_per_work_item);
    // 2. Reduce within work group using local memory
    auto __reduced_value = __reduce_pattern(__item, __n_items, __result, __local_mem);
    if (__item.get_global_id(0) < __n_items)
    {
        __result.__v = __reduced_value;
        if (__local_idx == 0)
        {
            __reduce_pattern.apply_init(__init, __result.__v);
            __res_ptr[0] = __result.__v;
        }
        __result.__destroy();
    }
}

// Device kernel that transforms and reduces __n elements to the number of work groups preliminary results.
template <typename _Tp, typename _NDItemId, typename _Size, typename _TransformPattern, typename _ReducePattern,
          typename _AccLocal, typename _Tmp, typename... _Acc>
void
__device_reduce_kernel(const _NDItemId __item, const _Size __n, const _Size __iters_per_work_item, const bool __is_full,
                       const _Size __n_groups, _TransformPattern __transform_pattern, _ReducePattern __reduce_pattern,
                       const _AccLocal& __local_mem, _Tmp* __reduce_result_ptr, const _Acc&... __acc)
{
    auto __local_idx = __item.get_local_id(0);
    auto __group_idx = __item.get_group(0);
    const _Size __group_size = __item.get_local_range().size();
    oneapi::dpl::__internal::__lazy_ctor_storage<_Tp> __result;
    // 1. Initialization (transform part). Fill local memory
    __transform_pattern(__item, __n, __iters_per_work_item, /*global_offset*/ (_Size)0, __is_full, __n_groups, __result,
                        __acc...);

    const _Size __n_items = __transform_pattern.output_size(__n, __group_size, __iters_per_work_item);
    // 2. Reduce within work group using local memory
    auto __reduced_value = __reduce_pattern(__item, __n_items, __result, __local_mem);
    if (__item.get_global_id(0) < __n_items)
    {
        __result.__v = __reduced_value;
        if (__local_idx == 0)
            __reduce_result_ptr[__group_idx] = __result.__v;
        __result.__destroy();
    }
}

//------------------------------------------------------------------------
// parallel_transform_reduce - async patterns
// Please see the comment above __parallel_for_small_submitter for optional kernel name explanation
//------------------------------------------------------------------------

template <typename _ResultType>
using __transform_reduce_storage_holder = __storage_holder<1, _ResultType>;

// Parallel_transform_reduce for a small arrays using a single work group.
// Transforms and reduces __work_group_size * __iters_per_work_item elements.
template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename _KernelName>
struct __parallel_transform_reduce_small_submitter;

template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename... _Name>
struct __parallel_transform_reduce_small_submitter<_Tp, _Commutative, _VecSize,
                                                   __internal::__optional_kernel_name<_Name...>>
{
    template <typename _Size, typename _ReduceOp, typename _TransformOp, typename _InitType, typename... _Ranges>
    sycl::event
    operator()(sycl::queue& __q, __result_storage<_Tp>& __result, const _Size __n, const _Size __work_group_size,
               const _Size __iters_per_work_item, _ReduceOp __reduce_op, _TransformOp __transform_op, _InitType __init,
               _Ranges&&... __rngs) const
    {
        auto __transform_pattern =
            unseq_backend::transform_reduce<_ReduceOp, _TransformOp, _Tp, _Commutative, _VecSize>{__reduce_op,
                                                                                                  __transform_op};
        auto __reduce_pattern = unseq_backend::reduce_over_group<_ReduceOp, _Tp>{__reduce_op};
        const bool __is_full = __n == __work_group_size * __iters_per_work_item;

        return __q.submit([&, __n](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __rngs...); // get an access to data under SYCL buffer
            auto __result_acc = __get_accessor(sycl::write_only, __result, __cgh, __dpl_sycl::__no_init{});
            std::size_t __local_mem_size = __reduce_pattern.local_mem_req(__work_group_size);
            __dpl_sycl::__local_accessor<_Tp> __temp_local(sycl::range<1>(__local_mem_size), __cgh);
            __cgh.parallel_for<_Name...>(
                sycl::nd_range<1>(sycl::range<1>(__work_group_size), sycl::range<1>(__work_group_size)),
                [=](sycl::nd_item<1> __item) {
                    _Tp* __res_ptr = __result_acc.__data();
                    __work_group_reduce_kernel<_Tp>(__item, __n, __iters_per_work_item, __is_full, __transform_pattern,
                                                    __reduce_pattern, __init, __temp_local, __res_ptr, __rngs...);
                });
        });
    }
}; // struct __parallel_transform_reduce_small_submitter

template <typename _CustomName, typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename _Size,
          typename _ReduceOp, typename _TransformOp, typename _InitType, typename... _Ranges>
sycl::event
__parallel_transform_reduce_small_impl(sycl::queue& __q, __transform_reduce_storage_holder<_Tp>& __holder,
                                       const _Size __n, const _Size __work_group_size,
                                       const _Size __iters_per_work_item, _ReduceOp __reduce_op,
                                       _TransformOp __transform_op, _InitType __init, _Ranges&&... __rngs)
{
    using _ReduceKernel =
        oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__reduce_small_kernel<_CustomName>>;

    __result_storage<_Tp> __result{__q, 1};
    sycl::event __event = __parallel_transform_reduce_small_submitter<_Tp, _Commutative, _VecSize, _ReduceKernel>()(
        __q, __result, __n, __work_group_size, __iters_per_work_item, __reduce_op, __transform_op, __init,
        std::forward<_Ranges>(__rngs)...);

    __holder.template __store<0>(std::move(__result));
    return __event;
}

// Submits the first kernel of the parallel_transform_reduce for mid-sized arrays.
// Uses multiple work groups that each reduce __work_group_size * __iters_per_work_item items and store the preliminary
// results in __temp.
template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename _KernelName>
struct __parallel_transform_reduce_device_kernel_submitter;

template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename... _KernelName>
struct __parallel_transform_reduce_device_kernel_submitter<_Tp, _Commutative, _VecSize,
                                                           __internal::__optional_kernel_name<_KernelName...>>
{
    template <typename _Size, typename _ReduceOp, typename _TransformOp, typename... _Ranges>
    sycl::event
    operator()(sycl::queue& __q, const _Size __n, const _Size __work_group_size, const _Size __iters_per_work_item,
               _ReduceOp __reduce_op, _TransformOp __transform_op,
               __combined_storage<_Tp>& __scratch_container, _Ranges&&... __rngs) const
    {
        auto __transform_pattern =
            unseq_backend::transform_reduce<_ReduceOp, _TransformOp, _Tp, _Commutative, _VecSize>{__reduce_op,
                                                                                                  __transform_op};
        auto __reduce_pattern = unseq_backend::reduce_over_group<_ReduceOp, _Tp>{__reduce_op};

        // number of buffer elements processed within workgroup
        const _Size __size_per_work_group = __iters_per_work_item * __work_group_size;
        const _Size __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(__n, __size_per_work_group);
        const bool __is_full = __n == __size_per_work_group * __n_groups;

        return __q.submit([&, __n](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __rngs...);
            std::size_t __local_mem_size = __reduce_pattern.local_mem_req(__work_group_size);
            __dpl_sycl::__local_accessor<_Tp> __temp_local(sycl::range<1>(__local_mem_size), __cgh);
            auto __temp_acc = __get_accessor(sycl::write_only, __scratch_container, __cgh, __dpl_sycl::__no_init{});
            __cgh.parallel_for<_KernelName...>(
                sycl::nd_range<1>(sycl::range<1>(__n_groups * __work_group_size), sycl::range<1>(__work_group_size)),
                [=](sycl::nd_item<1> __item) {
                    __device_reduce_kernel<_Tp>(__item, __n, __iters_per_work_item, __is_full, __n_groups,
                                                __transform_pattern, __reduce_pattern, __temp_local,
                                                __temp_acc.__data(), __rngs...);
                });
        });
    }
}; // struct __parallel_transform_reduce_device_kernel_submitter

// Submits the second kernel of the parallel_transform_reduce for mid-sized arrays.
// Uses a single work groups to reduce __n preliminary results stored in __temp and returns a future object with the
// result buffer.
template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename _KernelName>
struct __parallel_transform_reduce_work_group_kernel_submitter;

template <typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename... _KernelName>
struct __parallel_transform_reduce_work_group_kernel_submitter<_Tp, _Commutative, _VecSize,
                                                               __internal::__optional_kernel_name<_KernelName...>>
{
    template <typename _Size, typename _ReduceOp, typename _InitType>
    sycl::event
    operator()(sycl::queue& __q, const sycl::event& __reduce_event, const _Size __n, const _Size __work_group_size,
               const _Size __iters_per_work_item, _ReduceOp __reduce_op, _InitType __init,
               __combined_storage<_Tp>& __scratch_and_result) const
    {
        using unseq_backend::__unchanged;
        auto __transform_pattern = unseq_backend::transform_reduce<_ReduceOp, __unchanged, _Tp, _Commutative, _VecSize>{
                                       __reduce_op, __unchanged{}};
        auto __reduce_pattern = unseq_backend::reduce_over_group<_ReduceOp, _Tp>{__reduce_op};

        const bool __is_full = __n == __work_group_size * __iters_per_work_item;

        return __q.submit([&, __n](sycl::handler& __cgh) {
            __cgh.depends_on(__reduce_event);

            auto __temp_acc = __get_accessor(sycl::read_only, __scratch_and_result, __cgh);
            auto __res_acc = __get_result_accessor(sycl::write_only, __scratch_and_result, __cgh,
                                                   __dpl_sycl::__no_init{});
            __dpl_sycl::__local_accessor<_Tp> __temp_local(sycl::range<1>(__work_group_size), __cgh);

            __cgh.parallel_for<_KernelName...>(
                sycl::nd_range<1>(sycl::range<1>(__work_group_size), sycl::range<1>(__work_group_size)),
                [=](sycl::nd_item<1> __item) {
                    __work_group_reduce_kernel<_Tp>(__item, __n, __iters_per_work_item, __is_full,
                                                    __transform_pattern, __reduce_pattern, __init,
                                                    __temp_local, __res_acc.__data(), __temp_acc.__data());
                });
        });
    }
}; // struct __parallel_transform_reduce_work_group_kernel_submitter

template <typename _CustomName, typename _Tp, typename _Commutative, std::uint8_t _VecSize, typename _Size,
          typename _ReduceOp, typename _TransformOp, typename _InitType, typename... _Ranges>
sycl::event
__parallel_transform_reduce_mid_impl(sycl::queue& __q, __transform_reduce_storage_holder<_Tp>& __holder,
                                     const _Size __n, const _Size __work_group_size,
                                     const _Size __iters_per_work_item_device_kernel,
                                     const _Size __iters_per_work_item_work_group_kernel, _ReduceOp __reduce_op,
                                     _TransformOp __transform_op, _InitType __init, _Ranges&&... __rngs)
{
    using _ReduceDeviceKernel =
        oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__reduce_mid_device_kernel<_CustomName>>;
    using _ReduceWorkGroupKernel = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
        __reduce_mid_work_group_kernel<_CustomName>>;

    // number of buffer elements processed within workgroup
    const _Size __size_per_work_group = __iters_per_work_item_device_kernel * __work_group_size;
    const _Size __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(__n, __size_per_work_group);
    __combined_storage<_Tp> __scratch_and_result{__q, __n_groups, 1};

    sycl::event __reduce_event =
        __parallel_transform_reduce_device_kernel_submitter<_Tp, _Commutative, _VecSize, _ReduceDeviceKernel>()(
            __q, __n, __work_group_size, __iters_per_work_item_device_kernel, __reduce_op, __transform_op,
            __scratch_and_result, std::forward<_Ranges>(__rngs)...);

    __reduce_event =
        __parallel_transform_reduce_work_group_kernel_submitter<_Tp, _Commutative, _VecSize, _ReduceWorkGroupKernel>()(
            __q, __reduce_event, __n_groups, __work_group_size, __iters_per_work_item_work_group_kernel, __reduce_op,
            __init, __scratch_and_result);

    __holder.template __store<0>(std::move(__scratch_and_result));
    return __reduce_event;
}

// General implementation using a tree reduction
template <typename _CustomName, typename _Tp, typename _Commutative, std::uint8_t _VecSize>
struct __parallel_transform_reduce_impl
{
    template <typename _Size, typename _ReduceOp, typename _TransformOp, typename _InitType, typename... _Ranges>
    static sycl::event
    submit(sycl::queue& __q, __transform_reduce_storage_holder<_Tp>& __holder, _Size __n, _Size __work_group_size,
           const _Size __iters_per_work_item, _ReduceOp __reduce_op, _TransformOp __transform_op, _InitType __init,
           _Ranges&&... __rngs)
    {
        using unseq_backend::__unchanged;
        using _ReduceKernel = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_generator<
            __reduce_kernel, _CustomName, _Tp, _ReduceOp, _TransformOp, __unchanged, _Ranges...>;

        auto __transform_pattern1 = unseq_backend::transform_reduce<_ReduceOp, _TransformOp, _Tp, _Commutative,
                                                                    _VecSize>{__reduce_op, __transform_op};
        auto __transform_pattern2 = unseq_backend::transform_reduce<_ReduceOp, __unchanged, _Tp, _Commutative,
                                                                    _VecSize>{__reduce_op, __unchanged{}};
        auto __reduce_pattern = unseq_backend::reduce_over_group<_ReduceOp, _Tp>{__reduce_op};

#if _ONEDPL_COMPILE_KERNEL
        auto __precompiled_kernel_reduce = __internal::__kernel_compiler<_ReduceKernel>::__compile(__q);
        // The kernel may support fewer work-items per work-group than chosen by the caller
        __work_group_size = static_cast<_Size>(oneapi::dpl::__internal::__select_work_group_size(
            __q.get_device(), oneapi::dpl::__internal::__wg_size_limits(static_cast<std::size_t>(__work_group_size)),
            __precompiled_kernel_reduce));
#endif

        const _Size __size_per_work_group =
            __iters_per_work_item * __work_group_size; // number of buffer elements processed within workgroup
        _Size __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(__n, __size_per_work_group);

        // Create temporary global buffers to store temporary values
        const std::size_t __n_scratch = 2 * __n_groups;
        __combined_storage<_Tp> __scratch_and_result{__q, __n_scratch, 1};

        // __is_first == true. Reduce over each work_group
        // __is_first == false. Reduce between work groups
        bool __is_first = true;

        // For memory utilization it's better to use one big buffer instead of two small because size of the buffer is
        // close to a few MB
        _Size __offset_1 = 0;
        _Size __offset_2 = __n_groups;

        sycl::event __reduce_event;
        do
        {
            __reduce_event = __q.submit([&, __is_first, __offset_1, __offset_2, __n, __n_groups](sycl::handler& __cgh) {
                __cgh.depends_on(__reduce_event);
                auto __temp_acc = __get_accessor(sycl::read_write, __scratch_and_result, __cgh,
                    __is_first ? sycl::property_list{__dpl_sycl::__no_init{}} : sycl::property_list{});
                auto __res_acc = __get_result_accessor(sycl::write_only, __scratch_and_result, __cgh,
                    __dpl_sycl::__no_init{});

                // get an access to data under SYCL buffer
                oneapi::dpl::__ranges::__require_access(__cgh, __rngs...);
                std::size_t __local_mem_size = __reduce_pattern.local_mem_req(__work_group_size);
                __dpl_sycl::__local_accessor<_Tp> __temp_local(sycl::range<1>(__local_mem_size), __cgh);
#if _ONEDPL_COMPILE_KERNEL && _ONEDPL_SYCL2020_KERNEL_BUNDLE_PRESENT
                __cgh.use_kernel_bundle(__precompiled_kernel_reduce.get_kernel_bundle());
#endif
                __cgh.parallel_for<_ReduceKernel>(
#if _ONEDPL_COMPILE_KERNEL && !_ONEDPL_SYCL2020_KERNEL_BUNDLE_PRESENT && _ONEDPL_LIBSYCL_PROGRAM_PRESENT
                    __precompiled_kernel_reduce,
#endif
                    sycl::nd_range<1>(sycl::range<1>(__n_groups * __work_group_size),
                                      sycl::range<1>(__work_group_size)),
                    [=](sycl::nd_item<1> __item) {
                        _Tp* __temp_ptr = __temp_acc.__data();
                        _Tp* __res_ptr = __res_acc.__data();
                        auto __local_idx = __item.get_local_id(0);
                        auto __group_idx = __item.get_group(0);
                        // 1. Initialization (transform part). Fill local memory
                        _Size __n_items;
                        const bool __is_full = __n == __size_per_work_group * __n_groups;
                        oneapi::dpl::__internal::__lazy_ctor_storage<_Tp> __result;
                        if (__is_first)
                        {
                            __transform_pattern1(__item, __n, __iters_per_work_item, /*global_offset*/ (_Size)0,
                                                 __is_full, __n_groups, __result, __rngs...);
                            __n_items = __transform_pattern1.output_size(__n, __work_group_size, __iters_per_work_item);
                        }
                        else
                        {
                            __transform_pattern2(__item, __n, __iters_per_work_item, __offset_2, __is_full, __n_groups,
                                                 __result, __temp_ptr);
                            __n_items = __transform_pattern2.output_size(__n, __work_group_size, __iters_per_work_item);
                        }
                        // 2. Reduce within work group using local memory
                        auto __reduced_value = __reduce_pattern(__item, __n_items, __result, __temp_local);
                        if (__item.get_global_id(0) < __n_items)
                        {
                            __result.__v = __reduced_value;
                            if (__local_idx == 0)
                            {
                                // final reduction
                                if (__n_groups == 1)
                                {
                                    __reduce_pattern.apply_init(__init, __result.__v);
                                    __res_ptr[0] = __result.__v;
                                }

                                __temp_ptr[__offset_1 + __group_idx] = __result.__v;
                            }
                            __result.__destroy();
                        }
                    });
            });
            __is_first = false;
            std::swap(__offset_1, __offset_2);
            __n = __n_groups;
            __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(__n, __size_per_work_group);
        } while (__n > 1);

        __holder.template __store<0>(std::move(__scratch_and_result));
        return __reduce_event;
    }
}; // struct __parallel_transform_reduce_impl

// General version of parallel_transform_reduce.
// The binary operator must be associative but commutativity is only required by some of the algorithms using
// __parallel_transform_reduce. This is provided by the _Commutative parameter. Commutative algorithms use
// coalesced loads from global memory if beneficial. Non-commutative algorithms processes elements in order.
//
// Each work item transforms and reduces __iters_per_work_item elements from global memory and stores the result in SLM.
// Each work group of size __work_group_size reduces the preliminary results of each work item in a group reduction
// using SLM.
// A single-work group implementation is used for small arrays.
// Mid-sized arrays use two tree reductions with independent __iters_per_work_item.
// Big arrays are processed with a recursive tree reduction. __work_group_size * __iters_per_work_item elements are
// reduced in each step.
template <typename _Tp, typename _Commutative, typename _ExecutionPolicy, typename _ReduceOp, typename _TransformOp,
          typename _InitType, typename... _Ranges>
sycl::event
__parallel_transform_reduce_async(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec,
                                  __transform_reduce_storage_holder<_Tp>& __holder, _ReduceOp __reduce_op,
                                  _TransformOp __transform_op, _InitType __init, _Ranges&&... __rngs)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

    sycl::queue __q_local = __exec.queue();

    auto __n = oneapi::dpl::__ranges::__first_size_calc{}(__rngs...);
    assert(__n > 0);
    using _Size = decltype(__n);

    // Empirically found tuning parameters for typical devices.
    constexpr _Size __max_iters_per_work_item = 32;
    constexpr std::size_t __wg_size_reduce_cap = 256;
    static_assert(__wg_size_reduce_cap * __max_iters_per_work_item <= std::numeric_limits<std::uint16_t>::max(),
                  "Out of 16-bit addressing range");
    constexpr std::uint8_t __vector_size = 4;
    constexpr std::uint32_t __oversubscription = 2;

    // Get the work group size limited to __wg_size_reduce_cap for performance on GPUs (empirically tested) and adjusted
    // to the local memory limit. Pessimistically double the memory requirement to take into account memory used by
    // compiled kernel.
    const std::size_t __work_group_size = oneapi::dpl::__internal::__select_work_group_size(
        __q_local.get_device(), oneapi::dpl::__internal::__wg_size_limits(
                                    std::min(__wg_size_reduce_cap, oneapi::dpl::__internal::__local_mem_work_group_size(
                                                                       __q_local.get_device(), sizeof(_Tp) * 2))));
    const _Size __max_elements_per_wg = __work_group_size * __max_iters_per_work_item;

    // Use single work group implementation if less than __max_iters_per_work_item elements per work-group.
    // We can use 16-bit addressing since we have at most __wg_size_reduce_cap * __max_iters_per_work_item elements.
    // Update this in case of changing __wg_size_reduce_cap or __max_iters_per_work_item.
    if (__n <= __max_elements_per_wg)
    {
        const auto __n_short = static_cast<std::uint16_t>(__n);
        const auto __work_group_size_short = static_cast<std::uint16_t>(__work_group_size);
        std::uint16_t __iters_per_work_item = oneapi::dpl::__internal::__dpl_ceiling_div(__n_short, __work_group_size);
        __iters_per_work_item = __adjust_iters_per_work_item<__vector_size>(__iters_per_work_item);
        return __parallel_transform_reduce_small_impl<_CustomName, _Tp, _Commutative, __vector_size>(
            __q_local, __holder, __n_short, __work_group_size_short, __iters_per_work_item, __reduce_op, __transform_op,
            __init, std::forward<_Ranges>(__rngs)...);
    }
    // Use two-step tree reduction.
    // First step reduces __work_group_size * __iters_per_work_item_device_kernel elements.
    // Second step reduces __work_group_size * __iters_per_work_item_work_group_kernel elements.
    // We can use 32-bit addressing since we have at most (__wg_size_reduce_cap * __max_iters_per_work_item) ^ 2
    // elements.
    // Update this in case of changing __wg_size_reduce_cap or __max_iters_per_work_item.
    if (__n <= __max_elements_per_wg * __max_elements_per_wg)
    {
        const auto __n_short = static_cast<std::uint32_t>(__n);
        const auto __work_group_size_short = static_cast<std::uint32_t>(__work_group_size);
        // Fully-utilize the device by running a work-group per compute unit.
        // Add a factor more work-groups than compute units to fully utilizes the device and hide latencies.
        const std::uint32_t __max_cu = oneapi::dpl::__internal::__max_compute_units(__q_local.get_device());
        std::uint32_t __n_groups = __max_cu * __oversubscription;
        std::uint32_t __iters_per_work_item_device_kernel =
            oneapi::dpl::__internal::__dpl_ceiling_div(__n_short, __n_groups * __work_group_size_short);
        __iters_per_work_item_device_kernel =
            __adjust_iters_per_work_item<__vector_size>(__iters_per_work_item_device_kernel);

        // Lower the number of iterations to not exceed the empirically found limit.
        // This increases the number of work-groups up to the limit of work-group size times __max_iters_per_work_item.
        if (__iters_per_work_item_device_kernel > __max_iters_per_work_item)
        {
            __iters_per_work_item_device_kernel = __max_iters_per_work_item;
            __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(__n_short, __max_elements_per_wg);
        }
        std::uint32_t __iters_per_work_item_work_group_kernel =
            oneapi::dpl::__internal::__dpl_ceiling_div(__n_groups, __work_group_size_short);
        __iters_per_work_item_work_group_kernel =
            __adjust_iters_per_work_item<__vector_size>(__iters_per_work_item_work_group_kernel);
        return __parallel_transform_reduce_mid_impl<_CustomName, _Tp, _Commutative, __vector_size>(
            __q_local, __holder, __n_short, __work_group_size_short, __iters_per_work_item_device_kernel,
            __iters_per_work_item_work_group_kernel, __reduce_op, __transform_op, __init,
            std::forward<_Ranges>(__rngs)...);
    }
    // Otherwise use a recursive tree reduction with __max_iters_per_work_item __iters_per_work_item.
    const auto __work_group_size_long = static_cast<_Size>(__work_group_size);
    return __parallel_transform_reduce_impl<_CustomName, _Tp, _Commutative, __vector_size>::submit(
        __q_local, __holder, __n, __work_group_size_long, __max_iters_per_work_item, __reduce_op, __transform_op,
        __init, std::forward<_Ranges>(__rngs)...);
}

template <typename _Tp, typename _Commutative, typename _ExecutionPolicy, typename _ReduceOp, typename _TransformOp,
          typename _InitType, typename... _Ranges>
_Tp
__parallel_transform_reduce(oneapi::dpl::__internal::__device_backend_tag __tag, _ExecutionPolicy&& __exec,
                            _ReduceOp __reduce_op, _TransformOp __transform_op, _InitType __init, _Ranges&&... __rngs)
{
    __transform_reduce_storage_holder<_Tp> __holder(__exec.queue());
    sycl::event __event = __parallel_transform_reduce_async<_Tp, _Commutative>(
        __tag, std::forward<_ExecutionPolicy>(__exec), __holder, __reduce_op, __transform_op, __init,
        std::forward<_Ranges>(__rngs)...);
    __event.wait_and_throw();

    oneapi::dpl::__internal::__lazy_ctor_storage<_Tp> __result;
    __holder.template __copy_result<0>(&__result.__v, 1);
    oneapi::dpl::__internal::__scoped_destroyer<_Tp> __destroy_when_leaving_scope{__result};

    return __result.__v;
}
} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_H
