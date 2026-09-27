// -*- C++ -*-
//===-- parallel_backend_sycl.h -------------------------------------------===//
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

//!!! NOTE: This file should be included under the macro _ONEDPL_BACKEND_SYCL

// This header guard is used to check inclusion of DPC++ backend.
// Changing this macro may result in broken tests.
#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_H

#include <cassert>
#include <algorithm>
#include <type_traits>
#include <functional>
#include <utility>
#include <cmath>
#include <limits>
#include <cstdint>
#include <array>
#include <tuple>
#include <memory> // std::align
#include <iterator>
#include <exception>

#include "../../iterator_impl.h"
#include "../../execution_impl.h"
#include "../../utils_ranges.h"
#include "../../ranges_defs.h"
#include "../../tuple_impl.h"
#include "../../utils.h"

#include "sycl_defs.h"
#include "parallel_backend_sycl_utils.h"
#include "parallel_backend_sycl_for.h"
#include "parallel_backend_sycl_reduce.h"
#include "parallel_backend_sycl_merge.h"
#include "parallel_backend_sycl_merge_sort.h"
#include "parallel_backend_sycl_reduce_by_segment.h"
#include "parallel_backend_sycl_reduce_then_scan.h"
#include "parallel_backend_sycl_set_operations.h"
#include "execution_sycl_defs.h"
#include "sycl_iterator.h"
#include "unseq_backend_sycl.h"
#include "utils_ranges_sycl.h"
#include "../../functional_impl.h" // for oneapi::dpl::identity

#define _ONEDPL_USE_RADIX_SORT (_ONEDPL_USE_SUB_GROUPS && _ONEDPL_USE_GROUP_ALGOS)

#if _ONEDPL_USE_RADIX_SORT
#    include "parallel_backend_sycl_radix_sort.h"
#endif

#include "sycl_traits.h" //SYCL traits specialization for some oneDPL types.

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

// set of class templates to name kernels

template <typename... _Name>
class __find_or_kernel_one_wg;

template <typename... _Name>
class __find_or_kernel_init;

template <typename... _Name>
class __find_or_kernel;

template <typename... _Name>
class __scan_single_wg_kernel;

template <typename... _Name>
class __scan_single_wg_dynamic_kernel;

template <typename... Name>
class __scan_copy_single_wg_kernel;

template <typename... Name>
class __scan_compact_single_wg_kernel;

template <typename _CustomName, typename _Index, typename _Range1, typename _Range2>
__future<sycl::event>
__parallel_copy_impl(sycl::queue& __q, _Index __count, _Range1&& __rng1, _Range2&& __rng2)
{
    return oneapi::dpl::__par_backend_hetero::__parallel_for_impl<_CustomName>(
        __q,
        unseq_backend::walk_n_vectors_or_scalars<oneapi::dpl::__internal::__pstl_assign>{
            oneapi::dpl::__internal::__pstl_assign{}, static_cast<std::size_t>(__count)},
        __count, std::forward<_Range1>(__rng1), std::forward<_Range2>(__rng2));
}

//------------------------------------------------------------------------
// parallel_transform_scan - async pattern
//------------------------------------------------------------------------

template <typename _ValueType, bool _Inclusive, typename _Group, typename _InPtr, typename _OutPtr,
          typename _BinaryOperation>
void
__scan_work_group(const _Group& __group, _InPtr __begin, _InPtr __end, _OutPtr __out_it, _BinaryOperation __bin_op,
                  unseq_backend::__no_init_value<_ValueType> = {})
{
    if constexpr (_Inclusive)
        __dpl_sycl::__joint_inclusive_scan(__group, __begin, __end, __out_it, __bin_op);
    else
        __dpl_sycl::__joint_exclusive_scan(__group, __begin, __end, __out_it, __bin_op);
}

template <typename _ValueType, bool _Inclusive, typename _Group, typename _InPtr, typename _OutPtr,
          typename _BinaryOperation>
void
__scan_work_group(const _Group& __group, _InPtr __begin, _InPtr __end, _OutPtr __out_it, _BinaryOperation __bin_op,
                  unseq_backend::__init_value<_ValueType> __init)
{
    if constexpr (_Inclusive)
        __dpl_sycl::__joint_inclusive_scan(__group, __begin, __end, __out_it, __bin_op, __init.__value);
    else
        __dpl_sycl::__joint_exclusive_scan(__group, __begin, __end, __out_it, __init.__value, __bin_op);
}

template <bool _Inclusive, typename _KernelName>
struct __parallel_transform_scan_dynamic_single_group_submitter;

template <bool _Inclusive, typename... _ScanKernelName>
struct __parallel_transform_scan_dynamic_single_group_submitter<_Inclusive,
                                                                __internal::__optional_kernel_name<_ScanKernelName...>>
{
    template <typename _InRng, typename _OutRng, typename _InitType, typename _BinaryOperation, typename _UnaryOp>
    sycl::event
    operator()(sycl::queue& __q, _InRng&& __in_rng, _OutRng&& __out_rng, std::size_t __n, _InitType __init,
               _BinaryOperation __bin_op, _UnaryOp __unary_op, ::std::uint16_t __wg_size)
    {
        using _ValueType = typename _InitType::__value_type;

        const ::std::uint16_t __elems_per_item = oneapi::dpl::__internal::__dpl_ceiling_div(__n, __wg_size);
        const ::std::uint16_t __elems_per_wg = __elems_per_item * __wg_size;

        return __q.submit([&](sycl::handler& __hdl) {
            oneapi::dpl::__ranges::__require_access(__hdl, __in_rng, __out_rng);

            auto __lacc = __dpl_sycl::__local_accessor<_ValueType>(sycl::range<1>{__elems_per_wg}, __hdl);
            __hdl.parallel_for<_ScanKernelName...>(
                sycl::nd_range<1>(__wg_size, __wg_size), [=](sycl::nd_item<1> __self_item) {
                    const auto& __group = __self_item.get_group();
                    // This kernel is only launched for sizes less than 2^16
                    const ::std::uint16_t __item_id = __self_item.get_local_linear_id();

                    for (::std::uint16_t __idx = __item_id; __idx < __n; __idx += __wg_size)
                    {
                        __lacc[__idx] = __unary_op(__in_rng[__idx]);
                    }

                    auto __ptr = __dpl_sycl::__get_accessor_ptr(__lacc);
                    __scan_work_group<_ValueType, _Inclusive>(__group, __ptr, __ptr + __n, __ptr, __bin_op, __init);

                    for (::std::uint16_t __idx = __item_id; __idx < __n; __idx += __wg_size)
                    {
                        __out_rng[__idx] = __lacc[__idx];
                    }
                });
        });
    }
};

template <bool _Inclusive, std::uint16_t _ElemsPerItem, std::uint16_t _WGSize, typename _KernelName>
struct __parallel_transform_scan_static_single_group_submitter;

template <bool _Inclusive, std::uint16_t _ElemsPerItem, std::uint16_t _WGSize, typename... _ScanKernelName>
struct __parallel_transform_scan_static_single_group_submitter<_Inclusive, _ElemsPerItem, _WGSize,
                                                               __internal::__optional_kernel_name<_ScanKernelName...>>
{
    template <typename _InRng, typename _OutRng, typename _InitType, typename _BinaryOperation, typename _UnaryOp>
    sycl::event
    operator()(sycl::queue& __q, _InRng&& __in_rng, _OutRng&& __out_rng, std::size_t __n, _InitType __init,
               _BinaryOperation __bin_op, _UnaryOp __unary_op)
    {
        using _ValueType = typename _InitType::__value_type;

        constexpr ::uint32_t __elems_per_wg = _ElemsPerItem * _WGSize;

        return __q.submit([&](sycl::handler& __hdl) {
            oneapi::dpl::__ranges::__require_access(__hdl, __in_rng, __out_rng);

            auto __lacc = __dpl_sycl::__local_accessor<_ValueType>(sycl::range<1>{__elems_per_wg}, __hdl);

            __hdl.parallel_for<_ScanKernelName...>(
                sycl::nd_range<1>(_WGSize, _WGSize), [=](sycl::nd_item<1> __self_item) {
                    const auto& __group = __self_item.get_group();
                    // This kernel is only launched for sizes less than 2^16
                    const ::std::uint16_t __item_id = __self_item.get_local_linear_id();

                    auto __lacc_ptr = __dpl_sycl::__get_accessor_ptr(__lacc);
                    for (std::uint16_t __idx = __item_id; __idx < __n; __idx += _WGSize)
                    {
                        __lacc[__idx] = __unary_op(__in_rng[__idx]);
                    }

                    __scan_work_group<_ValueType, _Inclusive>(__group, __lacc_ptr, __lacc_ptr + __n,
                                                              __lacc_ptr, __bin_op, __init);

                    for (std::uint16_t __idx = __item_id; __idx < __n; __idx += _WGSize)
                    {
                        __out_rng[__idx] = __lacc[__idx];
                    }
                });
        });
    }
};

template <typename _CustomName, typename _InRng, typename _OutRng, typename _UnaryOperation, typename _InitType,
          typename _BinaryOperation, typename _Inclusive>
sycl::event
__parallel_transform_scan_single_group(sycl::queue& __q, _InRng&& __in_rng, _OutRng&& __out_rng, std::size_t __n,
                                       _UnaryOperation __unary_op, _InitType __init, _BinaryOperation __binary_op,
                                       _Inclusive)
{
    std::size_t __max_wg_size = oneapi::dpl::__internal::__max_work_group_size(__q);

    // Specialization for devices that have a max work-group size of 1024
    constexpr ::std::uint16_t __targeted_wg_size = 1024;

    if (__max_wg_size >= __targeted_wg_size)
    {
        auto __single_group_scan_f = [&](auto __size_constant) {
            constexpr ::std::uint16_t __size = decltype(__size_constant)::value;
            constexpr ::std::uint16_t __wg_size = ::std::min(__size, __targeted_wg_size);
            constexpr ::std::uint16_t __num_elems_per_item =
                oneapi::dpl::__internal::__dpl_ceiling_div(__size, __wg_size);

            return __parallel_transform_scan_static_single_group_submitter<
                _Inclusive::value, __num_elems_per_item, __wg_size,
                oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
                    __scan_single_wg_kernel<std::integral_constant<std::uint16_t, __wg_size>,
                                            std::integral_constant<std::uint16_t, __num_elems_per_item>,
                                            _BinaryOperation, _Inclusive, _CustomName>>>()(
                __q, std::forward<_InRng>(__in_rng), std::forward<_OutRng>(__out_rng), __n, __init, __binary_op,
                __unary_op);
        };
        if (__n <= 16)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 16>{});
        else if (__n <= 32)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 32>{});
        else if (__n <= 64)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 64>{});
        else if (__n <= 128)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 128>{});
        else if (__n <= 256)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 256>{});
        else if (__n <= 512)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 512>{});
        else if (__n <= 1024)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 1024>{});
        else if (__n <= 2048)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 2048>{});
        else if (__n <= 4096)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 4096>{});
        else if (__n <= 8192)
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 8192>{});
        else
            return __single_group_scan_f(std::integral_constant<::std::uint16_t, 16384>{});
    }
    else
    {
        using _DynamicGroupScanKernel = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
            __par_backend_hetero::__scan_single_wg_dynamic_kernel<_BinaryOperation, _CustomName>>;

        return __parallel_transform_scan_dynamic_single_group_submitter<_Inclusive::value, _DynamicGroupScanKernel>()(
            __q, std::forward<_InRng>(__in_rng), std::forward<_OutRng>(__out_rng), __n, __init, __binary_op, __unary_op,
            __max_wg_size);
    }
}

template <typename _Type>
bool
__group_scan_fits_in_slm(const sycl::queue& __q, std::size_t __n, std::size_t __n_uniform,
                         std::size_t __single_group_upper_limit)
{
    // Pessimistically only use half of the memory to take into account memory used by compiled kernel
    const std::size_t __max_slm_size = __q.get_device().template get_info<sycl::info::device::local_mem_size>() / 2;
    const auto __req_slm_size = sizeof(_Type) * __n_uniform;

    return (__n <= __single_group_upper_limit && __max_slm_size >= __req_slm_size);
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _UnaryOperation, typename _InitType,
          typename _BinaryOperation, typename _Inclusive>
auto /*__future<sycl::event, ...>*/
__parallel_transform_scan(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range1&& __in_rng,
                          _Range2&& __out_rng, std::size_t __n, _UnaryOperation __unary_op, _InitType __init,
                          _BinaryOperation __binary_op, _Inclusive)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    using _Type = typename _InitType::__value_type;

    sycl::queue __q_local = __exec.queue();
    __transform_scan_storage_holder_simple<_Type> __holder(__q_local);

    // The single work-group implementation requires a fundamental type which must be trivially copyable.
    if constexpr (std::is_trivially_copyable_v<_Type>)
    {
        // TODO: Consider re-implementing single group scan to support types without known identities. This could also
        // allow us to use single wg scan for the last block of reduce-then-scan if it is sufficiently small.
        if constexpr (unseq_backend::__can_use_group_reduce_scan<_BinaryOperation, _Type>::value)
        {
            // Next power of 2 greater than or equal to __n
            std::size_t __n_uniform = oneapi::dpl::__internal::__dpl_bit_ceil(__n);

            // GPU: reduce-then-scan is efficient for moderate-sized inputs, so the single-group cutoff is low.
            // CPU: kernel launch overhead dominates, so prefer the single-group path for larger inputs.
            const std::size_t __single_group_upper_limit = __q_local.get_device().is_gpu() ? 2048 : 16384;
            if (__group_scan_fits_in_slm<_Type>(__q_local, __n, __n_uniform, __single_group_upper_limit))
            {
                sycl::event __event = __parallel_transform_scan_single_group<_CustomName>(
                    __q_local, std::forward<_Range1>(__in_rng), std::forward<_Range2>(__out_rng), __n, __unary_op,
                    __init, __binary_op, _Inclusive{});

                return __future{std::move(__event), std::move(__holder).__extract()};
            }
        }
    }
    using _GenInput = oneapi::dpl::__par_backend_hetero::__gen_transform_input<_UnaryOperation, _Type>;
    using _ScanInputTransform = oneapi::dpl::identity;
    using _WriteOp = oneapi::dpl::__par_backend_hetero::__simple_write_to_id;

    _GenInput __gen_transform{__unary_op};

    // Each work-item iteration reads a single input element and applies __unary_op to it. The input element size, not
    // the size of the scanned type produced by __unary_op, is what determines the input footprint of a block.
    constexpr std::uint32_t __bytes_per_work_item_iter = sizeof(oneapi::dpl::__internal::__value_t<_Range1>);

    sycl::event __event = __parallel_transform_reduce_then_scan<
        /*_Bounded*/ false, __bytes_per_work_item_iter, _CustomName>(
        __q_local, __n, std::forward<_Range1>(__in_rng), std::forward<_Range2>(__out_rng), __gen_transform, __binary_op,
        __gen_transform, _ScanInputTransform{}, _WriteOp{}, __init, __holder, _Inclusive{},
        /*_IsUniquePattern=*/std::false_type{});
    return __future(std::move(__event), std::move(__holder).__extract());
}

//-------------------------------------------------------------------------------
// Filtering patterns: copy_if, unique_copy, remove_if, etc.; also partition_copy
//-------------------------------------------------------------------------------

struct __parallel_filter_single_group_base
{
    template <bool __is_in_place = false, typename _Size>
    static std::pair<std::size_t, std::make_unsigned_t<_Size>>
    __local_memory_needed(_Size __n, std::size_t __element_size = 0)
    {
        // Next power of 2 greater than or equal to __n
        std::make_unsigned_t<_Size> __n_uniform =
            oneapi::dpl::__internal::__dpl_bit_ceil(static_cast<std::make_unsigned_t<_Size>>(__n));
        // The kernels use local memory for N predicate evaluations and N output offsets
        std::size_t __lm_items = __n_uniform * 2;
        // The in-place kernel also stores all inputs + padding, while the copy kernel records the input stop position
        if constexpr (__is_in_place)
            __lm_items += oneapi::dpl::__internal::__dpl_ceiling_div(64 + __n * __element_size, sizeof(std::uint16_t));
        else
            __lm_items += 1;
        return {__lm_items, __n_uniform};
    }

    template <bool __is_in_place = false, typename _Size>
    static bool
    __enough_local_memory(sycl::queue __q, _Size __n, std::size_t __element_size = 0)
    {
        // Pessimistically expect only half of local memory to account for possible memory use by the compiled code
        std::size_t __available = __q.get_device().template get_info<sycl::info::device::local_mem_size>() / 2;
        return __available >= __local_memory_needed<__is_in_place>(__n, __element_size).first * sizeof(std::uint16_t);
    }

    template <typename _Rng, typename _IndexPred, typename _Func>
    static void
    __store_predicate_values(_Rng&& __rng, _IndexPred __pred, std::uint16_t* __lm_ptr, std::uint16_t __start,
                             std::uint16_t __stop, std::uint16_t __stride, _Func __temp_store_if)
    {
        using __element_type = oneapi::dpl::__internal::__value_t<_Rng>;
        for (std::uint16_t __idx = __start; __idx < __stop; __idx += __stride)
        {
            __lm_ptr[__idx] = static_cast<std::uint16_t>(__pred(__rng, __idx));
            // "Materialize" the element to deal with tuples of references for zip_iterator etc.
            __temp_store_if(__idx, __element_type(__rng[__idx]), __lm_ptr[__idx]);
        }
    }

    template <typename _Func>
    static void
    __gather_output(std::uint16_t* __lm_ptr, std::uint16_t __start, std::uint16_t __stop, std::uint16_t __stride,
                    std::uint32_t __n_uniform, _Func __write_from_to)
    {
        for (std::uint16_t __idx = __start; __idx < __stop; __idx += __stride)
        {
            if (__lm_ptr[__idx])
            {
                const std::uint16_t __out_pos = __lm_ptr[__idx + __n_uniform];
                __write_from_to(__idx, __out_pos);
            }
        }
    }

    // Shared operator() structure: handles result storage, queue submission, __require_access,
    // WG size computation, SLM allocation, result retrieval.
    template <bool __is_in_place, std::size_t _NResults, typename _Size, typename... _KernelName,
              typename _KernelBody, typename... _Ranges>
    static std::array<_Size, _NResults>
    __execute(sycl::queue& __q, _Size __n, std::size_t __max_wg_size, std::size_t __element_size,
              _KernelBody&& __kernel_body, _Ranges&&... __rngs)
    {
        assert(__max_wg_size <= std::numeric_limits<std::uint16_t>::max());

        __result_storage<_Size> __result{__q, _NResults};
        __q.submit([&](sycl::handler& __hdl) {
            oneapi::dpl::__ranges::__require_access(__hdl, __rngs...);

            std::make_unsigned_t<_Size> __n_uniform;
            std::size_t __lsize;
            // Since __n_uniform is captured into a lambda, structured binding cannot be used here till C++20
            std::tie(__lsize, __n_uniform) = __local_memory_needed<__is_in_place>(__n, __element_size);
            auto __lacc = __dpl_sycl::__local_accessor<std::uint16_t>(sycl::range<1>(__lsize), __hdl);
            auto __res_acc = __get_accessor(sycl::write_only, __result, __hdl, __dpl_sycl::__no_init{});
            const auto __wg_size = static_cast<std::uint16_t>(std::min<std::size_t>(__n_uniform, __max_wg_size));

            __hdl.parallel_for<_KernelName...>(sycl::nd_range<1>(__wg_size, __wg_size),
                [=](sycl::nd_item<1> __self_item) {
                    std::uint16_t* __lm_ptr = __dpl_sycl::__get_accessor_ptr(__lacc);
                    _Size* __res_ptr = __res_acc.__data();
                    __kernel_body(__self_item, __wg_size, __n_uniform, __lm_ptr, __res_ptr);
                });
        }).wait_and_throw();

        std::array<_Size, _NResults> __ret;
        __result.__copy_result(__ret.data(), _NResults);
        return __ret;
    }
};

template <typename _KernelName>
struct __parallel_copy_if_single_group_functor;

template <typename... _ScanKernelName>
struct __parallel_copy_if_single_group_functor<__internal::__optional_kernel_name<_ScanKernelName...>>
    : __parallel_filter_single_group_base
{
    template <typename _InRng, typename _OutRng, typename _Size, typename _IndexPred, typename _Assign>
    std::array<_Size, 2>
    operator()(sycl::queue& __q, _InRng&& __in_rng, _OutRng&& __out_rng, _Size __n, _Size __n_out, _IndexPred __pred,
               _Assign __assign, std::size_t __max_wg_size)
    {
        // This type is needed to properly assign an internal tuple to std::tuple, such as with zip_iterator
        using __repacked_out_type = oneapi::dpl::__internal::__repacked_tuple_t<decltype(__out_rng[0])>;

        return __execute</*__is_in_place=*/false, /*_NResults=*/2, _Size, _ScanKernelName...>(
            __q, __n, __max_wg_size, /*__element_size=*/0,
            [=](sycl::nd_item<1> __self_item, std::uint16_t __wg_size, std::uint32_t __n_uniform,
                std::uint16_t* __lm_ptr, _Size* __res_ptr)
            {
                sycl::group __group = __self_item.get_group();
                // This kernel is only launched for sizes less than 2^16
                const std::uint16_t __item_id = __self_item.get_local_linear_id();

                // Build a predicate mask in local memory
                __store_predicate_values(__in_rng, __pred, __lm_ptr, __item_id, std::uint16_t(__n), __wg_size,
                                         oneapi::dpl::__internal::__ignore_call_op{});
                if (__item_id == 0)
                {
                    // Store the input size as the expected stop position
                    __lm_ptr[2 * __n_uniform] = std::uint16_t(__n);
                }

                // Scan the mask
                __dpl_sycl::__joint_exclusive_scan(__group, __lm_ptr, __lm_ptr + __n, __lm_ptr + __n_uniform,
                                                   sycl::plus<std::uint16_t>{});

                // Gather matching elements into consecutive output positions;
                __gather_output(__lm_ptr, __item_id, std::uint16_t(__n), __wg_size, __n_uniform,
                                [=](std::uint16_t __idx, std::uint16_t __out_idx) { // writing a single element
                                    if (__out_idx < __n_out)
                                        __assign(__in_rng[__idx], __repacked_out_type{__out_rng[__out_idx]});
                                    // record input stop position if output capacity is reached
                                    if (__out_idx == __n_out)
                                        __lm_ptr[2 * __n_uniform] = __idx;
                                });
                sycl::group_barrier(__group);

                // Calculate stop positions
                if (__item_id == 0)
                {
                    _Size __stop_in = __lm_ptr[2 * __n_uniform];
                    __res_ptr[1] = __stop_in;
                    // For output stop, add predicate of last element to account for the scan's exclusivity
                    __res_ptr[0] = (__stop_in == __n) ? __lm_ptr[__n_uniform + __n - 1] + __lm_ptr[__n - 1] : __n_out;
                }
            },
            __in_rng, __out_rng); // __execute
    }
};

template <typename _KernelName>
struct __parallel_compact_single_group_functor;

template <typename... _ScanKernelName>
struct __parallel_compact_single_group_functor<__internal::__optional_kernel_name<_ScanKernelName...>>
    : __parallel_filter_single_group_base
{
    template <typename _Rng, typename _Size, typename _IndexPred>
    _Size
    operator()(sycl::queue& __q, _Rng&& __rng, _Size __n, _IndexPred __pred, std::size_t __max_wg_size)
    {
        using __element_type = oneapi::dpl::__internal::__value_t<_Rng>;
        constexpr std::size_t __element_size = sizeof(__element_type);
        constexpr std::size_t __alignment = alignof(__element_type);
        static_assert(__alignment <= 64); // due to padding in __local_memory_needed

        return __execute</*__is_in_place=*/true, /*_NResults=*/1, _Size, _ScanKernelName...>(
            __q, __n, __max_wg_size, __element_size,
            [=](sycl::nd_item<1> __self_item, std::uint16_t __wg_size, std::uint32_t __n_uniform,
                std::uint16_t* __lm_ptr, _Size* __res_ptr)
            {
                sycl::group __group = __self_item.get_group();
                // This kernel is only launched for sizes less than 2^16
                const std::uint16_t __item_id = __self_item.get_local_linear_id();

                // The part of local memory to move filtered data through, properly aligned.
                std::uintptr_t __addr = reinterpret_cast<std::uintptr_t>(__lm_ptr + 2 * __n_uniform);
                __addr = (__addr + __alignment - 1) & ~(__alignment - 1);
                __element_type* __temp_storage = reinterpret_cast<__element_type*>(__addr);

                // Build a mask in local memory; move elements to keep into temporary storage
                __store_predicate_values(
                    __rng, __pred, __lm_ptr, __item_id, std::uint16_t(__n), __wg_size,
                    [__temp_storage](std::uint16_t __idx, __element_type&& __elem, std::uint16_t __mask) {
                        if (__mask)
                            new (&__temp_storage[__idx]) __element_type(std::move(__elem));
                    });

                // Exclusive scan over the mask
                __dpl_sycl::__joint_exclusive_scan(__group, __lm_ptr, __lm_ptr + __n, __lm_ptr + __n_uniform,
                                                   sycl::plus<std::uint16_t>{});

                // Gather kept elements into consecutive compacted positions
                __gather_output(__lm_ptr, __item_id, std::uint16_t(__n), __wg_size, __n_uniform,
                                [=](std::uint16_t __idx, std::uint16_t __out_pos) {
                                    __rng[__out_pos] = std::move(__temp_storage[__idx]);
                                    __temp_storage[__idx].~__element_type();
                                });

                // Write new size; synchronization barrier is set by the group scan
                if (__item_id == 0)
                    __res_ptr[0] = static_cast<_Size>(__lm_ptr[__n_uniform + __n - 1] + __lm_ptr[__n - 1]);
            },
            __rng)[0]; // return the only array value
    }
};

template <bool _Bounded, typename _CustomName, typename _InRng, typename _OutRng, typename _Size, typename _GenMask,
          typename _WriteOp, typename _IsUniquePattern>
std::array<_Size, 2>
__parallel_copy_if_reduce_then_scan(sycl::queue& __q, _InRng&& __in_rng, _OutRng&& __out_rng, _Size __n,
                                    _GenMask __generate_mask, _WriteOp __write_op, _IsUniquePattern __is_unique_pattern)
{
    assert(oneapi::dpl::__ranges::__size(__in_rng) == __n);
    using _GenReduceInput = oneapi::dpl::__par_backend_hetero::__gen_count_mask<_GenMask, _Size>;
    using _GenScanInput = oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask<_GenMask, _Size>;
    using _ScanInputTransform = oneapi::dpl::__par_backend_hetero::__get_zeroth_element;

    std::array<_Size, 2> __ret{};
    __transform_scan_storage_holder<_Bounded, _Size, _Size> __holder(__q);

    // Each work-item iteration reads a single input element to evaluate the mask and to copy it to the output.
    constexpr std::uint32_t __bytes_per_work_item_iter = sizeof(oneapi::dpl::__internal::__value_t<_InRng>);

    sycl::event __event = __parallel_transform_reduce_then_scan<_Bounded, __bytes_per_work_item_iter, _CustomName>(
        __q, __n, std::forward<_InRng>(__in_rng), std::forward<_OutRng>(__out_rng), _GenReduceInput{__generate_mask},
        std::plus<_Size>{}, _GenScanInput{__generate_mask}, _ScanInputTransform{}, __write_op,
        oneapi::dpl::unseq_backend::__no_init_value<_Size>{}, __holder, /*_Inclusive=*/std::true_type{},
        __is_unique_pattern, /*__stop_pos_initial_state=*/__n);
    __event.wait_and_throw();

    __holder.template __copy_result<0>(__ret.data(), 1);
    if constexpr (_Bounded)
        __holder.template __copy_result<1>(__ret.data() + 1, 1);
    else
        __ret[1] = __n;
    return __ret;
}

template <typename _CustomName, typename _InRng, typename _Size, typename _GenMask, typename _WriteOp,
          typename _IsUniquePattern>
_Size
__parallel_compact_reduce_then_scan(sycl::queue& __q, _InRng&& __in_rng, _Size __n, _GenMask __generate_mask,
                                    _WriteOp __write_op, _IsUniquePattern __is_unique_pattern)
{
    assert(oneapi::dpl::__ranges::__size(__in_rng) == __n);

    using _ElementT = oneapi::dpl::__internal::__value_t<_InRng>;
    using _GenReduceInput = __par_backend_hetero::__gen_count_mask_and_copy<_GenMask, _Size>;
    using _GenScanInput = __par_backend_hetero::__gen_expand_count_mask_from_copy<_GenMask, _Size>;
    using _ScanInputTransform = __par_backend_hetero::__get_zeroth_element;

    // An iteration reads one input element, stores it into a buffer, and then re-reads from the buffer.
    constexpr std::uint32_t __bytes_per_iter = sizeof(_ElementT) * 2;
    __transform_scan_storage_holder_simple<_Size> __holder(__q);

    sycl::event __event = __parallel_transform_reduce_then_scan</*_Bounded=*/false, __bytes_per_iter, _CustomName,
                                                                /*the type of extra storage*/_ElementT>(
        __q, __n, __in_rng, __in_rng, _GenReduceInput{__generate_mask}, std::plus<_Size>{},
        _GenScanInput{__generate_mask}, _ScanInputTransform{}, __write_op,
        oneapi::dpl::unseq_backend::__no_init_value<_Size>{}, __holder, /*_Inclusive=*/std::true_type{},
        __is_unique_pattern);
    __event.wait_and_throw();

    _Size __new_size;
    __holder.template __copy_result<0>(&__new_size, 1);
    return __new_size;
}

template <bool _Bounded, typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Size,
          typename _BinaryPredicate>
std::array<_Size, 2>
__parallel_unique_copy(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range1&& __rng,
                       _Range2&& __result, _Size __n, _Size __n_out, _BinaryPredicate __pred)
{
    assert(__n_out > 0 && __n > 0);
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    using _Assign = oneapi::dpl::__internal::__pstl_assign;
    std::array<_Size, 2> __ret{};
    sycl::queue __q_local = __exec.queue();

    constexpr std::size_t __max_elem_per_item = 2;
    std::size_t __max_wg_size = oneapi::dpl::__internal::__max_work_group_size(__q_local);

    if (__n <= __max_wg_size * __max_elem_per_item &&
        __parallel_filter_single_group_base::__enough_local_memory(__q_local, __n))
    {
        using _KernelName = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
            __scan_copy_single_wg_kernel<_CustomName>>;
        __ret = __parallel_copy_if_single_group_functor<_KernelName>()(
            __q_local, std::forward<_Range1>(__rng), std::forward<_Range2>(__result), __n, __n_out,
            oneapi::dpl::__internal::__unique_at_index<_BinaryPredicate, true>{__pred}, _Assign{}, __max_wg_size);
    }
    else
    {
        using _GenMask = oneapi::dpl::__par_backend_hetero::__gen_unique_mask<_BinaryPredicate>;
        using _WriteOp = oneapi::dpl::__par_backend_hetero::__write_to_id_if<1, _Assign, /*__unique_copy=*/true>;

        __ret = __parallel_copy_if_reduce_then_scan<_Bounded, _CustomName>(
            __q_local, std::forward<_Range1>(__rng), std::forward<_Range2>(__result), __n, _GenMask{__pred},
            _WriteOp{std::size_t(__n_out)}, /*_IsUniquePattern=*/std::true_type{});
    }

    assert(__ret[0] >= 1 && __n_out >= __ret[0]);
    assert(__ret[1] >= 1 && __n >= __ret[1]);
    assert(__ret[1] >= __ret[0]);
    assert(__ret[0] == __n_out || __ret[1] == __n);
    return __ret;
}

template <bool _Bounded, typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Range3,
          typename _UnaryPredicate>
std::array<std::ptrdiff_t, 2>
__parallel_partition_copy(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range1&& __rng,
                          _Range2&& __out_true, _Range3&& __out_false, _UnaryPredicate __pred)
{
    using diff_t = std::ptrdiff_t;
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    using _GenMask = oneapi::dpl::__par_backend_hetero::__gen_mask<_UnaryPredicate>;
    using _WriteOp = oneapi::dpl::__par_backend_hetero::__write_partitioned;
    using _GenReduceInput = oneapi::dpl::__par_backend_hetero::__gen_count_mask<_GenMask, diff_t>;
    using _GenScanInput = oneapi::dpl::__par_backend_hetero::__gen_expand_count_mask<_GenMask, diff_t>;
    using _ScanInputTransform = oneapi::dpl::__par_backend_hetero::__get_zeroth_element;

    const diff_t __n = oneapi::dpl::__ranges::__size(__rng);
    const diff_t __n_out1 = oneapi::dpl::__ranges::__size(__out_true);
    const diff_t __n_out2 = oneapi::dpl::__ranges::__size(__out_false);
    auto __zipped_output =
        oneapi::dpl::__internal::make_tuple(std::forward<_Range2>(__out_true), std::forward<_Range3>(__out_false));

    sycl::queue __q_local = __exec.queue();
    __transform_scan_storage_holder<_Bounded, diff_t, _WriteOp::__position_type> __holder(__q_local);
    // Each work-item iteration reads a single input element to evaluate the mask and to copy it to the output.
    constexpr std::uint32_t __bytes_per_work_item_iter = sizeof(oneapi::dpl::__internal::__value_t<_Range1>);

    sycl::event __event = __parallel_transform_reduce_then_scan<_Bounded, __bytes_per_work_item_iter, _CustomName>(
        __q_local, __n, std::forward<_Range1>(__rng), std::move(__zipped_output), _GenReduceInput{_GenMask{__pred}},
        std::plus<diff_t>{}, _GenScanInput{_GenMask{__pred}}, _ScanInputTransform{}, _WriteOp{__n_out1, __n_out2},
        oneapi::dpl::unseq_backend::__no_init_value<diff_t>{}, __holder, /*_Inclusive=*/std::true_type{},
        /*_IsUniquePattern=*/std::false_type{}, _WriteOp::__position_type{__n, __n_out1});
    __event.wait_and_throw();

    std::array<diff_t, 2> __ret{};
    std::tuple __results = __get_results(__holder);
    __ret[0] = std::get<0>(__results);
    if constexpr (_Bounded)
    {
        auto [__stop_in, __stop_out1] = std::get<1>(__results);
        __ret[1] = __stop_in;
        if (__stop_out1 < __ret[0])
            __ret[0] = __stop_out1;
    }
    else
        __ret[1] = __n;

    assert(__ret[1] >= __ret[0]);
    assert(__n >= __ret[1]);
    assert(__n_out1 >= __ret[0]);
    assert(__n_out2 >= __ret[1] - __ret[0]);
    assert(__ret[1] == __n || __ret[0] == __n_out1 || __ret[1] - __ret[0] == __n_out2);
    return __ret;
}

template <bool _Bounded, typename _ExecutionPolicy, typename _InRng, typename _OutRng, typename _Size, typename _Pred,
          typename _Assign = oneapi::dpl::__internal::__pstl_assign>
std::array<_Size, 2>
__parallel_copy_if(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _InRng&& __in_rng,
                   _OutRng&& __out_rng, _Size __n, _Size __n_out, _Pred __pred, _Assign __assign = _Assign{})
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    std::array<_Size, 2> __ret{};
    sycl::queue __q_local = __exec.queue();

    constexpr std::size_t __max_elem_per_item = 2;
    std::size_t __max_wg_size = oneapi::dpl::__internal::__max_work_group_size(__q_local);

    // Note: earlier the data size for the single group kernel was capped by 2048
    // The change might impact platforms with __max_wg_size > 1024
    if (__n <= __max_wg_size * __max_elem_per_item &&
        __parallel_filter_single_group_base::__enough_local_memory(__q_local, __n))
    {
        using _KernelName = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
            __scan_copy_single_wg_kernel<_CustomName>>;
        __ret = __parallel_copy_if_single_group_functor<_KernelName>()(
            __q_local, std::forward<_InRng>(__in_rng), std::forward<_OutRng>(__out_rng), __n, __n_out,
            oneapi::dpl::__internal::__pred_at_index{__pred}, __assign, __max_wg_size);
    }
    else
    {
        using _GenMask = oneapi::dpl::__par_backend_hetero::__gen_mask<_Pred>;
        using _WriteOp = oneapi::dpl::__par_backend_hetero::__write_to_id_if<0, _Assign>;

        __ret = __parallel_copy_if_reduce_then_scan<_Bounded, _CustomName>(
            __q_local, std::forward<_InRng>(__in_rng), std::forward<_OutRng>(__out_rng), __n, _GenMask{__pred},
            _WriteOp{std::size_t(__n_out), __assign}, /*_IsUniquePattern=*/std::false_type{});
    }

    assert(__ret[0] >= 0 && __n_out >= __ret[0]);
    assert(__ret[1] > 0 && __n >= __ret[1]);
    assert(__ret[1] >= __ret[0]);
    assert(__ret[0] == __n_out || __ret[1] == __n);
    return __ret;
}

template <typename _ExecutionPolicy, typename _InRng, typename _Size, typename _Pred>
_Size
__parallel_remove_if(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _InRng&& __in_rng,
                     _Size __n, _Pred __pred)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    sycl::queue __q_local = __exec.queue();
    oneapi::dpl::__internal::__not_pred<_Pred> __keep_pred{__pred};

    constexpr std::size_t __max_elem_per_item = 5;
    std::size_t __max_wg_size = oneapi::dpl::__internal::__max_work_group_size(__q_local);

    if (__n <= __max_wg_size * __max_elem_per_item &&
        __parallel_filter_single_group_base::__enough_local_memory</*__is_in_place=*/true>(
            __q_local, __n, /*__element_size=*/sizeof(oneapi::dpl::__internal::__value_t<_InRng>)))
    {
        using _KernelName = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
            __scan_compact_single_wg_kernel<_CustomName>>;
        return __parallel_compact_single_group_functor<_KernelName>()(
            __q_local, std::forward<_InRng>(__in_rng), __n, oneapi::dpl::__internal::__pred_at_index{__keep_pred},
            __max_wg_size);
    }
    else
    {
        return __parallel_compact_reduce_then_scan<_CustomName>(
            __q_local, std::forward<_InRng>(__in_rng), __n,
            __par_backend_hetero::__gen_mask<oneapi::dpl::__internal::__not_pred<_Pred>>{__keep_pred},
            __par_backend_hetero::__write_to_id_if<0, oneapi::dpl::__internal::__pstl_assign>{std::size_t(__n)},
            /*_IsUniquePattern=*/std::false_type{});
    }
}

template <typename _ExecutionPolicy, typename _InRng, typename _Size, typename _BinaryPred>
_Size
__parallel_unique(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _InRng&& __in_rng,
                  _Size __n, _BinaryPred __pred)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    sycl::queue __q_local = __exec.queue();

    constexpr std::size_t __max_elem_per_item = 5;
    std::size_t __max_wg_size = oneapi::dpl::__internal::__max_work_group_size(__q_local);

    if (__n <= __max_wg_size * __max_elem_per_item &&
        __parallel_filter_single_group_base::__enough_local_memory</*__is_in_place=*/true>(
            __q_local, __n, /*__element_size=*/sizeof(oneapi::dpl::__internal::__value_t<_InRng>)))
    {
        using _KernelName = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
            __scan_compact_single_wg_kernel<_CustomName>>;
        return __parallel_compact_single_group_functor<_KernelName>()(
            __q_local, std::forward<_InRng>(__in_rng), __n,
            oneapi::dpl::__internal::__unique_at_index<_BinaryPred, true>{__pred}, __max_wg_size);
    }
    else
    {
        return __parallel_compact_reduce_then_scan<_CustomName>(
            __q_local, std::forward<_InRng>(__in_rng), __n,
            __par_backend_hetero::__gen_unique_mask<_BinaryPred>{__pred},
            __par_backend_hetero::__write_to_id_if<1, oneapi::dpl::__internal::__pstl_assign>{std::size_t(__n)},
            /*_IsUniquePattern=*/std::true_type{});
    }
}

//------------------------------------------------------------------------
// Set operations
//------------------------------------------------------------------------

// balanced path
template <bool _Bounded, typename _CustomName, typename _SetTag, typename _Range1, typename _Range2, typename _Range3,
          typename _Compare, typename _Proj1, typename _Proj2>
auto /*std::tuple<...>*/
__parallel_set_write_a_b_op(_SetTag __set_tag, sycl::queue& __q, _Range1&& __rng1, _Range2&& __rng2, _Range3&& __result,
                            _Compare __comp, _Proj1 __proj1, _Proj2 __proj2)
{
    constexpr __temp_data_array_idx_t __diagonal_spacing = 32;

    using _SetOperation = __set_operation<_SetTag>;
    using _In1ValueT = oneapi::dpl::__internal::__value_t<_Range1>;
    using _In2ValueT = oneapi::dpl::__internal::__value_t<_Range2>;
    using _OutValueT = oneapi::dpl::__internal::__value_t<_Range3>;
    using _TempData = __temp_data_array<__diagonal_spacing, _OutValueT>;
    using _Size = oneapi::dpl::__internal::__difference_t<_Range3>;
    using _ReduceOp = std::plus<_Size>;
    using _BoundsProvider = oneapi::dpl::__par_backend_hetero::__get_bounds_partitioned;

    using _GenReduceInput = oneapi::dpl::__par_backend_hetero::__gen_set_balanced_path<_SetOperation, _BoundsProvider,
                                                                                       _Size, _Compare, _Proj1, _Proj2>;
    using _GenScanInput =
        oneapi::dpl::__par_backend_hetero::__gen_set_op_from_known_balanced_path<_SetOperation, _TempData, _Size,
                                                                                 _Compare, _Proj1, _Proj2>;
    using _ScanInputTransform = oneapi::dpl::__par_backend_hetero::__get_zeroth_element;
    using _WriteOp = oneapi::dpl::__par_backend_hetero::__write_multiple_to_id;

    const std::size_t __n_out = oneapi::dpl::__ranges::__size(__result);
    const auto __n1 = oneapi::dpl::__ranges::__size(__rng1);
    const auto __n2 = oneapi::dpl::__ranges::__size(__rng2);
    const auto __total_size = __n1 + __n2;

    const std::int32_t __num_diagonals = oneapi::dpl::__internal::__dpl_ceiling_div(__total_size, __diagonal_spacing);
    const std::size_t __partition_threshold = 2 * 1024 * 1024;
    // Should be safe to use the type of the range size as the temporary type. Diagonal index will fit in the positive
    // portion of the range so star flag can use sign bit.
    // Const is removed to make sure the buffer can be written to.
    using _TemporaryType = std::remove_const_t<std::make_signed_t<decltype(__n1)>>;

    //TODO: limit to diagonals per block, and only write to a block based index of temporary data
    oneapi::dpl::__par_backend_hetero::__buffer<_TemporaryType> __temp_diags(__num_diagonals);

    constexpr std::uint32_t __average_input_ele_size = (sizeof(_In1ValueT) + sizeof(_In2ValueT)) / 2;

    // Partition into blocks based on SLM size. We want this to fit within L1 cache, and SLM is a related concept and
    // can be queried based upon the device. Performance is not sensitive to exact size in practice.
    const std::size_t __partition_size =
        __q.get_device().template get_info<sycl::info::device::local_mem_size>() / (__average_input_ele_size * 2);

    _GenReduceInput __gen_reduce_input{_SetOperation{},
                                       __diagonal_spacing,
                                       _BoundsProvider{__diagonal_spacing, __partition_size, __partition_threshold},
                                       __comp,
                                       __proj1,
                                       __proj2};

    constexpr std::uint32_t __bytes_per_work_item_iter =
        __average_input_ele_size * (__diagonal_spacing + 1) + sizeof(_TemporaryType);

    auto __in_in_tmp_rng = oneapi::dpl::__ranges::make_zip_view(
        std::forward<_Range1>(__rng1), std::forward<_Range2>(__rng2),
        oneapi::dpl::__ranges::all_view<_TemporaryType, __par_backend_hetero::access_mode::read_write>(
            __temp_diags.get_buffer()));
    sycl::event __partition_event;

    if (__total_size >= __partition_threshold)
    {
        __partition_event = __parallel_set_balanced_path_partition<_CustomName>(__q, __in_in_tmp_rng, __num_diagonals,
                                                                                __gen_reduce_input);
    }

    // Initial stop pos state
    auto __stop_pos_initial_state = __create_initial_final_and_oob_pos_state<_Bounded>(__set_tag, __rng1, __rng2);
    __transform_scan_storage_holder<_Bounded, _Size, decltype(__stop_pos_initial_state)> __holder(__q);

    __partition_event = __parallel_transform_reduce_then_scan<_Bounded, __bytes_per_work_item_iter, _CustomName>(
        __q, __num_diagonals, std::move(__in_in_tmp_rng), std::forward<_Range3>(__result), __gen_reduce_input,
        _ReduceOp{}, _GenScanInput{_SetOperation{}, __diagonal_spacing, __comp, __proj1, __proj2},
        _ScanInputTransform{}, _WriteOp{__n_out}, oneapi::dpl::unseq_backend::__no_init_value<_Size>{}, __holder,
        /*_Inclusive=*/std::true_type{}, /*__is_unique_pattern=*/std::false_type{}, __stop_pos_initial_state,
        __partition_event);
    __partition_event.wait_and_throw();

    return __get_results(__holder);
}

template <bool _Bounded, typename _SetTag, typename _ExecutionPolicy, typename _Range1, typename _Range2,
          typename _Range3, typename _Compare, typename _Proj1, typename _Proj2>
__set_op_impl_return_t<_Bounded, _Range1, _Range2, _Range3>
__parallel_set_op(oneapi::dpl::__internal::__device_backend_tag, _SetTag __set_tag, _ExecutionPolicy&& __exec,
                  _Range1&& __rng1, _Range2&& __rng2, _Range3&& __result, _Compare __comp, _Proj1 __proj1,
                  _Proj2 __proj2)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

    sycl::queue __q_local = __exec.queue();

    auto __res = __parallel_set_write_a_b_op<_Bounded, _CustomName>(
        __set_tag, __q_local, std::forward<_Range1>(__rng1), std::forward<_Range2>(__rng2),
        std::forward<_Range3>(__result), __comp, __proj1, __proj2);

    // Load stop position in the output range
    const oneapi::dpl::__internal::__difference_t<_Range3> __stop_pos3 = std::get<0>(__res);

    // Load stop positions in the input ranges
    oneapi::dpl::__internal::__difference_t<_Range1> __stop_pos1 = {};
    oneapi::dpl::__internal::__difference_t<_Range2> __stop_pos2 = {};
    if constexpr (_Bounded)
        std::tie(__stop_pos1, __stop_pos2) = std::get<1>(__res).__compute_stop_pos();

    return __create_set_op_impl_result<_Bounded, _Range1, _Range2, _Range3>(__stop_pos1, __stop_pos2, __stop_pos3);
}

//------------------------------------------------------------------------
// find_or tags
//------------------------------------------------------------------------

template <typename _AtomicType>
using __find_or_global_atomic_t = sycl::atomic_ref<_AtomicType, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                   sycl::access::address_space::global_space>;

// Tag for __parallel_find_or to find the first element that satisfies predicate
template <typename _IndexType>
struct __parallel_find_forward_tag
{
// FPGA devices don't support 64-bit atomics
#if _ONEDPL_FPGA_DEVICE
    using _AtomicType = uint32_t;
#else
    using _AtomicType = _IndexType;
#endif

    using _LocalResultsReduceOp = sycl::minimum<_AtomicType>;

    // The template parameter is intended to unify __init_value in tags.
    template <typename _SrcDataSize>
    constexpr static _AtomicType
    __init_value(_SrcDataSize __source_data_size)
    {
        return __source_data_size;
    }

    // As far as we make search from begin to the end of data, we should save the first (minimal) found state
    // in the __save_state_to (local state) / __save_state_to_atomic (global state) methods.

    static void
    __save_state_to_atomic(__find_or_global_atomic_t<_AtomicType>& __atomic, _AtomicType __new_state)
    {
        __atomic.fetch_min(__new_state);
    }

    template <typename _TFoundState>
    static void
    __save_state_to(_TFoundState& __found, _AtomicType __new_state)
    {
        __found = std::min(__found, __new_state);
    }
};

// Tag for __parallel_find_or to find the last element that satisfies predicate
template <typename _IndexType>
struct __parallel_find_backward_tag
{
// FPGA devices don't support 64-bit atomics
#if _ONEDPL_FPGA_DEVICE
    using _AtomicType = int32_t;
#else
    using _AtomicType = _IndexType;
#endif

    using _LocalResultsReduceOp = sycl::maximum<_AtomicType>;

    template <typename _SrcDataSize>
    constexpr static _AtomicType
    __init_value(_SrcDataSize /*__source_data_size*/)
    {
        return _AtomicType{-1};
    }

    // As far as we make search from end to the begin of data, we should save the last (maximal) found state
    // in the __save_state_to (local state) / __save_state_to_atomic (global state) methods.

    static void
    __save_state_to_atomic(__find_or_global_atomic_t<_AtomicType>& __atomic, _AtomicType __new_state)
    {
        __atomic.fetch_max(__new_state);
    }

    template <typename _TFoundState>
    static void
    __save_state_to(_TFoundState& __found, _AtomicType __new_state)
    {
        __found = std::max(__found, __new_state);
    }
};

// Tag for __parallel_find_or for or-semantic
struct __parallel_or_tag
{
    using _AtomicType = int32_t;

    // The template parameter is intended to unify __init_value in tags.
    template <typename _SrcDataSize>
    constexpr static _AtomicType
    __init_value(_SrcDataSize /*__source_data_size*/)
    {
        return 0;
    }

    // Store that a match was found. Its position is not relevant for or semantics
    // in the __save_state_to (local state) / __save_state_to_atomic (global state) methods.
    static constexpr _AtomicType __found_state = 1;

    static void
    __save_state_to_atomic(__find_or_global_atomic_t<_AtomicType>& __atomic, _AtomicType /*__new_state*/)
    {
        __atomic.store(__found_state);
    }

    template <typename _TFoundState>
    static void
    __save_state_to(_TFoundState& __found, _AtomicType /*__new_state*/)
    {
        __found = __found_state;
    }
};

template <typename _RangeType>
constexpr bool
__is_backward_tag(__parallel_find_backward_tag<_RangeType>)
{
    return true;
}

template <typename _TagType>
constexpr bool
__is_backward_tag(_TagType)
{
    return false;
}

//------------------------------------------------------------------------
// early_exit (find_or)
//------------------------------------------------------------------------

// __wide trades a coarser early exit and a larger unrolled body for fewer loads and votes per element.
template <typename _Pred, bool __wide>
struct __early_exit_find_or
{
    _Pred __pred;

    // empirical: consecutive elements one work item scans per iteration, i.e. 8 to 32 bytes per item per
    // iteration across the admitted widths. Battlemage and Ponte Vecchio, 2- and 4-byte types; never swept.
    static constexpr std::size_t __elems_per_iter = __wide ? 4 : 1;
    // Longest batch of iterations scanned between votes, trading early-exit latency against vote count. Not
    // tuned; __batch_growth_delay defers growth, so a batch longer than 1 is first entered near 2^26 elements.
    static constexpr std::size_t __max_iters_per_vote = __wide ? 8 : 1;
    static constexpr std::size_t __batch_growth_factor = 2;
    // The next batch length is adopted only after this many of it have already been scanned, which bounds a
    // batch's overshoot past a match to 1 / this of the iterations already spent. Not tuned.
    static constexpr std::size_t __batch_growth_delay = 32;

    static_assert(__max_iters_per_vote > 0 && (__max_iters_per_vote & (__max_iters_per_vote - 1)) == 0,
                  "the batch length grows by __batch_growth_factor up to __max_iters_per_vote");

    template <typename _NDItemId, typename _LocalFoundState, typename _BrickTag, typename... _Ranges>
    void
    operator()(const _NDItemId __item, const std::size_t __source_data_size, const std::size_t __iters_per_work_item,
               const std::size_t __iteration_data_size, _LocalFoundState& __found_local, _BrickTag __brick_tag,
               _Ranges&&... __rngs) const
    {
        // Return the index of this item in the kernel's execution range
        const auto __global_id = __item.get_global_linear_id();

        constexpr bool __backward = __is_backward_tag(__brick_tag);

        if constexpr (!__wide)
        {
            // Iterations advance in the tag's direction, so an index the shared vote skips cannot match ahead
            // of the index already found. A break here measures worse, so the state check sits in the header.
            bool __something_was_found = false;
            for (std::size_t __i = 0; !__something_was_found && __i < __iters_per_work_item; ++__i)
            {
                std::size_t __local_src_data_idx = __i;
                if constexpr (__backward)
                    __local_src_data_idx = __iters_per_work_item - 1 - __i;

                const std::size_t __src_data_idx_current = __global_id + __local_src_data_idx * __iteration_data_size;
                if (__src_data_idx_current < __source_data_size && __pred(__src_data_idx_current, __rngs...))
                {
                    _BrickTag::__save_state_to(__found_local, __src_data_idx_current);
                    __something_was_found = true;
                }

                // Share found into state between items in our sub-group to early exit if something was found
                //  - the update of __found_local state isn't required here because it updates later on the caller side
                __something_was_found = __dpl_sycl::__any_of_group(__item.get_sub_group(), __something_was_found);
            }
        }
        else
        {
            const std::size_t __iters =
                oneapi::dpl::__internal::__dpl_ceiling_div(__iters_per_work_item, __elems_per_iter);
            const std::size_t __stride = __iteration_data_size * __elems_per_iter;

            // Lowest source index of the __elems_per_iter consecutive elements this item scans on
            // iteration __i, descending for a backward tag.
            auto __iter_base = [=](std::size_t __i) {
                const std::size_t __band = __backward ? __iters - 1 - __i : __i;
                return __global_id * __elems_per_iter + __band * __stride;
            };
            auto __scan = [&](std::size_t __idx) {
                if (__pred(__idx, __rngs...))
                {
                    _BrickTag::__save_state_to(__found_local, __idx);
                    return true;
                }
                return false;
            };
            auto __scan_iter = [&](std::size_t __i) {
                const std::size_t __base = __iter_base(__i);
                bool __found = false;
                _ONEDPL_PRAGMA_UNROLL
                for (std::size_t __j = 0; __j < __elems_per_iter; ++__j)
                    __found |= __scan(__base + (__backward ? __elems_per_iter - 1 - __j : __j));
                return __found;
            };
            auto __scan_iter_guarded = [&](std::size_t __i) {
                const std::size_t __base = __iter_base(__i);
                bool __found = false;
                for (std::size_t __j = 0; __j < __elems_per_iter; ++__j)
                {
                    const std::size_t __idx = __base + (__backward ? __elems_per_iter - 1 - __j : __j);
                    __found |= __idx < __source_data_size && __scan(__idx);
                }
                return __found;
            };

            bool __something_was_found = false;
            std::size_t __iter = 0;

            // Each iteration covers one band of __stride consecutive indices, and bands are visited in the tag's
            // direction, so every index not yet reached lies beyond every index already scanned: exiting on the
            // shared vote, and overshooting within an iteration or a batch, can only skip indices past the match.
            auto __scan_batches = [&](auto __len_c, std::size_t __until) {
                constexpr std::size_t __len = decltype(__len_c)::value;
                const std::size_t __end = std::min<std::size_t>(__until, __iters);
                for (; !__something_was_found && __iter + __len <= __end; __iter += __len)
                {
                    // A batch scans in one direction, so its highest index bounds all of the others and
                    // one check covers the whole batch, leaving the loads unconditional.
                    if (__iter_base(__backward ? __iter : __iter + __len - 1) + __elems_per_iter - 1 <
                        __source_data_size)
                    {
                        _ONEDPL_PRAGMA_UNROLL
                        for (std::size_t __j = 0; __j < __len; ++__j)
                            __something_was_found |= __scan_iter(__iter + __j);
                    }
                    else
                    {
                        for (std::size_t __j = 0; __j < __len; ++__j)
                            __something_was_found |= __scan_iter_guarded(__iter + __j);
                    }

                    __something_was_found = __dpl_sycl::__any_of_group(__item.get_sub_group(), __something_was_found);
                }
            };

            // Grow the batch length once __batch_growth_delay times the next length is behind the item.
            // An item that exits early enough never leaves length 1.
            auto __scan_growing = [&](auto __self, auto __len_c) {
                constexpr std::size_t __len = decltype(__len_c)::value;
                if constexpr (__len < __max_iters_per_vote)
                {
                    __scan_batches(__len_c, __batch_growth_delay * __batch_growth_factor * __len);
                    __self(__self, std::integral_constant<std::size_t, __batch_growth_factor * __len>{});
                }
                else
                    __scan_batches(__len_c, __iters);
            };
            __scan_growing(__scan_growing, std::integral_constant<std::size_t, 1>{});
            // The incomplete final batch.
            __scan_batches(std::integral_constant<std::size_t, 1>{}, __iters);
        }
    }
};

//------------------------------------------------------------------------
// parallel_find_or - sync pattern
//------------------------------------------------------------------------

struct __find_or_nd_range_params
{
    std::size_t __n_groups;
    std::size_t __wgroup_size;
};

// Caps the wide kernel: its register demand can put a device's advertised maximum work-group size out of
// reach. empirical: the power of two below the 768-item limit this kernel reported on an Xe3 device when it
// scanned 4 elements of each of two 8-byte ranges; the gate below admits at most 4-byte elements.
inline constexpr std::size_t __find_or_wgroup_size_cap = 512;

// Where __launch_with_wg_size_fallback stops halving: a work group below one sub-group gains nothing from
// the vote the scan exits on, so there is no point retrying smaller.
inline std::size_t
__find_or_wgroup_size_retry_floor([[maybe_unused]] const sycl::queue& __q)
{
#if _ONEDPL_USE_SUB_GROUPS
    return oneapi::dpl::__internal::__min_sub_group_size(__q);
#else
    return 1;
#endif
}

// Up to this many elements per work item, a single work group scans the whole input.
inline constexpr std::size_t __find_or_one_wg_max_elems_per_item = 32;

// A floor of this is unreachable, which is how a configuration declines the wide scan outright.
inline constexpr std::size_t __find_or_wide_scan_never = std::numeric_limits<std::size_t>::max();

#if _ONEDPL_FPGA_DEVICE || _ONEDPL_FPGA_EMU
// Never scan wide on FPGA: unrolling the predicate costs area. The emulator declines it too.
inline constexpr std::size_t __find_or_wide_scan_min_size = __find_or_wide_scan_never;
#else
// empirical: the smallest input the wide scan paid for on both Battlemage and Ponte Vecchio, 2 and 4 bytes.
// A quarter of this won 13 % on Battlemage and cost 2 % on Ponte Vecchio; below 32768 narrow is forced.
inline constexpr std::size_t __find_or_wide_scan_min_size = _ONEDPL_FIND_OR_WIDE_SCAN_MIN_SIZE;
#endif

// The smallest input a scan reading several elements per index pays for.
// empirical: a quarter of this lost up to 27 % on Battlemage at 4-byte float reading two distinct buffers;
// Ponte Vecchio was mixed there. Callers that read adjacent pairs of one buffer gained, and are also bound.
inline constexpr std::size_t __find_or_wide_scan_multi_elem_min_size = _ONEDPL_FIND_OR_WIDE_SCAN_MULTI_ELEM_MIN_SIZE;

// Narrower elements scan wide only as a presence check over a single range.
// empirical: 4-byte types won above this floor on Battlemage and Ponte Vecchio. Below it, only the presence
// check was measured, and only at 2 bytes.
inline constexpr std::size_t __find_or_wide_scan_min_elem_size = 4;

// The narrowest element that presence check admits: no element narrower than this has been measured.
inline constexpr std::size_t __find_or_wide_scan_or_tag_min_elem_size = 2;

// empirical: above this width the wide scan lost below 256M and won at 256M, the largest size measured, so
// the ceiling forgoes that one point. Battlemage and Ponte Vecchio, 4- and 8-byte types.
inline constexpr std::size_t __find_or_wide_scan_max_elem_size = 4;

// Whether the brick's predicate reads one element of each range at the scanned index -- the loads the wide
// scan makes fewer and wider. A gather, or a loop over a second sequence, gains nothing from being unrolled.
template <typename _Brick>
struct __brick_reads_one_elem_per_range : std::false_type
{
};

// single_match_pred applies its predicate through walk_n, i.e. to element __idx of each range.
template <typename _Pred>
struct __brick_reads_one_elem_per_range<oneapi::dpl::unseq_backend::single_match_pred<_Pred>> : std::true_type
{
};

// A range the standard calls contiguous stores its own value type contiguously. Reachable only in a C++20
// build, where a user's own range reaches the kernel unadapted.
template <typename _Range>
constexpr bool
__find_or_range_is_contiguous_std_range()
{
#if _ONEDPL_CPP20_RANGES_PRESENT
    return std::ranges::contiguous_range<_Range>;
#else
    return false;
#endif
}

// Whether the range loads one contiguous element of its own value type at the scanned index. A view that maps
// the index gathers instead, and one that transforms the element reports a width its loads do not have.
template <typename _Range>
struct __find_or_range_loads_contiguously : std::bool_constant<__find_or_range_is_contiguous_std_range<_Range>()>
{
};

// Whether the iterator addresses its elements at a unit stride. The is_passed_directly extension point does
// not promise that: an iterator may reach the kernel unadapted and still map the index, and then the load is a
// gather. std::contiguous_iterator covers pointers as well.
template <typename _Iterator>
constexpr bool
__find_or_iterator_is_contiguous()
{
#if _ONEDPL_CPP20_CONCEPTS_PRESENT
    return std::contiguous_iterator<_Iterator>;
#else
    return std::is_pointer_v<_Iterator>;
#endif
}

template <typename _Iterator>
struct __find_or_range_loads_contiguously<oneapi::dpl::__ranges::guard_view<_Iterator>>
    : std::bool_constant<__find_or_iterator_is_contiguous<_Iterator>()>
{
};

// An accessor addresses device memory that the scanned index reaches directly.
template <typename _T, sycl::access::mode _AccMode, bool _NoInit, __dpl_sycl::__target _Target,
          sycl::access::placeholder _Placeholder>
struct __find_or_range_loads_contiguously<
    oneapi::dpl::__ranges::all_view<_T, _AccMode, _NoInit, _Target, _Placeholder>> : std::true_type
{
};

// take, drop and reverse change which elements a scan reads, not how wide each read is.
template <typename _R, typename _Size>
struct __find_or_range_loads_contiguously<oneapi::dpl::__ranges::take_view_simple<_R, _Size>>
    : __find_or_range_loads_contiguously<_R>
{
};

template <typename _R, typename _Size>
struct __find_or_range_loads_contiguously<oneapi::dpl::__ranges::drop_view_simple<_R, _Size>>
    : __find_or_range_loads_contiguously<_R>
{
};

template <typename _R>
struct __find_or_range_loads_contiguously<oneapi::dpl::__ranges::reverse_view_simple<_R>>
    : __find_or_range_loads_contiguously<_R>
{
};

template <typename... _Ranges>
struct __find_or_range_loads_contiguously<oneapi::dpl::__ranges::zip_view<_Ranges...>>
    : std::conjunction<__find_or_range_loads_contiguously<_Ranges>...>
{
};

// How many elements the wide scan loads per index from one range, and their widths. A zip range reads one
// element per component; any other range reads its own value type whole, however that type is composed.
template <typename _Range>
struct __find_or_scanned_elems
{
    static constexpr std::size_t __count = 1;
    static constexpr std::size_t __min_size = sizeof(oneapi::dpl::__internal::__value_t<_Range>);
    static constexpr std::size_t __max_size = __min_size;
};

template <typename... _Ranges>
struct __find_or_scanned_elems<oneapi::dpl::__ranges::zip_view<_Ranges...>>
{
    static constexpr std::size_t __count = (__find_or_scanned_elems<_Ranges>::__count + ...);
    static constexpr std::size_t __min_size = std::min({__find_or_scanned_elems<_Ranges>::__min_size...});
    static constexpr std::size_t __max_size = std::max({__find_or_scanned_elems<_Ranges>::__max_size...});
};

template <typename _R, typename _Size>
struct __find_or_scanned_elems<oneapi::dpl::__ranges::take_view_simple<_R, _Size>> : __find_or_scanned_elems<_R>
{
};

template <typename _R, typename _Size>
struct __find_or_scanned_elems<oneapi::dpl::__ranges::drop_view_simple<_R, _Size>> : __find_or_scanned_elems<_R>
{
};

template <typename _R>
struct __find_or_scanned_elems<oneapi::dpl::__ranges::reverse_view_simple<_R>> : __find_or_scanned_elems<_R>
{
};

template <typename... _Ranges>
inline constexpr bool __find_or_reads_one_elem_per_index =
    (__find_or_scanned_elems<std::decay_t<_Ranges>>::__count + ...) == 1;

// Whether the wide scan is worth taking for this brick, tag and these ranges: it needs one element read per
// range at the scanned index, read contiguously, and elements inside the measured width window. Below that
// window only a presence check over a single range qualifies.
template <typename _Brick, typename _BrickTag, typename... _Ranges>
constexpr bool
__find_or_wide_scan_profitable()
{
    constexpr std::size_t __min_elem_size = std::min({__find_or_scanned_elems<std::decay_t<_Ranges>>::__min_size...});
    constexpr std::size_t __max_elem_size = std::max({__find_or_scanned_elems<std::decay_t<_Ranges>>::__max_size...});
    constexpr bool __elems_wide_enough = __min_elem_size >= __find_or_wide_scan_min_elem_size;
    constexpr bool __elems_narrow_enough = __max_elem_size <= __find_or_wide_scan_max_elem_size;
    constexpr bool __elems_above_or_tag_floor = __min_elem_size >= __find_or_wide_scan_or_tag_min_elem_size;
    constexpr bool __or_tag = std::is_same_v<_BrickTag, __parallel_or_tag>;
    constexpr bool __loads_contiguously =
        std::conjunction_v<__find_or_range_loads_contiguously<std::decay_t<_Ranges>>...>;
    return __brick_reads_one_elem_per_range<_Brick>::value && __loads_contiguously && __elems_narrow_enough &&
           (__elems_wide_enough ||
            (__or_tag && __find_or_reads_one_elem_per_index<_Ranges...> && __elems_above_or_tag_floor));
}

// The smallest input the wide scan pays for on these ranges: reading several elements per index needs more of
// them. A caller that passes n - 1 routes narrow at exactly this size.
template <typename... _Ranges>
constexpr std::size_t
__find_or_wide_scan_min_size_for()
{
    return __find_or_reads_one_elem_per_index<_Ranges...>
               ? __find_or_wide_scan_min_size
               : std::max(__find_or_wide_scan_min_size, __find_or_wide_scan_multi_elem_min_size);
}

template <typename Tag>
struct __parallel_find_or_nd_range_tuner
{
    // Tune the amount of work-groups and work-group size
    __find_or_nd_range_params
    operator()(const sycl::queue& __q, const std::size_t __rng_n, const bool __wide_scan) const
    {
        // TODO: find a way to generalize getting of reliable work-group size
        // Limit the work-group size to prevent large sizes on CPUs. Empirically found value.
        // This value exceeds the current practical limit for GPUs, but may need to be re-evaluated in the
        // future.
        const std::size_t __wgroup_size_limit = oneapi::dpl::__internal::__max_work_group_size(__q, (std::size_t)4096);
        // The single work-group path never launches the wide kernel, so the cap below does not apply to it.
        if (__rng_n <= __wgroup_size_limit * __find_or_one_wg_max_elems_per_item)
            return {/*__n_groups=*/1, __wgroup_size_limit};

        // Only the wide scan's kernel carries the register demand the cap exists for. Where it applies, place
        // proportionally more groups per compute unit, to within one group of the resident items an uncapped
        // group would have had.
        const std::size_t __wgroup_size =
            __wide_scan ? std::min(__wgroup_size_limit, __find_or_wgroup_size_cap) : __wgroup_size_limit;
        const std::size_t __groups_per_compute_unit =
            oneapi::dpl::__internal::__dpl_ceiling_div(__wgroup_size_limit, __wgroup_size);
        // Compute the number of groups and limit by the work capacity of the compute units
        const std::size_t __n_groups =
            std::min<std::size_t>(oneapi::dpl::__internal::__dpl_ceiling_div(__rng_n, __wgroup_size),
                                  oneapi::dpl::__internal::__max_compute_units(__q) * __groups_per_compute_unit);

        return {__n_groups, __wgroup_size};
    }
};

// No tuning for FPGA_EMU because we are not going to tune here the performance for FPGA emulation.
#if !_ONEDPL_FPGA_EMU
template <>
struct __parallel_find_or_nd_range_tuner<oneapi::dpl::__internal::__device_backend_tag>
{
    // Tune the amount of work-groups and work-group size
    __find_or_nd_range_params
    operator()(const sycl::queue& __q, const std::size_t __rng_n, const bool __wide_scan) const
    {
        // Call common tuning function to get the work-group size
        auto [__n_groups, __wgroup_size] = __parallel_find_or_nd_range_tuner<int>{}(__q, __rng_n, __wide_scan);

        if (__n_groups > 1)
        {
            auto __iters_per_work_item =
                oneapi::dpl::__internal::__dpl_ceiling_div(__rng_n, __n_groups * __wgroup_size);

            // If our work capacity is not enough to process all data in one iteration, tune the number of
            // work-groups. The wide scan reads several elements per iteration, so one iteration per item is
            // already few enough to be worth growing.
            if (__wide_scan || __iters_per_work_item > 1)
            {
                // Empirically found formula for GPU devices.
                // TODO : need to re-evaluate this formula.
                const float __rng_x = (float)__rng_n / 4096.f;
                const float __desired_iters_per_work_item = std::max(std::sqrt(__rng_x), 1.f);

                if (__iters_per_work_item < __desired_iters_per_work_item)
                {
                    // Multiply work per item by a power of 2 to reach the desired number of iterations.
                    // __dpl_bit_ceil rounds the ratio up to the next power of 2.
                    const std::size_t __k = oneapi::dpl::__internal::__dpl_bit_ceil(
                        (std::size_t)std::ceil(__desired_iters_per_work_item / __iters_per_work_item));
                    // Proportionally reduce the number of work groups.
                    __n_groups = oneapi::dpl::__internal::__dpl_ceiling_div(
                        __rng_n, __wgroup_size * __iters_per_work_item * __k);
                }
            }
        }

        return {__n_groups, __wgroup_size};
    }
};
#endif // !_ONEDPL_FPGA_EMU

template <bool __or_tag_check, typename KernelName>
struct __parallel_find_or_impl_one_wg;

// Base pattern for __parallel_or and __parallel_find. The execution depends on tag type _BrickTag.
template <bool __or_tag_check, typename... KernelName>
struct __parallel_find_or_impl_one_wg<__or_tag_check, __internal::__optional_kernel_name<KernelName...>>
{
    template <typename _BrickTag, typename __FoundStateType, typename _Predicate, typename... _Ranges>
    __FoundStateType
    operator()(sycl::queue& __q, _BrickTag __brick_tag, const std::size_t __rng_n, const std::size_t __wgroup_size,
               const __FoundStateType __init_value, _Predicate __pred, _Ranges&&... __rngs)
    {
        __result_storage<__FoundStateType> __result{__q, 1};

        // Calculate the number of elements to be processed by each work-item.
        const auto __iters_per_work_item = oneapi::dpl::__internal::__dpl_ceiling_div(__rng_n, __wgroup_size);

        // main parallel_for
        __q.submit([&](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __rngs...);
            auto __result_acc = __get_accessor(sycl::write_only, __result, __cgh, __dpl_sycl::__no_init{});

            __cgh.parallel_for<KernelName...>(
                sycl::nd_range</*dim=*/1>(sycl::range</*dim=*/1>(__wgroup_size), sycl::range</*dim=*/1>(__wgroup_size)),
                [=](sycl::nd_item</*dim=*/1> __item) {
                    const std::size_t __local_idx = __item.get_local_id(0);

                    // 1. Set initial value to local found state
                    __FoundStateType __found_local = __init_value;

                    // 2. Find any element that satisfies pred
                    //  - after this call __found_local may still have initial value:
                    //    1) if no element satisfies pred;
                    //    2) early exit from sub-group occurred: in this case the state of __found_local
                    //       will updated in the next group operation (3)
                    __pred(__item, __rng_n, __iters_per_work_item, __wgroup_size, __found_local, __brick_tag,
                           __rngs...);

                    // 3. Reduce over group: find sycl::minimum (for the __parallel_find_forward_tag),
                    // find sycl::maximum (for the __parallel_find_backward_tag)
                    // or update state with __dpl_sycl::__any_of_group (for the __parallel_or_tag)
                    // inside all our group items
                    if constexpr (__or_tag_check)
                        __found_local = __dpl_sycl::__any_of_group(__item.get_group(), __found_local);
                    else
                        __found_local = __dpl_sycl::__reduce_over_group(__item.get_group(), __found_local,
                                                                        typename _BrickTag::_LocalResultsReduceOp{});

                    // Set local found state value to global state
                    if (__local_idx == 0)
                        __result_acc.__data()[0] = __found_local;
                });
        }).wait_and_throw();

        __FoundStateType __found;
        __result.__copy_result(&__found, 1);
        return __found;
    }
};

// The work-group-size fallback unwinds this scope and re-enters it, so an enqueued event can still be
// writing scratch storage that unwinding is about to free.
struct __wait_event_on_unwind
{
    [[maybe_unused]] sycl::event& __event;
#if __cpp_exceptions
    int __exceptions_on_entry = std::uncaught_exceptions();
    ~__wait_event_on_unwind()
    {
        if (std::uncaught_exceptions() > __exceptions_on_entry)
            // wait() is not noexcept.
            try
            {
                __event.wait();
            }
            catch (...)
            {
            }
    }
#endif
};

template <typename KernelName>
struct __find_or_init_scratch;

// Seeds the two scratch elements the multiple work-group kernel combines into. Independent of the scan width,
// so one definition serves both widths and its kernel name does not collide between them.
template <typename... KernelName>
struct __find_or_init_scratch<__internal::__optional_kernel_name<KernelName...>>
{
    template <typename _AtomicType>
    sycl::event
    operator()(sycl::queue& __q, __device_storage<_AtomicType>& __scratch, const _AtomicType __init_value) const
    {
        return __q.submit([&](sycl::handler& __cgh) {
            auto __scratch_acc_w = __get_accessor(sycl::write_only, __scratch, __cgh, __dpl_sycl::__no_init{});

            __cgh.single_task<KernelName...>([__scratch_acc_w, __init_value]() {
                _AtomicType* __scratch_ptr = __scratch_acc_w.__data();
                // The found state the work-groups combine into, then the group counter that elects the writeback.
                __scratch_ptr[0] = __init_value;
                __scratch_ptr[1] = 0;
            });
        });
    }
};

template <bool __or_tag_check, typename KernelNameInit, typename KernelName>
struct __parallel_find_or_impl_multiple_wgs;

// Base pattern for __parallel_or and __parallel_find. The execution depends on tag type _BrickTag.
template <bool __or_tag_check, typename... KernelNameInit, typename... KernelName>
struct __parallel_find_or_impl_multiple_wgs<__or_tag_check, __internal::__optional_kernel_name<KernelNameInit...>,
                                            __internal::__optional_kernel_name<KernelName...>>
{
    template <typename _BrickTag, typename _AtomicType, typename _Predicate, typename... _Ranges>
    _AtomicType
    operator()(sycl::queue& __q, _BrickTag __brick_tag, const std::size_t __rng_n, const std::size_t __n_groups,
               const std::size_t __wgroup_size, const _AtomicType __init_value, _Predicate __pred, _Ranges&&... __rngs)
    {
        // We allocate a single element of result storage and two elements of scratch storage. The device scratch
        // storage is used for the atomic operations in the main __parallel_find_or kernel and then copied to the
        // result host memory (if supported) in the writeback kernel for best performance.
        __result_storage<_AtomicType> __result{__q, 1};
        __device_storage<_AtomicType> __scratch_atomic_storage{__q, 2};

        // Calculate the number of elements to be processed by each work-item.
        const auto __iters_per_work_item =
            oneapi::dpl::__internal::__dpl_ceiling_div(__rng_n, __n_groups * __wgroup_size);

        sycl::event __event_init = __find_or_init_scratch<__internal::__optional_kernel_name<KernelNameInit...>>{}(
            __q, __scratch_atomic_storage, __init_value);
        [[maybe_unused]] __wait_event_on_unwind __init_guard{__event_init};

        // main parallel_for
        __q.submit([&](sycl::handler& __cgh) {
            oneapi::dpl::__ranges::__require_access(__cgh, __rngs...);

            auto __res_acc_w = __get_accessor(sycl::write_only, __result, __cgh, __dpl_sycl::__no_init{});
            auto __scratch_acc_rw = __get_accessor(sycl::read_write, __scratch_atomic_storage, __cgh);

            __cgh.depends_on(__event_init);

            __cgh.parallel_for<KernelName...>(
                sycl::nd_range</*dim=*/1>(sycl::range</*dim=*/1>(__n_groups * __wgroup_size),
                                          sycl::range</*dim=*/1>(__wgroup_size)),
                [=](sycl::nd_item</*dim=*/1> __item) {
                    // Get local index inside the work-group
                    const std::size_t __local_idx = __item.get_local_id(0);

                    // 1. Set initial value to local found state
                    _AtomicType __found_local = __init_value;

                    // 2. Find any element that satisfies pred
                    //  - after this call __found_local may still have initial value:
                    //    1) if no element satisfies pred;
                    //    2) early exit from sub-group occurred: in this case the state of __found_local
                    //       will updated in the next group operation (3)
                    __pred(__item, __rng_n, __iters_per_work_item, __n_groups * __wgroup_size, __found_local,
                           __brick_tag, __rngs...);

                    // 3. Reduce over group: find sycl::minimum (for the __parallel_find_forward_tag),
                    // find sycl::maximum (for the __parallel_find_backward_tag)
                    // or update state with __dpl_sycl::__any_of_group (for the __parallel_or_tag)
                    // inside all our group items
                    if constexpr (__or_tag_check)
                        __found_local = __dpl_sycl::__any_of_group(__item.get_group(), __found_local);
                    else
                        __found_local = __dpl_sycl::__reduce_over_group(__item.get_group(), __found_local,
                                                                        typename _BrickTag::_LocalResultsReduceOp{});

                    if (__local_idx == 0)
                    {
                        _AtomicType* __scratch_ptr = __scratch_acc_rw.__data();

                        // Set local found state value to global atomic if we found something in the current work-group
                        if (__found_local != __init_value)
                        {
                            __find_or_global_atomic_t<_AtomicType> __found(__scratch_ptr[0]);
                            // Update global (for all groups) atomic state with the found index
                            _BrickTag::__save_state_to_atomic(__found, __found_local);
                            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                        }

                        // Copy data back from scratch part to result part when we are in the last work-group.
                        __find_or_global_atomic_t<_AtomicType> __group_counter(__scratch_ptr[1]);
                        const _AtomicType __current_group_count = __group_counter.fetch_add(1) + 1;
                        if (__current_group_count == __n_groups)
                        {
                            // Updates to the found state (__scratch_ptr[0]) by other work-groups happen before
                            // the last work-group loads it. The earlier release fences synchronize with the
                            // acquire fence below through the atomic work-group counter (__group_counter).
                            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                            _AtomicType* __res_ptr = __res_acc_w.__data();
                            *__res_ptr = __scratch_ptr[0];
                        }
                    }
                });
        }).wait_and_throw();

        _AtomicType __found;
        __result.__copy_result(&__found, 1);
        return __found;
    }
};

// A launch can be rejected with errc::nd_range even at the capped work-group size; halve and retry. Each
// submitter derives the work per item from the size it is handed, so a smaller group still covers the whole
// input; re-running the launch is sound only because every find_or brick is read-only.
template <typename _Launch>
auto
__launch_with_wg_size_fallback([[maybe_unused]] const sycl::queue& __q, std::size_t __wgroup_size,
                               _Launch __launch)
{
#if !__cpp_exceptions
    _PRINT_INFO_IN_DEBUG_MODE(__q, __wgroup_size);
    return __launch(__wgroup_size);
#else
    const std::size_t __retry_floor = __find_or_wgroup_size_retry_floor(__q);
    for (;; __wgroup_size /= 2)
    {
        _PRINT_INFO_IN_DEBUG_MODE(__q, __wgroup_size);
        try
        {
            return __launch(__wgroup_size);
        }
        catch (const sycl::exception& __e)
        {
            if (__e.code() != sycl::errc::nd_range || __wgroup_size / 2 < __retry_floor)
                throw;
        }
    }
#endif
}

// Base pattern for __parallel_or and __parallel_find. The execution depends on tag type _BrickTag.
template <typename _ExecutionPolicy, typename _Brick, typename _BrickTag, typename _SizeCalc, typename... _Ranges>
auto
__parallel_find_or(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Brick __f,
                   _BrickTag __brick_tag, _SizeCalc __sz_calc, _Ranges&&... __rngs)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

    sycl::queue __q_local = __exec.queue();

    const auto __rng_n = __sz_calc(__rngs...);

    assert(__rng_n > 0);

    using _AtomicType = typename _BrickTag::_AtomicType;
    const _AtomicType __init_value = _BrickTag::__init_value(__rng_n);

    constexpr bool __or_tag_check = std::is_same_v<_BrickTag, __parallel_or_tag>;

    // Whether the multiple work-group path scans wide here.
    constexpr bool __wide_scan_possible = __find_or_wide_scan_min_size != __find_or_wide_scan_never &&
                                          __find_or_wide_scan_profitable<_Brick, _BrickTag, _Ranges...>();
    constexpr std::size_t __wide_scan_min_size = __find_or_wide_scan_min_size_for<_Ranges...>();
    const bool __wide_scan = __wide_scan_possible && static_cast<std::size_t>(__rng_n) >= __wide_scan_min_size;

    // Evaluate the amount of work-groups and work-group size
    const auto __params = __parallel_find_or_nd_range_tuner<oneapi::dpl::__internal::__device_backend_tag>{}(
        __q_local, __rng_n, __wide_scan);

    // The ranges are passed as lvalues below: the fallback may invoke a launch more than once.
    _AtomicType __result;
    if (__params.__n_groups == 1)
    {
        // We shouldn't have any restrictions for _AtomicType type here
        // because we have a single work-group and we don't need to use atomics for inter-work-group communication.

        const auto __pred = oneapi::dpl::__par_backend_hetero::__early_exit_find_or<_Brick, false>{__f};

        using __find_or_one_wg_kernel_name =
            oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__find_or_kernel_one_wg<_CustomName>>;

        // Single WG implementation
        __result = __launch_with_wg_size_fallback(__q_local, __params.__wgroup_size, [&](std::size_t __wg_size) {
            return __parallel_find_or_impl_one_wg<__or_tag_check, __find_or_one_wg_kernel_name>()(
                __q_local, __brick_tag, __rng_n, __wg_size, __init_value, __pred, __rngs...);
        });
    }
    else
    {
        assert(oneapi::dpl::__internal::__has_device_scope_atomics(__q_local.get_device()) &&
               "This device does not support sycl::memory_scope::device");
        assert("This device does not support 64-bit atomics" &&
               (sizeof(_AtomicType) < 8 || __q_local.get_device().has(sycl::aspect::atomic64)));

        using __find_or_kernel_name_init =
            oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__find_or_kernel_init<_CustomName>>;

        auto __launch = [&](auto __wide_c) {
            using _EarlyExit =
                oneapi::dpl::__par_backend_hetero::__early_exit_find_or<_Brick, decltype(__wide_c)::value>;
            const auto __pred = _EarlyExit{__f};

            // The scan kernel's name carries the scan width: this lambda is instantiated once per width, so
            // each width submits its own closure type and a shared name would be two definitions of one kernel.
            using __find_or_kernel_name = oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<
                __find_or_kernel<_CustomName, std::integral_constant<std::size_t, _EarlyExit::__elems_per_iter>>>;

            return __launch_with_wg_size_fallback(__q_local, __params.__wgroup_size, [&](std::size_t __wg_size) {
                return __parallel_find_or_impl_multiple_wgs<__or_tag_check, __find_or_kernel_name_init,
                                                            __find_or_kernel_name>()(
                    __q_local, __brick_tag, __rng_n, __params.__n_groups, __wg_size, __init_value, __pred, __rngs...);
            });
        };

        // Multiple WG implementation
        if constexpr (__wide_scan_possible)
            __result = __wide_scan ? __launch(std::true_type{}) : __launch(std::false_type{});
        else
            __result = __launch(std::false_type{});
    }

    if constexpr (__or_tag_check)
        return __result != __init_value; //return a bool type
    else
        return __result != __init_value ? decltype(__rng_n)(__result) : __rng_n; //return a decltype(__rng_n)
}

//------------------------------------------------------------------------
// parallel_merge - async pattern
//-----------------------------------------------------------------------

// Partial merge implementation with O(log(k)) per routine complexity.
// Note: the routine assumes that the 2nd sequence goes after the first one, meaning that end_1 == start_2.
//
// The picture below shows how the merge is performed:
//
// input:
//    start_1     part_end_1   end_1  start_2     part_end_2   end_2
//      |_____________|_________|       |_____________|_________|
//      |______p1_____|___p2____|       |_____p3______|___p4____|
//
// Usual merge is performed on p1 and p3, the result is written to the beginning of the buffer.
// p2 and p4 are just copied to the then of the buffer as pictured below:
//
//    start_3
//      |_____________________________ __________________
//      |______sorted p1 and p3_______|____p2___|___p4___|
//
// Only first k elements from sorted p1 and p3 are guaranteed to be less than(or according to __comp) elements
// from p2 and p4. And these k elements are the only ones we care about.
template <typename _Ksize>
struct __partial_merge_kernel
{
    const _Ksize __k;
    template <typename _Idx, typename _Acc1, typename _Size1, typename _Acc2, typename _Size2, typename _Acc3,
              typename _Size3, typename _Compare>
    void
    operator()(_Idx __global_idx, const _Acc1& __in_acc1, _Size1 __start_1, _Size1 __end_1, const _Acc2& __in_acc2,
               _Size2 __start_2, _Size2 __end_2, const _Acc3& __out_acc, _Size3 __out_shift, _Compare __comp) const
    {
        const auto __part_end_1 = sycl::min(__start_1 + __k, __end_1);
        const auto __part_end_2 = sycl::min(__start_2 + __k, __end_2);

        // Handle elements from p1
        if (__global_idx >= __start_1 && __global_idx < __part_end_1)
        {
            const auto __shift =
                /* index inside p1 */ __global_idx - __start_1 +
                /* relative position in p3 */
                oneapi::dpl::__internal::__pstl_lower_bound_idx(__in_acc2, __start_2, __part_end_2, __in_acc1,
                                                                __global_idx, __comp, oneapi::dpl::identity{},
                                                                oneapi::dpl::identity{}) -
                __start_2;
            __out_acc[__out_shift + __shift] = __in_acc1[__global_idx];
        }
        // Handle elements from p2
        else if (__global_idx >= __part_end_1 && __global_idx < __end_1)
        {
            const auto __shift =
                /* index inside p2 */ (__global_idx - __part_end_1) +
                /* size of p1 + size of p3 */ (__part_end_1 - __start_1) + (__part_end_2 - __start_2);
            __out_acc[__out_shift + __shift] = __in_acc1[__global_idx];
        }
        // Handle elements from p3
        else if (__global_idx >= __start_2 && __global_idx < __part_end_2)
        {
            const auto __shift =
                /* index inside p3 */ __global_idx - __start_2 +
                /* relative position in p1 */
                oneapi::dpl::__internal::__pstl_upper_bound_idx(__in_acc1, __start_1, __part_end_1, __in_acc2,
                                                                __global_idx, __comp, oneapi::dpl::identity{},
                                                                oneapi::dpl::identity{}) -
                __start_1;
            __out_acc[__out_shift + __shift] = __in_acc2[__global_idx];
        }
        // Handle elements from p4
        else if (__global_idx >= __part_end_2 && __global_idx < __end_2)
        {
            const auto __shift =
                /* index inside p4 + size of p3 */ __global_idx - __start_2 +
                /* size of p1, p2 */ __end_1 - __start_1;
            __out_acc[__out_shift + __shift] = __in_acc2[__global_idx];
        }
    }
};

// Please see the comment above __parallel_for_small_submitter for optional kernel name explanation
template <typename _GlobalSortName, typename _CopyBackName>
struct __parallel_partial_sort_submitter;

template <typename... _GlobalSortName, typename... _CopyBackName>
struct __parallel_partial_sort_submitter<__internal::__optional_kernel_name<_GlobalSortName...>,
                                         __internal::__optional_kernel_name<_CopyBackName...>>
{
    template <typename _Range, typename _Merge, typename _Compare>
    __future<sycl::event>
    operator()(sycl::queue& __q, _Range&& __rng, _Merge __merge, _Compare __comp) const
    {
        using _Tp = oneapi::dpl::__internal::__value_t<_Range>;
        using _Size = oneapi::dpl::__internal::__difference_t<_Range>;

        _Size __n = oneapi::dpl::__ranges::__size(__rng);
        assert(__n > 1);

        oneapi::dpl::__par_backend_hetero::__buffer<_Tp> __temp_buf(__n);
        auto __temp = __temp_buf.get_buffer();
        _PRINT_INFO_IN_DEBUG_MODE(__q);

        _Size __k = 1;
        bool __data_in_temp = false;
        sycl::event __event1;
        do
        {
            __event1 = __q.submit([&, __data_in_temp, __k](sycl::handler& __cgh) {
                __cgh.depends_on(__event1);
                oneapi::dpl::__ranges::__require_access(__cgh, __rng);
                auto __temp_acc = __temp.template get_access<access_mode::read_write>(__cgh);
                __cgh.parallel_for<_GlobalSortName...>(
                    sycl::range</*dim=*/1>(__n), [=](sycl::item</*dim=*/1> __item) {
                        auto __global_idx = __item.get_linear_id();

                        _Size __start = 2 * __k * (__global_idx / (2 * __k));
                        _Size __end_1 = sycl::min(__start + __k, __n);
                        _Size __end_2 = sycl::min(__start + 2 * __k, __n);

                        if (!__data_in_temp)
                        {
                            __merge(__global_idx, __rng, __start, __end_1, __rng, __end_1, __end_2, __temp_acc, __start,
                                    __comp);
                        }
                        else
                        {
                            __merge(__global_idx, __temp_acc, __start, __end_1, __temp_acc, __end_1, __end_2, __rng,
                                    __start, __comp);
                        }
                    });
            });
            __data_in_temp = !__data_in_temp;
            __k *= 2;
        } while (__k < __n);

        // if results are in temporary buffer then copy back those
        if (__data_in_temp)
        {
            __event1 = __q.submit([&](sycl::handler& __cgh) {
                __cgh.depends_on(__event1);
                oneapi::dpl::__ranges::__require_access(__cgh, __rng);
                auto __temp_acc = __temp.template get_access<access_mode::read>(__cgh);
                // we cannot use __cgh.copy here because of zip_iterator usage
                __cgh.parallel_for<_CopyBackName...>(sycl::range</*dim=*/1>(__n), [=](sycl::item</*dim=*/1> __item) {
                    __rng[__item.get_linear_id()] = __temp_acc[__item];
                });
            });
        }
        // return future and extend lifetime of temporary buffer
        return __future{std::move(__event1)};
    }
};

template <typename... _Name>
class __sort_global_kernel;

template <typename _ExecutionPolicy, typename _Range, typename _Merge, typename _Compare>
__future<sycl::event>
__parallel_partial_sort_impl(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range&& __rng,
                             _Merge __merge, _Compare __comp)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

    using _GlobalSortKernel =
        oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__sort_global_kernel<_CustomName>>;
    using _CopyBackKernel =
        oneapi::dpl::__par_backend_hetero::__internal::__kernel_name_provider<__sort_copy_back_kernel<_CustomName>>;

    sycl::queue __q_local = __exec.queue();

    return __parallel_partial_sort_submitter<_GlobalSortKernel, _CopyBackKernel>()(
        __q_local, std::forward<_Range>(__rng), __merge, __comp);
}

//------------------------------------------------------------------------
// parallel_stable_sort - async pattern
//-----------------------------------------------------------------------

template <typename _T, typename _Compare>
struct __is_radix_sort_usable_for_type
{
    static constexpr bool value =
#if _ONEDPL_USE_RADIX_SORT
        (std::is_integral_v<_T> || oneapi::dpl::__internal::__is_radix_sort_float_v<_T>) &&
        (__internal::__is_comp_ascending<std::decay_t<_Compare>>::value ||
         __internal::__is_comp_descending<std::decay_t<_Compare>>::value);
#else
        false;
#endif // _ONEDPL_USE_RADIX_SORT
};

#if _ONEDPL_USE_RADIX_SORT
template <typename _ExecutionPolicy, typename _Range, typename _Compare, typename _Proj,
          std::enable_if_t<__is_radix_sort_usable_for_type<oneapi::dpl::__internal::__projected_value_t<_Proj, _Range>,
                                                           _Compare>::value, int> = 0>
__future<sycl::event>
__parallel_stable_sort(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range&& __rng,
                       _Compare, _Proj __proj)
{
    return __parallel_radix_sort<__internal::__is_comp_ascending<::std::decay_t<_Compare>>::value>(
        oneapi::dpl::__internal::__device_backend_tag{}, std::forward<_ExecutionPolicy>(__exec),
        std::forward<_Range>(__rng), __proj);
}
#endif // _ONEDPL_USE_RADIX_SORT

template <typename _ExecutionPolicy, typename _Range, typename _Compare, typename _Proj,
          std::enable_if_t<!__is_radix_sort_usable_for_type<oneapi::dpl::__internal::__projected_value_t<_Proj, _Range>,
                                                            _Compare>::value, int> = 0>
auto /*__future<sycl::event, ...>*/
__parallel_stable_sort(oneapi::dpl::__internal::__device_backend_tag __tag, _ExecutionPolicy&& __exec, _Range&& __rng,
                       _Compare __comp, _Proj __proj)
{
    __merge_sort_scratch_holder __holder(__exec.queue());
    sycl::event __e = __parallel_sort_impl(
        __tag, std::forward<_ExecutionPolicy>(__exec), std::forward<_Range>(__rng),
        oneapi::dpl::__internal::__binary_op<_Compare, _Proj, _Proj>{__comp, __proj, __proj}, __holder);
    return __future(std::move(__e), std::move(__holder).__extract());
}

//------------------------------------------------------------------------
// parallel_partial_sort - async pattern
//-----------------------------------------------------------------------

// TODO: check if it makes sense to move these wrappers out of backend to a common place
// TODO: consider changing __partial_merge_kernel to make it compatible with
//       __full_merge_kernel in order to use __parallel_sort_impl routine
template <typename _ExecutionPolicy, typename _Iterator, typename _Compare>
__future<sycl::event>
__parallel_partial_sort(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Iterator __first,
                        _Iterator __mid, _Iterator __last, _Compare __comp)
{
    const auto __mid_idx = __mid - __first;

    auto __keep = oneapi::dpl::__ranges::__get_sycl_range<__par_backend_hetero::access_mode::read_write>();
    auto __buf = __keep(__first, __last);

    return __parallel_partial_sort_impl(oneapi::dpl::__internal::__device_backend_tag{},
                                        std::forward<_ExecutionPolicy>(__exec), __buf.all_view(),
                                        __partial_merge_kernel<decltype(__mid_idx)>{__mid_idx}, __comp);
}

//------------------------------------------------------------------------
// reduce_by_segment - sync pattern
//
// TODO: The non-identity fallback path of reduce-by-segment must currently be implemented synchronously due to the
// inability to create event dependency chains across separate parallel pattern calls. If we ever add support for
// cross parallel pattern dependencies, then we can implement this as an async pattern.
//------------------------------------------------------------------------

template <typename _CustomName, typename _Range1, typename _Range2, typename _Range3, typename _Range4,
          typename _BinaryPredicate, typename _BinaryOperator>
auto /*__future<sycl::event, ...>*/
__parallel_reduce_by_segment_reduce_then_scan(sycl::queue& __q, _Range1&& __keys, _Range2&& __values,
                                              _Range3&& __out_keys, _Range4&& __out_values,
                                              _BinaryPredicate __binary_pred, _BinaryOperator __binary_op)
{
    // Flags new segments and passes input value through a 2-tuple
    using _GenReduceInput = __gen_red_by_seg_reduce_input<_BinaryPredicate>;
    // Operation that computes output indices and output reduction values per segment
    using _ReduceOp = __red_by_seg_op<_BinaryOperator>;
    // Returns 4-component tuple which contains flags, keys, value, and a flag to write output
    using _GenScanInput = __gen_red_by_seg_scan_input<_BinaryPredicate>;
    // Returns the first component from scan input which is scanned over
    using _ScanInputTransform = __get_zeroth_element;
    // Writes current segment's output reduction and the next segment's output key
    using _WriteOp = __write_red_by_seg<_BinaryPredicate>;
    using _KeyType = oneapi::dpl::__internal::__value_t<_Range1>;
    using _ValueType = oneapi::dpl::__internal::__value_t<_Range2>;
    using _ResultType = oneapi::dpl::__internal::tuple<std::size_t, _ValueType>;

    std::size_t __n = oneapi::dpl::__ranges::__size(__keys);
    // __gen_red_by_seg_scan_input requires that __n > 1
    assert(__n > 1);
    __transform_scan_storage_holder_simple<_ResultType> __holder(__q);
    // Each work-item iteration reads one key and one value from the zipped input. The comparison against the previous
    // key is not counted separately, as that key is read by the adjacent index's iteration.
    constexpr std::uint32_t __bytes_per_work_item_iter = sizeof(_KeyType) + sizeof(_ValueType);

    sycl::event __event = __parallel_transform_reduce_then_scan<
        /*_Bounded*/ false, __bytes_per_work_item_iter, _CustomName>(
        __q, __n, oneapi::dpl::__ranges::make_zip_view(std::forward<_Range1>(__keys), std::forward<_Range2>(__values)),
        oneapi::dpl::__ranges::make_zip_view(std::forward<_Range3>(__out_keys), std::forward<_Range4>(__out_values)),
        _GenReduceInput{__binary_pred}, _ReduceOp{__binary_op}, _GenScanInput{__binary_pred, __n},
        _ScanInputTransform{}, _WriteOp{__binary_pred, __n}, oneapi::dpl::unseq_backend::__no_init_value<_ResultType>{},
        __holder, /*Inclusive*/ std::true_type{}, /*_IsUniquePattern=*/std::false_type{});
    return __future(std::move(__event), std::move(__holder).__extract());
}

template <typename _Name>
struct __reduce1_wrapper;

template <typename _Name>
struct __reduce2_wrapper;

template <typename _Name>
struct __assign_key1_wrapper;

template <typename _Name>
struct __assign_key2_wrapper;

namespace __internal
{
template <typename _BinaryPredicate>
struct __parallel_reduce_by_segment_fallback_fn1
{
    _BinaryPredicate __binary_pred;
    std::size_t __wgroup_size;

    template <typename T>
    bool
    operator()(const T& __a) const
    {
        // The size of key range for the (i-1) view is one less, so for the 0th index we do not check the keys
        // for (i-1), but we still need to get its key value as it is the start of a segment
        const auto index = std::get<0>(__a);
        if (index == 0)
            return true;
        return index % __wgroup_size == 0                             // segment size
               || !__binary_pred(std::get<1>(__a), std::get<2>(__a)); // key comparison
    }
};

template <typename _BinaryPredicate>
struct __parallel_reduce_by_segment_fallback_fn2
{
    _BinaryPredicate __binary_pred;

    template <typename T>
    bool
    operator()(const T& __a) const
    {
        // The size of key range for the (i-1) view is one less, so for the 0th index we do not check the keys
        // for (i-1), but we still need to get its key value as it is the start of a segment
        if (std::get<0>(__a) == 0)
            return true;
        return !__binary_pred(std::get<1>(__a), std::get<2>(__a)); // keys comparison
    }
};
} // namespace __internal

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Range3, typename _Range4,
          typename _BinaryPredicate, typename _BinaryOperator>
oneapi::dpl::__internal::__difference_t<_Range3>
__parallel_reduce_by_segment_fallback(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec,
                                      _Range1&& __keys, _Range2&& __values, _Range3&& __out_keys,
                                      _Range4&& __out_values, _BinaryPredicate __binary_pred,
                                      _BinaryOperator __binary_op,
                                      /*__can_use_group_reduce_scan*/ std::false_type)
{
    const auto __n = oneapi::dpl::__ranges::__size(__keys);
    assert(__n > 0);

    using __size_type = decltype(__n);
    using __diff_type = oneapi::dpl::__internal::__difference_t<_Range1>;
    using __key_type = oneapi::dpl::__internal::__value_t<_Range1>;
    using __val_type = oneapi::dpl::__internal::__value_t<_Range2>;

    sycl::queue __q_local = __exec.queue();

    // Round 1: reduce with extra indices added to avoid long segments
    // TODO: At threshold points check if the key is equal to the key at the previous threshold point, indicating a long sequence.
    // Skip a round of copy_if and reduces if there are none.
    auto __idx = oneapi::dpl::__par_backend_hetero::__buffer<__diff_type>(__n).get_buffer();
    auto __tmp_out_keys = oneapi::dpl::__par_backend_hetero::__buffer<__key_type>(__n).get_buffer();
    auto __tmp_out_values = oneapi::dpl::__par_backend_hetero::__buffer<__val_type>(__n).get_buffer();

    // Replicating first element of keys view to be able to compare (i-1)-th and (i)-th key with aligned sequences,
    //  dropping the last key for the i-1 sequence.
    auto __k1 =
        oneapi::dpl::__ranges::take_view_simple(oneapi::dpl::__ranges::replicate_start_view_simple(__keys, 1), __n);

    // view1 elements are a tuple of the element index and pairs of adjacent keys
    // view2 elements are a tuple of the elements where key-index pairs will be written by copy_if
    auto __view1 = oneapi::dpl::__ranges::zip_view(experimental::ranges::views::iota(0, __n), __k1, __keys);
    auto __view2 = oneapi::dpl::__ranges::zip_view(oneapi::dpl::__ranges::views::all_write(__tmp_out_keys),
                                                   oneapi::dpl::__ranges::views::all_write(__idx));

    // use work group size adjusted to shared local memory as the maximum segment size.
    std::size_t __wgroup_size =
        oneapi::dpl::__internal::__slm_adjusted_work_group_size(__q_local, sizeof(__key_type) + sizeof(__val_type));

    // element is copied if it is the 0th element (marks beginning of first segment), is in an index
    // evenly divisible by wg size (ensures segments are not long), or has a key not equal to the
    // adjacent element (marks end of real segments)
    // TODO: replace wgroup size with segment size based on platform specifics.
    auto __intermediate_result_end = oneapi::dpl::__par_backend_hetero::__parallel_copy_if</*_Bounded*/ false>(
        oneapi::dpl::__internal::__device_backend_tag{},
        oneapi::dpl::__par_backend_hetero::make_wrapped_policy<__assign_key1_wrapper>(__exec),
        __view1, __view2, __n, __view2.size(),
        __internal::__parallel_reduce_by_segment_fallback_fn1<_BinaryPredicate>{__binary_pred, __wgroup_size},
        unseq_backend::__brick_assign_key_position{})[0];

    //reduce by segment
    oneapi::dpl::__par_backend_hetero::__parallel_for(
        oneapi::dpl::__internal::__device_backend_tag{},
        oneapi::dpl::__par_backend_hetero::make_wrapped_policy<__reduce1_wrapper>(__exec),
        unseq_backend::__brick_reduce_idx<_BinaryOperator, decltype(__n)>(__binary_op, __n), __intermediate_result_end,
        oneapi::dpl::__ranges::take_view_simple(oneapi::dpl::__ranges::views::all_read(__idx),
                                                __intermediate_result_end),
        std::forward<_Range2>(__values), oneapi::dpl::__ranges::views::all_write(__tmp_out_values))
        .wait();

    // Round 2: final reduction to get result for each segment of equal adjacent keys
    // create views over adjacent keys
    oneapi::dpl::__ranges::all_view<__key_type, __par_backend_hetero::access_mode::read_write> __new_keys(
        __tmp_out_keys);

    // Replicating first element of key views to be able to compare (i-1)-th and (i)-th key,
    //  dropping the last key for the i-1 sequence.  Only taking the appropriate number of keys to start with here.
    auto __clipped_new_keys = oneapi::dpl::__ranges::take_view_simple(__new_keys, __intermediate_result_end);

    auto __k3 = oneapi::dpl::__ranges::take_view_simple(
        oneapi::dpl::__ranges::replicate_start_view_simple(__clipped_new_keys, 1), __intermediate_result_end);

    // view3 elements are a tuple of the element index and pairs of adjacent keys
    // view4 elements are a tuple of the elements where key-index pairs will be written by copy_if
    auto __view3 = oneapi::dpl::__ranges::zip_view(experimental::ranges::views::iota(0, __intermediate_result_end),
                                                   __k3, __clipped_new_keys);
    auto __view4 = oneapi::dpl::__ranges::zip_view(oneapi::dpl::__ranges::views::all_write(__out_keys),
                                                   oneapi::dpl::__ranges::views::all_write(__idx));

    // element is copied if it is the 0th element (marks beginning of first segment), or has a key not equal to
    // the adjacent element (end of a segment). Artificial segments based on wg size are not created.
    auto __result_end = oneapi::dpl::__par_backend_hetero::__parallel_copy_if</*_Bounded*/ false>(
        oneapi::dpl::__internal::__device_backend_tag{},
        oneapi::dpl::__par_backend_hetero::make_wrapped_policy<__assign_key2_wrapper>(__exec), __view3, __view4,
        __size_type(__view3.size()), __size_type(__view4.size()),
        __internal::__parallel_reduce_by_segment_fallback_fn2<_BinaryPredicate>{__binary_pred},
        unseq_backend::__brick_assign_key_position{})[0];

    //reduce by segment
    oneapi::dpl::__par_backend_hetero::__parallel_for(
        oneapi::dpl::__internal::__device_backend_tag{},
        oneapi::dpl::__par_backend_hetero::make_wrapped_policy<__reduce2_wrapper>(
            std::forward<_ExecutionPolicy>(__exec)),
        unseq_backend::__brick_reduce_idx<_BinaryOperator, decltype(__intermediate_result_end)>(
            __binary_op, __intermediate_result_end),
        __result_end,
        oneapi::dpl::__ranges::take_view_simple(oneapi::dpl::__ranges::views::all_read(__idx), __result_end),
        oneapi::dpl::__ranges::views::all_read(__tmp_out_values), std::forward<_Range4>(__out_values))
        .__checked_deferrable_wait();
    return __result_end;
}

template <typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Range3, typename _Range4,
          typename _BinaryPredicate, typename _BinaryOperator>
oneapi::dpl::__internal::__difference_t<_Range3>
__parallel_reduce_by_segment(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range1&& __keys,
                             _Range2&& __values, _Range3&& __out_keys, _Range4&& __out_values,
                             _BinaryPredicate __binary_pred, _BinaryOperator __binary_op)
{
    // The algorithm reduces values in __values where the
    // associated keys for the values are equal to the adjacent key.
    //
    // Example: __keys       = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 }
    //          __values     = { 1, 2, 3, 4, 1, 1, 3, 3, 1, 1, 3, 3, 0 }
    //
    //          __out_keys   = { 1, 2, 3, 4, 1, 3, 1, 3, 0 }
    //          __out_values = { 1, 2, 3, 4, 2, 6, 2, 6, 0 }

    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

    sycl::queue __q_local = __exec.queue();

    // Prior to icpx 2025.0, the reduce-then-scan path performs poorly and should be avoided.
#if !defined(__INTEL_LLVM_COMPILER) || __INTEL_LLVM_COMPILER >= 20250000
    auto __res = oneapi::dpl::__par_backend_hetero::__parallel_reduce_by_segment_reduce_then_scan<_CustomName>(
        __q_local, std::forward<_Range1>(__keys), std::forward<_Range2>(__values), std::forward<_Range3>(__out_keys),
        std::forward<_Range4>(__out_values), __binary_pred, __binary_op);
    // Because our init type ends up being tuple<std::size_t, ValType>, return the first component which is
    // the write index. Add 1 to return the past-the-end iterator pair of segmented reduction.
    return std::get<0>(__res.get()) + 1;
#else
    using __val_type = oneapi::dpl::__internal::__value_t<_Range2>;

    return __parallel_reduce_by_segment_fallback(
        oneapi::dpl::__internal::__device_backend_tag{}, std::forward<_ExecutionPolicy>(__exec),
        std::forward<_Range1>(__keys), std::forward<_Range2>(__values), std::forward<_Range3>(__out_keys),
        std::forward<_Range4>(__out_values), __binary_pred, __binary_op,
        oneapi::dpl::unseq_backend::__can_use_group_reduce_scan<_BinaryOperator, __val_type>{});
#endif
}

//------------------------------------------------------------------------
// parallel_scan_by_segment - sync pattern
//------------------------------------------------------------------------
template <typename _CustomName, bool __is_inclusive, typename _Range1, typename _Range2, typename _Range3,
          typename _BinaryPredicate, typename _BinaryOperator, typename _InitType>
auto /*__future<sycl::event, ...>*/
__parallel_scan_by_segment_reduce_then_scan(sycl::queue& __q, _Range1&& __keys, _Range2&& __values,
                                            _Range3&& __out_values, _BinaryPredicate __binary_pred,
                                            _BinaryOperator __binary_op, [[maybe_unused]] _InitType __init)
{
    using _GenReduceInput = __gen_scan_by_seg_reduce_input<_BinaryPredicate>;
    using _ReduceOp = __scan_by_seg_op<_BinaryOperator>;
    using _GenScanInput = __gen_scan_by_seg_scan_input<_BinaryPredicate>;
    using _ScanInputTransform = __get_zeroth_element;
    using _KeyType = oneapi::dpl::__internal::__value_t<_Range1>;
    using _ValueType = oneapi::dpl::__internal::__value_t<_Range2>;
    const std::size_t __n = oneapi::dpl::__ranges::__size(__keys);
    // TODO: A bool type may be used here for a smaller footprint in registers / temp storage but results in IGC crashes
    // during JIT time. The same occurs for uint8_t and uint16_t. uint32_t is used as a workaround until the underlying
    // issue is resolved.
    using _FlagType = std::uint32_t;
    using _PackedFlagValueType = oneapi::dpl::__internal::tuple<_FlagType, _ValueType>;
    // The init value is manually applied through the write functor in exclusive-scan-by-segment and we always pass
    // __no_init_value to the transform scan call. This is because init handling must occur on a per-segment basis
    // and functions differently than the typical scan init which is only applied once in a single location.
    oneapi::dpl::unseq_backend::__no_init_value<_PackedFlagValueType> __placeholder_no_init{};
    using _WriteOp = __write_scan_by_seg<__is_inclusive, _InitType, _BinaryOperator>;

    // Each work-item iteration reads one key and one value from the zipped input.
    constexpr std::uint32_t __bytes_per_work_item_iter = sizeof(_KeyType) + sizeof(_ValueType);
    __transform_scan_storage_holder_simple<_PackedFlagValueType> __holder(__q);

    sycl::event __event = __parallel_transform_reduce_then_scan<
        /*_Bounded*/ false, __bytes_per_work_item_iter, _CustomName>(
        __q, __n, oneapi::dpl::__ranges::make_zip_view(std::forward<_Range1>(__keys), std::forward<_Range2>(__values)),
        std::forward<_Range3>(__out_values), _GenReduceInput{__binary_pred}, _ReduceOp{__binary_op}, _GenScanInput{},
        _ScanInputTransform{}, _WriteOp{__init, __binary_op}, __placeholder_no_init, __holder,
        /*Inclusive*/ std::bool_constant<__is_inclusive>{}, /*_IsUniquePattern=*/std::false_type{});
    return __future(std::move(__event), std::move(__holder).__extract());
}

template <bool __is_inclusive, typename _ExecutionPolicy, typename _Range1, typename _Range2, typename _Range3,
          typename _BinaryPredicate, typename _BinaryOperator, typename _InitType>
void
__parallel_scan_by_segment(oneapi::dpl::__internal::__device_backend_tag, _ExecutionPolicy&& __exec, _Range1&& __keys,
                           _Range2&& __values, _Range3&& __out_values, _BinaryPredicate __binary_pred,
                           _BinaryOperator __binary_op, _InitType __init)
{
    using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;
    assert(oneapi::dpl::__ranges::__size(__keys) > 0);

    sycl::queue __q_local = __exec.queue();
    __parallel_scan_by_segment_reduce_then_scan<_CustomName, __is_inclusive>(
        __q_local, std::forward<_Range1>(__keys), std::forward<_Range2>(__values), std::forward<_Range3>(__out_values),
        __binary_pred, __binary_op, __init)
        .wait();
}

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_H
