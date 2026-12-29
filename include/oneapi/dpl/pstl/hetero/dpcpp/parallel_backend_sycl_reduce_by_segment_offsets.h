// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H

#include <cassert> // assert

#include "parallel_backend_sycl_reduce_by_segment_common.h"

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

// Each work-item reduces one short segment or updates the maximum long segment length.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1;

    _Size __input_size = {};
    _Size __short_segment_max = {};
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Offsets, typename _Result, typename _Input,
              typename _LongestLengthView>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const _Offsets __offsets, const _Result __result,
               const _Input __input, const _LongestLengthView __longest_length_view) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;
        using oneapi::dpl::__internal::__serial_accumulate;
        using _LongestLength = oneapi::dpl::__internal::__value_t<_LongestLengthView>;
        using __atomic_ref_t = sycl::atomic_ref<_LongestLength, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__idx], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__idx + 1], __input_size);

        // Reversed offsets give a negative length, so the serial reduction returns init.
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");
        const _Size __length = __end - __begin;
        if (__length > __short_segment_max)
        {
            __atomic_ref_t __ref(__longest_length_view[0]);

            __ref.fetch_max(
                __clamp_to_size_and_cast<_LongestLength>(__length, std::numeric_limits<_LongestLength>::max()));
        }
        else
        {
            __result[__idx] = __serial_accumulate<_Acc>(__input, __begin, __end, __init, __binary_op);
        }
    }
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_sub_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                              __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation,
                                              _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the sub-group per segment path takes arithmetic accumulators only");

    _Acc __init;
    mutable _BinaryOperation __binary_op;

    // Returns false if any segment exceeded the cap and was skipped.
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size, const _Size __num_segments,
               const std::size_t __longest_length) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // Plan for the largest sub-group size. Any extra sub-groups at run time remain idle.
        const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
        const std::uint32_t __segments_per_work_group = __work_group_size / __max_sub_group_size;
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__num_segments), __segments_per_work_group);
        const sycl::nd_range<1> __range(sycl::range<1>(__num_work_groups * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, __input_size, __longest_length, __length_cap,
                  [&](sycl::handler& __cgh, auto __raise_flag) {
                      oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                      return [=, *this](sycl::nd_item<1> __item)
                                 [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                     __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                      __input_size, __num_segments, __raise_flag);
                                 };
                  });
    }

  private:
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _LengthGuard>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __segments_per_work_group,
                     const _InRange __input, const _OffsetRange __offsets, const _OutRange __result,
                     const _Size __input_size, const _Size __num_segments, const _LengthGuard __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::size_t __segment = __item.get_group(0) * std::size_t(__segments_per_work_group) + __sg_id;

        // All lanes return together. There is no work-group barrier.
        if (__sg_id >= __segments_per_work_group || __segment >= std::size_t(__num_segments))
            return;

        const _Size __begin = __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size);
        const _Size __end = __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size);
        if (__begin >= __end)
        {
            if (__lane == 0)
                __result[__segment] = __init;
            return;
        }

        if (__raise_flag.__exceeded_by(__end - __begin))
        {
            if (__lane == 0)
                __raise_flag();
            return;
        }

        // Inactive lanes load the first element to stay in bounds but do not contribute to the reduction.
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __load_index = __lane < __length ? __lane : 0;
        _Acc __acc = __reduce_init_lane(__lane, __init, __input[__begin + __load_index], __binary_op);
        __acc = __fold_reduce_active_lanes(
            __sg, __sg_size, __acc, __length, std::min(__length, __sg_size),
            [&](const std::uint32_t __i) -> decltype(auto) { return __input[__begin + __i]; }, __binary_op);

        if (__lane == 0)
            __result[__segment] = __acc;
    }
};

// For many short segments, one segment per lane avoids both a serial walk through each flat piece
// and idle lanes in a sub-group per segment. The sub-group handles longer segments collectively.
class __segmented_reduce_lane_tuning
{
  private:
    static constexpr std::uint32_t __max_lane_length = 32;

  public:
    template <typename _Size>
    static bool
    __is_short_enough_for_lane(const _Size __length)
    {
        return __length <= _Size(__max_lane_length);
    }

    static bool
    __applies(const std::size_t __input_size, const std::size_t __num_segments)
    {
        // __input_size < __max_average_length * __num_segments, without overflow
        return __num_segments >= __min_segments && __input_size / __max_average_length < __num_segments;
    }

    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __segmented_reduce_sub_group_tuning::__max_segment_length(__input_size);
    }

  protected:
    // The flat path loads input more efficiently at larger average lengths.
    static constexpr std::size_t __max_average_length = 8;
    // Too few segments leave most of the device idle.
    static constexpr std::size_t __min_segments = 8192;
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_lane_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_lane_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                         __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation, _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the lane per segment path takes arithmetic accumulators only");

    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size,
               const _Size __num_segments) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__num_segments), __work_group_size);
        const sycl::nd_range<1> __range(sycl::range<1>(__num_work_groups * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, __input_size, std::size_t(__input_size), __length_cap,
                  [&](sycl::handler& __cgh, auto __raise_flag) {
                      oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                      return [=, *this](sycl::nd_item<1> __item)
                                 [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                                     __reduce_segments(__item, __input, __offsets, __result, __input_size,
                                                       __num_segments, __raise_flag);
                                 };
                  });
    }

  private:
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _LengthGuard>
    void
    __reduce_segments(const sycl::nd_item<1> __item, const _InRange __input, const _OffsetRange __offsets,
                      const _OutRange __result, const _Size __input_size, const _Size __num_segments,
                      const _LengthGuard __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::size_t __segment = __item.get_global_linear_id();

        // Treat missing segments as empty so every lane participates in sub-group operations.
        const bool __has_segment = __segment < std::size_t(__num_segments);
        const _Size __begin = __has_segment ? __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size) : 0;
        const _Size __end = __has_segment ? __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size) : 0;
        const _Size __length = std::max(_Size(0), __end - __begin);
        const bool __is_long = !_Tuning::__is_short_enough_for_lane(__length);

        if (__has_segment && !__is_long)
        {
            if (__length > 0)
                __result[__segment] = __fold_strided(
                    __reduce_pair<_Acc>(__init, __input[__begin], __binary_op), 1, std::uint32_t(__length), 1,
                    [&](const std::uint32_t __i) -> decltype(auto) { return __input[__begin + __i]; }, __binary_op);
            else
                __result[__segment] = __init;
        }

        // All lanes process the same pending segment, starting with the lowest lane ID.
        bool __pending = __is_long;
        while (true)
        {
            const std::uint32_t __owner =
                __dpl_sycl::__reduce_over_group(__sg, __pending ? __lane : __sg_size, sycl::minimum<std::uint32_t>());
            if (__owner == __sg_size)
                break;
            if (__lane == __owner)
                __pending = false;

            const _Size __owner_begin = __dpl_sycl::__select_from_group(__sg, __begin, __owner);
            const _Size __owner_length = __dpl_sycl::__select_from_group(__sg, __length, __owner);
            const std::size_t __owner_segment = __dpl_sycl::__select_from_group(__sg, __segment, __owner);

            if (__raise_flag.__exceeded_by(__owner_length))
            {
                if (__lane == 0)
                    __raise_flag();
                continue;
            }

            // A segment beyond the lane limit may still be shorter than the actual sub-group.
            const std::uint32_t __owner_length_32 = std::uint32_t(__owner_length);
            const std::uint32_t __load_index = __lane < __owner_length_32 ? __lane : 0;
            _Acc __acc = __reduce_init_lane(__lane, __init, __input[__owner_begin + __load_index], __binary_op);
            __acc = __fold_reduce_active_lanes(
                __sg, __sg_size, __acc, __owner_length_32, std::min(__owner_length_32, __sg_size),
                [&](const std::uint32_t __i) -> decltype(auto) { return __input[__owner_begin + __i]; }, __binary_op);

            if (__lane == 0)
                __result[__owner_segment] = __acc;
        }
    }
};

template <typename... _Name>
class __segmented_reduce_flat_kernel;
template <typename... _Name>
class __segmented_reduce_flat_tail_kernel;
template <typename... _Name>
class __segmented_reduce_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_work_group_capped_kernel;
template <typename... _Name>
class __segmented_reduce_sub_group_kernel;
template <typename... _Name>
class __segmented_reduce_sub_group_capped_kernel;
template <typename... _Name>
class __segmented_reduce_lane_kernel;
template <typename... _Name>
class __segmented_reduce_lane_capped_kernel;
template <typename _Name>
class __segmented_reduce_init_wrapper;

// Each adjacent pair of offsets defines one segment and one output.
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _FlatTuning = __segmented_reduce_flat_tuning,
          typename _WorkGroupTuning = __segmented_reduce_work_group_tuning,
          typename _SubGroupTuning = __segmented_reduce_sub_group_tuning,
          typename _LaneTuning = __segmented_reduce_lane_tuning>
struct __parallel_reduce_by_segment_offsets
{
    using __chunk_path = __segmented_reduce_chunk_path<_Acc, _ChunkTuning>;

    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    void
    operator()(_BackendTag, _ExecutionPolicy&& __exec, _InRange&& __input, _OffsetRange&& __offsets,
               _OutRange&& __result, const _Size __input_size, const _Size __num_segments, const _Acc __init,
               _BinaryOperation __binary_op) const
    {
        // Segment lengths and index steps may go negative before they are clamped
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");

        // The caller handles empty ranges, so both sizes are positive.
        assert(__num_segments > 0 && __input_size > 0);

        sycl::queue __q = __exec.queue();
        const sycl::device __device = __q.get_device();
        const bool __is_gpu = __device.is_gpu();

        if (__try_reduce_on_gpu(__exec, __q, __is_gpu, __input, __offsets, __result, __input_size, __num_segments,
                                __init, __binary_op))
            return;

        if (__try_reduce_without_atomics(_BackendTag{}, __exec, __q, __device, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, __init, __binary_op))
            return;

        __reduce_short_and_long_segments(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, __init, __binary_op);
    }

  private:
    // GPU paths require compatible arithmetic types and at least one supported sub-group size.
    template <typename _ExecutionPolicy, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                        const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if constexpr (__can_use_segmented_reduce_gpu_v<_Acc, oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>,
                                                       _BinaryOperation>)
        {
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
            if (__max_sub_group_size != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // Prefer 32-bit indices to avoid emulated 64-bit arithmetic. Leave room for sums of two sizes.
                using _Index32 = std::int32_t;
                if constexpr (sizeof(_Size) > sizeof(_Index32))
                {
                    constexpr _Size __index32_max = std::numeric_limits<_Index32>::max() / 2;
                    if (__input_size <= __index32_max && __num_segments <= __index32_max)
                    {
                        __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result,
                                                     _Index32(__input_size), _Index32(__num_segments), __init,
                                                     __binary_op);
                        return true;
                    }
                }

                __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __offsets, __result, __input_size,
                                             __num_segments, __init, __binary_op);
                return true;
            }
        }

        return false;
    }

    // Initialize all outputs first because empty segments produce no chunks.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static bool
    __try_reduce_without_atomics(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q,
                                 const sycl::device& __device, const bool __is_gpu, _InRange& __input,
                                 _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                                 const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if (oneapi::dpl::__internal::__has_device_scope_atomics(__device))
            return false;

        // Without an atomic maximum, use the chunk path even for short segments.
        __parallel_reduce_by_segment_offsets_fill(_BackendTag{},
                                                  make_wrapped_policy<__segmented_reduce_init_wrapper>(__exec),
                                                  __result, std::size_t(__num_segments), __init);
        __chunk_path::__reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result,
                                         __input_size, __num_segments, _Size{0}, __input_size, __num_segments, __init,
                                         __binary_op);

        return true;
    }

    // Reduce short segments per work-item; split longer segments into chunks and combine their partial results.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static void
    __reduce_short_and_long_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, const bool __is_gpu,
                                     _InRange& __input, _OffsetRange& __offsets, _OutRange& __result,
                                     const _Size __input_size, const _Size __num_segments, const _Acc& __init,
                                     _BinaryOperation __binary_op)
    {
        const _Size __short_segment_max = _ChunkTuning::__short_segment_max(__is_gpu);
        const _Size __longest_length =
            __reduce_short_segments(_BackendTag{}, __exec, __q, __input, __offsets, __result, __input_size,
                                    __num_segments, __short_segment_max, __init, __binary_op);
        // At most __input_size / __short_segment_max segments are longer than __short_segment_max
        if (__longest_length > 0)
            __chunk_path::__reduce_in_chunks(_BackendTag{}, __exec, __q, __is_gpu, __input, __offsets, __result,
                                             __input_size, __num_segments, __short_segment_max, __longest_length,
                                             __input_size / __short_segment_max, __init, __binary_op);
    }

    // Try one lane, sub-group or work-group per segment. The flat path instead partitions the input by position.
    template <typename _CustomName, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Index,
              typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OffsetRange& __offsets, _OutRange& __result, const _Index __input_size,
                    const _Index __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        // If any segment exceeds the selected path's cap, rerun the entire reduction on the flat path.
        if (_LaneTuning::__applies(__input_size, __num_segments))
        {
            using _LaneKernel = __internal::__kernel_name_provider<__segmented_reduce_lane_kernel<_CustomName, _Index>>;
            using _LaneCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_lane_capped_kernel<_CustomName, _Index>>;

            if (__segmented_reduce_lane_submitter<_Acc, _LaneKernel, _LaneCappedKernel, _BinaryOperation, _LaneTuning>{
                    __init, __binary_op}(__q, __sub_group_sizes, __input, __offsets, __result, __input_size,
                                         __num_segments))
                return;
        }
        else if (_SubGroupTuning::__applies(__input_size, __num_segments))
        {
            using _SubGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_kernel<_CustomName, _Index>>;
            using _SubGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_sub_group_capped_kernel<_CustomName, _Index>>;

            if (__segmented_reduce_sub_group_submitter<_Acc, _SubGroupKernel, _SubGroupCappedKernel, _BinaryOperation,
                                                       _SubGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments,
                    std::size_t(__input_size)))
                return;
        }
        else if (_WorkGroupTuning::__applies(__q, __input_size, __num_segments))
        {
            using _WorkGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_kernel<_CustomName, _Index>>;
            using _WorkGroupCappedKernel =
                __internal::__kernel_name_provider<__segmented_reduce_work_group_capped_kernel<_CustomName, _Index>>;

            if (__segmented_reduce_work_group_submitter<_Acc, _WorkGroupKernel, _WorkGroupCappedKernel,
                                                        _BinaryOperation, _WorkGroupTuning>{__init, __binary_op}(
                    __q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments,
                    std::size_t(__input_size)))
                return;
        }

        using _FlatKernel = __internal::__kernel_name_provider<__segmented_reduce_flat_kernel<_CustomName, _Index>>;
        using _FlatTailKernel =
            __internal::__kernel_name_provider<__segmented_reduce_flat_tail_kernel<_CustomName, _Index>>;

        __segmented_reduce_flat_submitter<_Acc, _FlatKernel, _FlatTailKernel, _BinaryOperation, _FlatTuning>{
            __init, __binary_op}(__q, __sub_group_sizes, __input, __offsets, __result, __input_size, __num_segments);
    }

    // Reduce short segments and return the maximum remaining length, or zero if none remain.
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static _Size
    __reduce_short_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, _InRange& __input,
                            _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                            const _Size __num_segments, const _Size __short_segment_max, const _Acc& __init,
                            _BinaryOperation __binary_op)
    {
        // Saturating the atomic maximum at 32 bits is sufficient because the chunk size is capped.
        __single_value_storage<std::uint32_t, /*_ByAtomics*/ true> __longest_length_storage(__q);
        __parallel_for(_BackendTag{}, __exec, __longest_length_storage.__zero_done,
                       __segmented_reduce_short_brick<_Acc, _Size, _BinaryOperation>{__input_size, __short_segment_max,
                                                                                     __init, __binary_op},
                       __num_segments, __offsets, __result, __input, __longest_length_storage.__all_view())
            .event()
            .wait_and_throw();

        return __longest_length_storage.__load();
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_OFFSETS_H
