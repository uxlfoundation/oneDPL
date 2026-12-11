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

// reduce_by_segment with segments defined by offsets

// A work-item per short segment; a long one only reports its length (atomic max, capped to 32 bits)
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1; // one segment or chunk per work-item, in a loop of its length

    _Size __input_size = {};
    _Size __short_segment_max = {}; // longest short segment length
    _Acc __init;                    // init converted to _Acc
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

        // A reversed segment has a negative length: short, its reduce gives the init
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

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap and left unreduced: the flat path then reduces all of them.
    // __longest_length bounds the segment lengths: the input size if the caller does not know it
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size>
    bool
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OffsetRange&& __offsets, _OutRange&& __result, const _Size __input_size, const _Size __num_segments,
               const std::size_t __longest_length) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // A work-group takes as many segments as it has sub-groups of the largest supported size; with smaller
        // sub-groups it has more of them, and the surplus ones idle
        const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
        const std::uint32_t __segments_per_work_group = __work_group_size / __max_sub_group_size;
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__num_segments), __segments_per_work_group);
        const sycl::nd_range<1> __range(sycl::range<1>(__num_work_groups * __work_group_size),
                                        sycl::range<1>(__work_group_size));
        const std::size_t __length_cap = _Tuning::__max_segment_length(__input_size);
        // The cap of the capped kernel, which runs only for a cap below the input size
        const _Size __length_cap_size = _Size(std::min<std::size_t>(__length_cap, __input_size));

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, __longest_length, __length_cap, [&](sycl::handler& __cgh, auto __flag_acc) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                return [=, *this](sycl::nd_item<1> __item)
                           [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                               if constexpr (std::is_null_pointer_v<decltype(__flag_acc)>)
                                   __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                    __input_size, __num_segments, __input_size, [] {});
                               else
                                   __reduce_segment(__item, __segments_per_work_group, __input, __offsets, __result,
                                                    __input_size, __num_segments, __length_cap_size,
                                                    [&] { __flag_acc.__data()[0] = true; });
                           };
            });
    }

  private:
    // Reduces the segment of this sub-group; if it is longer than __length_cap, only lane 0 calls __raise_flag.
    // Sub-groups beyond the segments of their work-group idle
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _RaiseFlag>
    void
    __reduce_segment(const sycl::nd_item<1> __item, const std::uint32_t __segments_per_work_group,
                     const _InRange __input, const _OffsetRange __offsets, const _OutRange __result,
                     const _Size __input_size, const _Size __num_segments, const _Size __length_cap,
                     const _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::uint32_t __sg_id = __sg.get_group_linear_id();
        const std::size_t __segment = __item.get_group(0) * std::size_t(__segments_per_work_group) + __sg_id;

        // Uniform across the sub-group, which does not synchronize with the others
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

        // Left to the flat path
        if (__end - __begin > __length_cap)
        {
            if (__lane == 0)
                __raise_flag();
            return;
        }

        // Lane 0 starts from op(init, first element); lanes past the length load the first element to stay in bounds,
        // and the active lane count excludes them below
        const std::uint32_t __length = __end - __begin;
        const std::uint32_t __load_index = __lane < __length ? __lane : 0;
        _Acc __acc = __lane == 0 ? __reduce_pair<_Acc>(__init, __input[__begin], __binary_op)
                                 : _Acc(__input[__begin + __load_index]);
        __acc = __fold_strided(
            __acc, __lane + __sg_size, __length, __sg_size,
            [&](const std::uint32_t __i) -> decltype(auto) { return __input[__begin + __i]; }, __binary_op);
        __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, std::min(__length, __sg_size), __binary_op);

        if (__lane == 0)
            __result[__segment] = __acc;
    }
};

// The lane per segment path of a GPU, for segments short on average: the flat path walks the segments of a piece one
// after another, and the sub-group per segment path leaves most lanes idle. A work-item reduces a segment of up to
// __max_lane_length elements, its sub-group then the longer segments of its lanes one after another
struct __segmented_reduce_lane_tuning
{
    // Longer on average, the flat path loads the input more efficiently than lanes looping over their segments
    static constexpr std::size_t __max_average_length = 8;
    static constexpr std::uint32_t __max_lane_length = 32;
    // Fewer segments fill a few work-groups only, which leave most of the device idle
    static constexpr std::size_t __min_segments = 8192;

    static bool
    __applies(const std::size_t __input_size, const std::size_t __num_segments)
    {
        // __input_size < __max_average_length * __num_segments, without overflow
        return __num_segments >= __min_segments && __input_size / __max_average_length < __num_segments;
    }

    // The longest segment that a sub-group of this path reduces, as in the sub-group per segment path
    static std::size_t
    __max_segment_length(const std::size_t __input_size)
    {
        return __segmented_reduce_sub_group_tuning::__max_segment_length(__input_size);
    }
};

template <typename _Acc, typename _KernelName, typename _CappedKernelName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_lane_submitter;

template <typename _Acc, typename... _Name, typename... _CappedName, typename _BinaryOperation, typename _Tuning>
struct __segmented_reduce_lane_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                         __internal::__optional_kernel_name<_CappedName...>, _BinaryOperation, _Tuning>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the lane per segment path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // Returns false if a segment was longer than the cap of the sub-group per segment path and left unreduced: the
    // flat path then reduces all of them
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
        // The cap of the capped kernel, which runs only for a cap below the input size
        const _Size __length_cap_size = _Size(std::min<std::size_t>(__length_cap, __input_size));

        return __segmented_reduce_per_segment_runner<__internal::__optional_kernel_name<_Name...>,
                                                     __internal::__optional_kernel_name<_CappedName...>>::
            __run(__q, __range, std::size_t(__input_size), __length_cap, [&](sycl::handler& __cgh, auto __flag_acc) {
                oneapi::dpl::__ranges::__require_access(__cgh, __input, __offsets, __result);

                return [=, *this](sycl::nd_item<1> __item)
                           [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                               if constexpr (std::is_null_pointer_v<decltype(__flag_acc)>)
                                   __reduce_segments(__item, __input, __offsets, __result, __input_size, __num_segments,
                                                     __input_size, [] {});
                               else
                                   __reduce_segments(__item, __input, __offsets, __result, __input_size, __num_segments,
                                                     __length_cap_size, [&] { __flag_acc.__data()[0] = true; });
                           };
            });
    }

  private:
    // Reduces the segment of this work-item if it is short, then with the sub-group the long segments of its lanes;
    // for one longer than __length_cap, only lane 0 calls __raise_flag
    template <typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size, typename _RaiseFlag>
    void
    __reduce_segments(const sycl::nd_item<1> __item, const _InRange __input, const _OffsetRange __offsets,
                      const _OutRange __result, const _Size __input_size, const _Size __num_segments,
                      const _Size __length_cap, const _RaiseFlag __raise_flag) const
    {
        using oneapi::dpl::__internal::__clamp_to_size_and_cast;

        const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
        const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
        const std::uint32_t __lane = __sg.get_local_linear_id();
        const std::size_t __segment = __item.get_global_linear_id();

        // A work-item past the last segment takes an empty one, as every lane joins the reductions over the sub-group
        const bool __has_segment = __segment < std::size_t(__num_segments);
        const _Size __begin = __has_segment ? __clamp_to_size_and_cast<_Size>(__offsets[__segment], __input_size) : 0;
        const _Size __end = __has_segment ? __clamp_to_size_and_cast<_Size>(__offsets[__segment + 1], __input_size) : 0;
        // A reversed segment is empty
        const _Size __length = std::max(_Size(0), __end - __begin);
        const bool __is_long = __length > _Size(_Tuning::__max_lane_length);

        if (__has_segment && !__is_long)
        {
            // Within the lane length, whose size fits in 32 bits
            __result[__segment] =
                __length == 0
                    ? __init
                    : __fold_strided(
                          __reduce_pair<_Acc>(__init, __input[__begin], __binary_op), 1, std::uint32_t(__length), 1,
                          [&](const std::uint32_t __i) -> decltype(auto) { return __input[__begin + __i]; },
                          __binary_op);
        }

        // The long segments of the lanes, from the lowest lane; uniform across the sub-group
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

            // Left to the flat path
            if (__owner_length > __length_cap)
            {
                if (__lane == 0)
                    __raise_flag();
                continue;
            }

            // Longer than the sub-group: every lane loads, lane 0 from op(init, first element)
            const std::uint32_t __owner_length_32 = std::uint32_t(__owner_length);
            _Acc __acc = __lane == 0 ? __reduce_pair<_Acc>(__init, __input[__owner_begin], __binary_op)
                                     : _Acc(__input[__owner_begin + __lane]);
            __acc = __fold_strided(
                __acc, __lane + __sg_size, __owner_length_32, __sg_size,
                [&](const std::uint32_t __i) -> decltype(auto) { return __input[__owner_begin + __i]; }, __binary_op);
            __acc = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc, __sg_size, __binary_op);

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

// Reduces the segments of [0, __input_size) given by __num_segments + 1 offsets into __num_segments results
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _FlatTuning = __segmented_reduce_flat_tuning,
          typename _WorkGroupTuning = __segmented_reduce_work_group_tuning,
          typename _SubGroupTuning = __segmented_reduce_sub_group_tuning,
          typename _LaneTuning = __segmented_reduce_lane_tuning>
struct __parallel_reduce_by_segment_offsets
{
    // The chunk path, which also reduces every segment where the device lacks the atomics of the other paths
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

        // No segments and an empty input are handled by the caller; the divisions below need both sizes positive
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
    // Arithmetic input and accumulator on a GPU that lists sub-group sizes: the sub-group, work-group or flat path,
    // with 32-bit indices when they fit
    template <typename _ExecutionPolicy, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                        const _Size __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        if constexpr (std::is_arithmetic_v<_Acc> &&
                      std::is_arithmetic_v<oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>>)
        {
            // As in reduce-then-scan, any non-empty list of sub-group sizes works; queried once per call
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            const std::uint32_t __max_sub_group_size = __sub_group_sizes.second;
            if (__max_sub_group_size != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // 32-bit indices when the sizes fit, with room for sums past them: GPUs emulate 64-bit arithmetic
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

    // Without device-scope atomics, initialize all outputs and reduce the input in chunks.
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

        // The longest length is not available without the atomics: fill the results with init, reduce all in chunks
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
        // Short segments by a work-item each, which also writes the empty ones; the longer ones in chunks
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

    // GPU, arithmetic types: a work-item per segment for segments short on average, a sub-group or a work-group per
    // segment for a small or mid-size input, else the flat path (pieces of the input independent of the segments). The
    // kernel names include the index type, which the caller chooses by the sizes
    template <typename _CustomName, typename _InRange, typename _OffsetRange, typename _OutRange, typename _Index,
              typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OffsetRange& __offsets, _OutRange& __result, const _Index __input_size,
                    const _Index __num_segments, const _Acc& __init, _BinaryOperation __binary_op)
    {
        // A per-segment path returns false for a segment over its cap; the flat path then reduces all segments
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

    // Short segments, a work-item each; returns the longest long-segment length, 0 if none
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OffsetRange,
              typename _OutRange, typename _Size, typename _BinaryOperation>
    static _Size
    __reduce_short_segments(_BackendTag, _ExecutionPolicy&& __exec, sycl::queue& __q, _InRange& __input,
                            _OffsetRange& __offsets, _OutRange& __result, const _Size __input_size,
                            const _Size __num_segments, const _Size __short_segment_max, const _Acc& __init,
                            _BinaryOperation __binary_op)
    {
        // The longest segment length, raised by atomics: 32 bits, as every device has such atomics;
        // the brick caps a longer length, which the chunk size ignores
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
