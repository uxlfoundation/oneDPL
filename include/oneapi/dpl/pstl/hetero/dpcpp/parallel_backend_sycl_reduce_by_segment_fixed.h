// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H

#include <cassert> // assert

#include "parallel_backend_sycl_reduce_by_segment_common.h"

namespace oneapi
{
namespace dpl
{
namespace __par_backend_hetero
{

//------------------------------------------------------------------------
// reduce_by_segment with segments of a fixed length
//------------------------------------------------------------------------

// Only nonempty segments are represented here. The last may be shorter than __length.
template <typename _Size>
struct __segmented_reduce_fixed_layout
{
    _Size __input_size = {};   // excludes any unused input suffix
    _Size __length = {};       // in [1, __input_size]
    _Size __num_segments = {}; // in [1, ceil(__input_size / __length)]

    // For a nonempty segment the product is strictly less than __input_size.
    _Size
    __begin(const _Size __segment) const
    {
        return __segment * __length;
    }

    _Size
    __segment_length(const _Size __segment) const
    {
        return std::min(__length, __input_size - __begin(__segment));
    }
};

// Supply offsets to the shared kernels without allocating an array. Store the final offset separately:
// __num_segments * __length can overflow or extend past a partial last segment.
template <typename _Size>
struct __segmented_reduce_fixed_offsets
{
    using value_type = _Size;

    _Size __length = {};
    _Size __num_segments = {};
    _Size __end = {};

    template <typename _Index>
    _Size
    operator[](const _Index __idx) const
    {
        return _Size(__idx) < __num_segments ? _Size(__idx) * __length : __end;
    }

    // Include the end offset in the range exposed to the chunk path.
    std::size_t
    size() const
    {
        return std::size_t(__num_segments) + 1;
    }
};

// For large inputs with a short average segment length, size each work-group to one maximum-size sub-group.
// Otherwise use the same work-group sizing as for explicit offsets.
class __segmented_reduce_fixed_work_group_tuning : public __segmented_reduce_work_group_tuning
{
    static constexpr std::size_t __max_one_sub_group_length = 256;

  public:
    static std::size_t
    __work_group_size(const sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                      const std::size_t __input_size, const std::size_t __num_segments)
    {
        if (__input_size > __max_fitted_input_size &&
            oneapi::dpl::__internal::__dpl_ceiling_div(__input_size, __num_segments) <= __max_one_sub_group_length)
            return __sub_group_sizes.second;
        return __segmented_reduce_work_group_tuning::__work_group_size(__q, __sub_group_sizes, __input_size,
                                                                       __num_segments);
    }
};

// Host dispatch thresholds based on measurements of the offset-based kernels.
class __segmented_reduce_fixed_tuning
{
  public:
    // Express the lane cutoff in multiples of the largest sub-group size. For small inputs the crossover
    // to one sub-group per segment occurs earlier, at the smallest sub-group size.
    static constexpr std::size_t __max_lane_length_in_sub_groups = 2;
    // When alignment prevents vector loads, a sub-group can outperform a single lane in this range.
    static constexpr std::size_t __min_unaligned_sub_group_length = 35;
    static constexpr std::size_t __max_unaligned_sub_group_segments = std::size_t(1) << 16;

    static constexpr std::size_t __max_sub_group_length = 1024;
    // Pair segments to overlap loads only when enough independent sub-groups remain to keep the device busy.
    static constexpr std::size_t __min_paired_segments_per_thread = 4;
    // Vector loads were slower than scalar loads above this segment size.
    static constexpr std::size_t __max_sub_group_vector_bytes = 3072;

    // Baseline limits for choosing one work-group per segment over the flat path on large inputs.
    static constexpr std::size_t __max_work_group_length = std::size_t(1) << 15;
    static constexpr std::size_t __max_work_group_inputs_per_thread = 2048;
    // Shorter segments favor one work-group per segment even at higher input densities.
    static constexpr std::size_t __max_dense_work_group_length = 8192;
    static constexpr std::size_t __max_dense_work_group_inputs_per_thread = 8192;
};

template <typename _Name>
class __segmented_reduce_fixed_empty_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_beyond_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_one_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_segment_wrapper;
template <typename _Name>
class __segmented_reduce_fixed_chunk_wrapper;

template <typename _Acc, typename _BinaryOperation>
struct __segmented_reduce_fixed_one_element
{
    _Acc __init;
    mutable _BinaryOperation __binary_op;

    template <typename _Value, typename _Out>
    void
    operator()(_Value&& __value, _Out&& __output) const
    {
        _Acc __acc =
            oneapi::dpl::__internal::__invoke_binary_op<_Acc>(__binary_op, __init, std::forward<_Value>(__value));
        __output = std::move(__acc);
    }
};

// Generic path: each work-item reduces one segment sequentially.
template <typename _Acc, typename _Size, typename _BinaryOperation>
struct __segmented_reduce_fixed_short_brick
{
    static constexpr std::uint8_t __iters_per_item = 1;
    static constexpr std::uint8_t __vector_size = 1;

    __segmented_reduce_fixed_layout<_Size> __layout;
    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _IsFull, typename _Params, typename _Result, typename _Input>
    void
    operator()(_IsFull, const std::size_t __idx, _Params, const _Result __result, const _Input __input) const
    {
        const _Size __segment = _Size(__idx);
        const _Size __begin = __layout.__begin(__segment);
        __result[__idx] = oneapi::dpl::__internal::__serial_accumulate<_Acc>(
            __input, __begin, __begin + __layout.__segment_length(__segment), __init, __binary_op);
    }
};

template <typename... _Name>
class __segmented_reduce_fixed_lane_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_lane_vector_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_vector_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_pairs_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_sub_group_vector_pairs_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_work_group_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_work_group_capped_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_flat_kernel;
template <typename... _Name>
class __segmented_reduce_fixed_flat_tail_kernel;

// For short arithmetic segments, each GPU lane reduces one segment with several loads in flight.
template <typename _Acc, typename _KernelName, typename _BinaryOperation>
struct __segmented_reduce_fixed_lane_submitter;

template <typename _Acc, typename... _Name, typename _BinaryOperation>
struct __segmented_reduce_fixed_lane_submitter<_Acc, __internal::__optional_kernel_name<_Name...>, _BinaryOperation>
{
    static_assert(std::is_arithmetic_v<_Acc>, "the lane path takes arithmetic accumulators only");

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    // _ByVectors requires 16-byte alignment at every segment start, checked by the caller.
    template <typename _InRange, typename _OutRange, typename _Index, bool _ByVectors>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OutRange&& __result, const __segmented_reduce_fixed_layout<_Index> __layout,
               std::bool_constant<_ByVectors>) const
    {
        const std::size_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        const std::size_t __num_work_groups =
            oneapi::dpl::__internal::__dpl_ceiling_div(std::size_t(__layout.__num_segments), __work_group_size);

        __q.submit([&](sycl::handler& __cgh) {
               oneapi::dpl::__ranges::__require_access(__cgh, __input, __result);

               __cgh.parallel_for<_Name...>(
                   sycl::nd_range<1>(sycl::range<1>(__num_work_groups * __work_group_size),
                                     sycl::range<1>(__work_group_size)),
                   [=, *this](sycl::nd_item<1> __item) {
                       const std::size_t __segment = __item.get_global_id(0);
                       if (__segment >= std::size_t(__layout.__num_segments))
                           return;

                       const _Index __begin = __layout.__begin(_Index(__segment));
                       const std::uint32_t __length = std::uint32_t(__layout.__segment_length(_Index(__segment)));
                       if constexpr (_ByVectors)
                       {
                           using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
                           constexpr std::uint32_t __vector_width = __reduce_vector_width_v<_T>;

                           if (__length % __vector_width == 0)
                           {
                               const __reduce_vector_loader<_Acc, _T, _BinaryOperation> __load_vector{
                                   __input.begin() + __begin, __binary_op};
                               __result[__segment] =
                                   __fold_strided(__reduce_pair<_Acc>(__init, __load_vector(0), __binary_op), 1,
                                                  __length / __vector_width, 1, __load_vector, __binary_op);
                               return;
                           }
                       }
                       auto __load = [&](const std::uint32_t __i) -> decltype(auto) {
                           return __input[__begin + _Index(__i)];
                       };

                       __result[__segment] = __fold_strided(__reduce_pair<_Acc>(__init, __load(0), __binary_op), 1,
                                                            __length, 1, __load, __binary_op);
                   });
           })
            .wait_and_throw();
    }
};

// Each sub-group reduces one or two consecutive segments without work-group barriers or local memory.
// Only complete batches of full-length segments can use vector loads.
template <typename _Acc, typename _KernelName, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct __segmented_reduce_fixed_sub_group_submitter;

template <typename _Acc, typename... _Name, typename _BinaryOperation, std::uint32_t _SegmentsPerSubGroup>
struct __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__optional_kernel_name<_Name...>,
                                                    _BinaryOperation, _SegmentsPerSubGroup>
{
    static_assert(_SegmentsPerSubGroup == 1 || _SegmentsPerSubGroup == 2);

    _Acc __init; // init converted to _Acc
    mutable _BinaryOperation __binary_op;

    template <typename _InRange, typename _OutRange, typename _Index, bool _ByVectors>
    void
    operator()(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange&& __input,
               _OutRange&& __result, const __segmented_reduce_fixed_layout<_Index> __layout,
               std::bool_constant<_ByVectors>) const
    {
        const std::uint32_t __work_group_size =
            __segmented_reduce_flat_tuning::__compute_max_work_group_size(__q, __sub_group_sizes);
        // Plan for the largest supported sub-group size. Smaller sub-groups leave extra sub-groups idle.
        const std::uint32_t __sub_groups_per_work_group = __work_group_size / __sub_group_sizes.second;
        const std::size_t __num_work_groups = oneapi::dpl::__internal::__dpl_ceiling_div(
            std::size_t(__layout.__num_segments), std::size_t(__sub_groups_per_work_group) * _SegmentsPerSubGroup);

        __q.submit([&](sycl::handler& __cgh) {
               oneapi::dpl::__ranges::__require_access(__cgh, __input, __result);

               __cgh.parallel_for<_Name...>(
                   sycl::nd_range<1>(sycl::range<1>(__num_work_groups * __work_group_size),
                                     sycl::range<1>(__work_group_size)),
                   [=, *this](sycl::nd_item<1> __item)
                       [[_ONEDPL_SYCL_REQD_SUB_GROUP_SIZE_IF_SUPPORTED(__get_req_sub_group_size_device())]] {
                           const __dpl_sycl::__sub_group __sg = __item.get_sub_group();
                           const std::uint32_t __sg_size = __get_actual_sub_group_size(__sg);
                           const std::uint32_t __lane = __sg.get_local_linear_id();
                           const std::uint32_t __sg_id = __sg.get_group_linear_id();
                           const std::size_t __first =
                               (__item.get_group(0) * std::size_t(__sub_groups_per_work_group) + __sg_id) *
                               _SegmentsPerSubGroup;

                           // All lanes in a sub-group take the same branch before the collectives.
                           if (__sg_id >= __sub_groups_per_work_group ||
                               __first >= std::size_t(__layout.__num_segments))
                               return;

                           const _Index __begin = __layout.__begin(_Index(__first));
                           const std::uint32_t __length = std::uint32_t(__layout.__length);
                           const std::uint32_t __span = std::uint32_t(std::min(
                               __layout.__input_size - __begin, _Index(_SegmentsPerSubGroup) * __layout.__length));
                           if (__span == _SegmentsPerSubGroup * __length)
                           {
                               if constexpr (_ByVectors)
                               {
                                   using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;
                                   constexpr std::uint32_t __vector_width = __reduce_vector_width_v<_T>;

                                   __reduce_full(__sg, __sg_size, __lane, __result, __first, __length / __vector_width,
                                                 __reduce_vector_loader<_Acc, _T, _BinaryOperation>{
                                                     __input.begin() + __begin, __binary_op});
                               }
                               else
                               {
                                   __reduce_full(__sg, __sg_size, __lane, __result, __first, __length,
                                                 [&](const std::uint32_t __i) -> decltype(auto) {
                                                     return __input[__begin + _Index(__i)];
                                                 });
                               }
                               return;
                           }
                           // Handle an unpaired segment or a truncated final segment with scalar loads.
                           for (std::uint32_t __offset = 0; __offset < __span; __offset += __length)
                           {
                               const std::uint32_t __segment_length = std::min(__length, __span - __offset);
                               const _Acc __acc = __reduce_units(__sg, __sg_size, __lane, __segment_length,
                                                                 [&](const std::uint32_t __i) -> decltype(auto) {
                                                                     return __input[__begin + _Index(__offset + __i)];
                                                                 });
                               if (__lane == 0)
                                   __result[__first + __offset / __length] = __acc;
                           }
                       });
           })
            .wait_and_throw();
    }

  private:
    // Lanes process units (elements or vectors) with a stride of __sg_size. Only lane 0 includes __init.
    // Inactive lanes load unit 0 to stay in bounds but do not contribute to the result.
    template <typename _Load>
    _Acc
    __reduce_units(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sg_size, const std::uint32_t __lane,
                   const std::uint32_t __units, const _Load __load) const
    {
        auto&& __first = __load(__lane < __units ? __lane : 0);
        _Acc __acc = __reduce_init_lane(__lane, __init, __first, __binary_op);
        return __fold_reduce_active_lanes(__sg, __sg_size, __acc, __units, std::min(__units, __sg_size), __load,
                                          __binary_op);
    }

    template <typename _OutRange, typename _Load>
    void
    __reduce_full(const __dpl_sycl::__sub_group __sg, const std::uint32_t __sg_size, const std::uint32_t __lane,
                  const _OutRange& __result, const std::size_t __first, const std::uint32_t __units,
                  const _Load __load) const
    {
        if constexpr (_SegmentsPerSubGroup == 1)
        {
            const _Acc __acc = __reduce_units(__sg, __sg_size, __lane, __units, __load);
            if (__lane == 0)
                __result[__first] = __acc;
        }
        else
        {
            // Issue both loads before updating either accumulator.
            const std::uint32_t __unit = __lane < __units ? __lane : 0;
            auto&& __first0 = __load(__unit);
            auto&& __first1 = __load(__units + __unit);
            _Acc __acc0 = __reduce_init_lane(__lane, __init, __first0, __binary_op);
            _Acc __acc1 = __reduce_init_lane(__lane, __init, __first1, __binary_op);
            for (std::uint32_t __u = __lane + __sg_size; __u < __units; __u += __sg_size)
            {
                auto&& __x0 = __load(__u);
                auto&& __x1 = __load(__units + __u);
                __acc0 = __reduce_pair<_Acc>(std::move(__acc0), __x0, __binary_op);
                __acc1 = __reduce_pair<_Acc>(std::move(__acc1), __x1, __binary_op);
            }
            const std::uint32_t __active = std::min(__units, __sg_size);
            __acc0 = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc0, __active, __binary_op);
            __acc1 = __reduce_active_lanes<_Acc>(__sg, __sg_size, __acc1, __active, __binary_op);
            if (__lane == 0)
            {
                __result[__first] = __acc0;
                __result[__first + 1] = __acc1;
            }
        }
    }
};

// Reduce the covered input prefix and fill trailing empty segments separately. The GPU and generic paths
// share the offset-based kernels for longer segments, computing offsets on demand.
template <typename _Acc, typename _ChunkTuning = __segmented_reduce_chunk_tuning,
          typename _Tuning = __segmented_reduce_fixed_tuning>
struct __parallel_reduce_by_segment_fixed
{
    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    void
    operator()(_BackendTag, _ExecutionPolicy&& __exec, _InRange&& __input, _OutRange&& __result,
               const _Size __input_size, const _Size __num_segments, const _Size __length, const _Acc __init,
               _BinaryOperation __binary_op) const
    {
        static_assert(std::is_signed_v<_Size>, "The size type must be signed");

        assert(__input_size > 0 && __num_segments > 0 && __length > 0 && __length <= __input_size);

        // Round up without adding __length - 1 to __input_size, which could overflow.
        const _Size __num_with_elements =
            std::min(__num_segments, __input_size / __length + _Size(__input_size % __length != 0));
        // Clip the last segment before adding its length to avoid overflow and exclude any unused suffix.
        const _Size __last_begin = (__num_with_elements - 1) * __length;
        const __segmented_reduce_fixed_layout<_Size> __layout{
            __last_begin + std::min(__length, __input_size - __last_begin), __length, __num_with_elements};

        if (__num_with_elements < __num_segments)
            __parallel_reduce_by_segment_offsets_fill(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_beyond_wrapper>(__exec),
                oneapi::dpl::__ranges::drop_view_simple(__result, __num_with_elements),
                __num_segments - __num_with_elements, __init);

        if (__length == 1)
        {
            using _OneElement = __segmented_reduce_fixed_one_element<_Acc, _BinaryOperation>;
            const std::size_t __count = std::size_t(__num_with_elements);
            __parallel_for(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_one_wrapper>(__exec),
                unseq_backend::walk_n_vectors_or_scalars<_OneElement>(_OneElement{__init, __binary_op}, __count),
                __count, __input, __result)
                .event()
                .wait_and_throw();
            return;
        }

        sycl::queue __q = __exec.queue();
        const bool __is_gpu = __q.get_device().is_gpu();

        if (__try_reduce_on_gpu(__exec, __q, __is_gpu, __input, __result, __layout, __init, __binary_op))
            return;

        __reduce_by_work_items(_BackendTag{}, __exec, __q, __is_gpu, __input, __result, __layout, __init, __binary_op);
    }

  private:
    template <typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static bool
    __try_reduce_on_gpu(_ExecutionPolicy&&, sycl::queue& __q, const bool __is_gpu, _InRange& __input,
                        _OutRange& __result, const __segmented_reduce_fixed_layout<_Size> __layout, const _Acc& __init,
                        _BinaryOperation __binary_op)
    {
        if constexpr (__can_use_segmented_reduce_gpu_v<_Acc, oneapi::dpl::__internal::__value_t<std::decay_t<_InRange>>,
                                                       _BinaryOperation>)
        {
            const __segmented_reduce_sub_group_sizes __sub_group_sizes =
                __is_gpu ? oneapi::dpl::__internal::__min_max_sub_group_size(__q)
                         : __segmented_reduce_sub_group_sizes(0, 0);
            if (__sub_group_sizes.second != 0)
            {
                using _CustomName = oneapi::dpl::__internal::__policy_kernel_name<_ExecutionPolicy>;

                // Prefer 32-bit arithmetic where possible, leaving room for intermediate indices past the end.
                using _Index32 = std::int32_t;
                if constexpr (sizeof(_Size) > sizeof(_Index32))
                {
                    if (__layout.__input_size <= _Size(std::numeric_limits<_Index32>::max() / 2))
                    {
                        const __segmented_reduce_fixed_layout<_Index32> __layout32{_Index32(__layout.__input_size),
                                                                                   _Index32(__layout.__length),
                                                                                   _Index32(__layout.__num_segments)};
                        __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __result, __layout32, __init,
                                                     __binary_op);
                        return true;
                    }
                }

                __reduce_on_gpu<_CustomName>(__q, __sub_group_sizes, __input, __result, __layout, __init, __binary_op);
                return true;
            }
        }

        return false;
    }

    // Both the base address and the byte stride must preserve 16-byte alignment.
    template <typename _InRange>
    static bool
    __segments_aligned(const _InRange& __input, const std::size_t __length)
    {
        using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;

        return __length * sizeof(_T) % 16 == 0 && reinterpret_cast<std::uintptr_t>(__input.begin()) % 16 == 0;
    }

    template <typename _InRange>
    static bool
    __unaligned_by_sub_groups(const _InRange& __input, const std::size_t __length, const std::size_t __num_segments)
    {
        if constexpr (__may_load_vectors<_InRange>())
            return __length >= _Tuning::__min_unaligned_sub_group_length &&
                   __num_segments <= _Tuning::__max_unaligned_sub_group_segments &&
                   !__segments_aligned(__input, __length);
        return false;
    }

    template <typename _KernelName, typename _PairsKernelName, bool _ByVectors, typename _InRange, typename _OutRange,
              typename _Index, typename _BinaryOperation>
    static void
    __reduce_by_sub_groups(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes,
                           _InRange& __input, _OutRange& __result,
                           const __segmented_reduce_fixed_layout<_Index> __layout, const _Acc& __init,
                           _BinaryOperation __binary_op, const bool __pairs)
    {
        if (__pairs)
            __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__kernel_name_provider<_PairsKernelName>,
                                                         _BinaryOperation, 2>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::bool_constant<_ByVectors>{});
        else
            __segmented_reduce_fixed_sub_group_submitter<_Acc, __internal::__kernel_name_provider<_KernelName>,
                                                         _BinaryOperation, 1>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::bool_constant<_ByVectors>{});
    }

    template <typename _CustomName, typename _InRange, typename _OutRange, typename _Index, typename _BinaryOperation>
    static void
    __reduce_on_gpu(sycl::queue& __q, const __segmented_reduce_sub_group_sizes __sub_group_sizes, _InRange& __input,
                    _OutRange& __result, const __segmented_reduce_fixed_layout<_Index> __layout, const _Acc& __init,
                    _BinaryOperation __binary_op)
    {
        using _WorkGroupTuning = __segmented_reduce_work_group_tuning;

        const std::size_t __length = std::size_t(__layout.__length);
        const std::size_t __input_size = std::size_t(__layout.__input_size);
        const std::size_t __num_segments = std::size_t(__layout.__num_segments);

        const std::size_t __max_lane_length = __input_size <= _WorkGroupTuning::__max_input_size
                                                  ? __sub_group_sizes.first
                                                  : _Tuning::__max_lane_length_in_sub_groups * __sub_group_sizes.second;
        const std::size_t __min_sub_group_segments = __input_size <= _WorkGroupTuning::__max_input_size
                                                         ? __segmented_reduce_sub_group_tuning::__min_segments
                                                         : __segmented_reduce_sub_group_tuning::__min_guarded_segments;
        const bool __by_sub_groups =
            __length <= _Tuning::__max_sub_group_length && __num_segments >= __min_sub_group_segments;
        // Prefer one lane per short segment unless misalignment favors the sub-group path.
        if (__length <= __max_lane_length &&
            !(__by_sub_groups && __unaligned_by_sub_groups(__input, __length, __num_segments)))
        {
            if constexpr (__may_load_vectors<std::decay_t<_InRange>>())
            {
                if (__segments_aligned(__input, __length))
                {
                    using _LaneVectorKernel = __internal::__kernel_name_provider<
                        __segmented_reduce_fixed_lane_vector_kernel<_CustomName, _Index>>;
                    __segmented_reduce_fixed_lane_submitter<_Acc, _LaneVectorKernel, _BinaryOperation>{
                        __init, __binary_op}(__q, __sub_group_sizes, __input, __result, __layout, std::true_type{});
                    return;
                }
            }
            using _LaneKernel =
                __internal::__kernel_name_provider<__segmented_reduce_fixed_lane_kernel<_CustomName, _Index>>;

            __segmented_reduce_fixed_lane_submitter<_Acc, _LaneKernel, _BinaryOperation>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __result, __layout, std::false_type{});
            return;
        }

        __segmented_reduce_fixed_offsets<_Index> __offsets{__layout.__length, __layout.__num_segments,
                                                           __layout.__input_size};
        const _Index __index_input_size = __layout.__input_size;
        const _Index __index_num_segments = __layout.__num_segments;

        if (__by_sub_groups)
        {
            const bool __pairs =
                __num_segments >= _Tuning::__min_paired_segments_per_thread *
                                      oneapi::dpl::__internal::__device_compute_units(__q).__hw_threads;
            if constexpr (__may_load_vectors<std::decay_t<_InRange>>())
            {
                using _T = std::remove_cv_t<std::remove_pointer_t<decltype(__input.begin())>>;

                if (__segments_aligned(__input, __length) &&
                    __length * sizeof(_T) <= _Tuning::__max_sub_group_vector_bytes)
                {
                    __reduce_by_sub_groups<__segmented_reduce_fixed_sub_group_vector_kernel<_CustomName, _Index>,
                                           __segmented_reduce_fixed_sub_group_vector_pairs_kernel<_CustomName, _Index>,
                                           true>(__q, __sub_group_sizes, __input, __result, __layout, __init,
                                                 __binary_op, __pairs);
                    return;
                }
            }
            __reduce_by_sub_groups<__segmented_reduce_fixed_sub_group_kernel<_CustomName, _Index>,
                                   __segmented_reduce_fixed_sub_group_pairs_kernel<_CustomName, _Index>, false>(
                __q, __sub_group_sizes, __input, __result, __layout, __init, __binary_op, __pairs);
            return;
        }

        const oneapi::dpl::__internal::__device_compute_units __compute_units(__q);
        const bool __small_input =
            __input_size <= _WorkGroupTuning::__max_input_size && __num_segments <= _WorkGroupTuning::__max_segments;
        // These limits keep the segment length within the work-group cap, avoiding a fallback to the flat path.
        const std::size_t __max_inputs_per_thread = __length <= _Tuning::__max_dense_work_group_length
                                                        ? _Tuning::__max_dense_work_group_inputs_per_thread
                                                        : _Tuning::__max_work_group_inputs_per_thread;
        if (__small_input || (__length <= _Tuning::__max_work_group_length &&
                              __num_segments >= _WorkGroupTuning::__min_guarded_segments &&
                              __input_size <= __max_inputs_per_thread * __compute_units.__hw_threads))
        {
            using _WorkGroupKernel =
                __internal::__kernel_name_provider<__segmented_reduce_fixed_work_group_kernel<_CustomName, _Index>>;
            using _WorkGroupCappedKernel = __internal::__kernel_name_provider<
                __segmented_reduce_fixed_work_group_capped_kernel<_CustomName, _Index>>;

            __segmented_reduce_work_group_submitter<_Acc, _WorkGroupKernel, _WorkGroupCappedKernel, _BinaryOperation,
                                                    __segmented_reduce_fixed_work_group_tuning>{__init, __binary_op}(
                __q, __sub_group_sizes, __input, __offsets, __result, __index_input_size, __index_num_segments,
                __length);
            return;
        }

        using _FlatKernel =
            __internal::__kernel_name_provider<__segmented_reduce_fixed_flat_kernel<_CustomName, _Index>>;
        using _FlatTailKernel =
            __internal::__kernel_name_provider<__segmented_reduce_fixed_flat_tail_kernel<_CustomName, _Index>>;

        __segmented_reduce_flat_submitter<_Acc, _FlatKernel, _FlatTailKernel, _BinaryOperation,
                                          __segmented_reduce_flat_tuning>{__init, __binary_op}(
            __q, __sub_group_sizes, __input, __offsets, __result, __index_input_size, __index_num_segments);
    }

    template <typename _BackendTag, typename _ExecutionPolicy, typename _InRange, typename _OutRange, typename _Size,
              typename _BinaryOperation>
    static void
    __reduce_by_work_items(_BackendTag, _ExecutionPolicy&& __exec, const sycl::queue& __q, const bool __is_gpu,
                           _InRange& __input, _OutRange& __result,
                           const __segmented_reduce_fixed_layout<_Size> __layout, const _Acc& __init,
                           _BinaryOperation __binary_op)
    {
        const std::size_t __length = std::size_t(__layout.__length);
        if (__length <= _ChunkTuning::__short_segment_max(__is_gpu))
        {
            __parallel_for(
                _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_segment_wrapper>(__exec),
                __segmented_reduce_fixed_short_brick<_Acc, _Size, _BinaryOperation>{__layout, __init, __binary_op},
                __layout.__num_segments, __result, __input)
                .event()
                .wait_and_throw();
            return;
        }

        // Set the short-segment threshold to zero so the chunk path also handles a short final segment.
        __segmented_reduce_fixed_offsets<_Size> __offsets{__layout.__length, __layout.__num_segments,
                                                          __layout.__input_size};
        __segmented_reduce_chunk_path<_Acc, _ChunkTuning>::__reduce_in_chunks(
            _BackendTag{}, make_wrapped_policy<__segmented_reduce_fixed_chunk_wrapper>(__exec), __q, __is_gpu, __input,
            __offsets, __result, __layout.__input_size, __layout.__num_segments, /*__short_segment_max*/ _Size{0},
            __layout.__length, /*__max_long_segments*/ __layout.__num_segments, __init, __binary_op);
    }
};

} // namespace __par_backend_hetero
} // namespace dpl
} // namespace oneapi

#endif // _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H
