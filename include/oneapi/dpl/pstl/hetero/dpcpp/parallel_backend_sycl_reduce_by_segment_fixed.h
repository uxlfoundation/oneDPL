// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H
#define _ONEDPL_PARALLEL_BACKEND_SYCL_REDUCE_BY_SEGMENT_FIXED_H

#include "parallel_backend_sycl_reduce_by_segment_offsets.h"

namespace oneapi::dpl::__par_backend_hetero
{
template <typename _Name>
class __segmented_reduce_fixed_empty_wrapper;
template <typename _Name>
class __fixed_segment_wrapper;
template <typename _Name>
class __fixed_partial_wrapper;
template <typename _Name>
class __fixed_combine_wrapper;

template <typename _Acc, typename _Size, typename _Op>
struct __fixed_segment_brick
{
    static constexpr std::uint8_t __iters_per_item = 1, __vector_size = 1;
    _Size __n, __length, __active, __chunk_size, __chunks;
    _Acc __init;
    mutable _Op __op;

    template <typename _Full, typename _Params, typename _Input, typename _Output>
    void
    operator()(_Full, std::size_t __idx, _Params, _Input __input, _Output __output) const
    {
        const _Size __i = __idx;
        if (__i >= __active)
        {
            __output[__i] = __init;
            return;
        }
        const _Size __segment = __chunks == 1 ? __i : __i / __chunks;
        const _Size __start = __segment * __length;
        const _Size __end = __start + std::min(__length, __n - __start);
        _Size __begin = __start, __stop = __end;
        _Acc __acc = __init;
        if (__chunks != 1)
        {
            // Put the remainder first so every chunk without init contains at least two values.
            const _Size __local = __i - __segment * __chunks;
            const _Size __first = 1 + (__end - __start - 1) % __chunk_size;
            __stop = __start + __first + __local * __chunk_size;
            if (__local != 0)
            {
                __begin = __stop - __chunk_size;
                __acc = oneapi::dpl::__internal::__invoke_binary_op<_Acc>(__op, __input[__begin], __input[__begin + 1]);
                __begin += 2;
            }
        }
        __output[__i] =
            oneapi::dpl::__internal::__serial_accumulate<_Acc>(__input, __begin, __stop, std::move(__acc), __op);
    }
};

template <typename _Acc, typename _Size, typename _Op>
struct __fixed_combine_brick
{
    static constexpr std::uint8_t __iters_per_item = 1, __vector_size = 1;
    _Size __active, __count, __chunks;
    _Acc __init;
    mutable _Op __op;

    template <typename _Full, typename _Params, typename _Input, typename _Output>
    void
    operator()(_Full, std::size_t __idx, _Params, _Input __input, _Output __output) const
    {
        const _Size __i = __idx;
        if (__i >= __active)
        {
            __output[__i] = __init;
            return;
        }
        const _Size __begin = __i * __chunks;
        const _Size __end = __begin + std::min(__chunks, __count - __begin);
        __output[__i] =
            oneapi::dpl::__internal::__serial_accumulate<_Acc>(__input, __begin + 1, __end, __input[__begin], __op);
    }
};

template <typename _Acc>
struct __parallel_reduce_by_segment_fixed
{
    template <typename _Tag, typename _Policy, typename _Input, typename _Output, typename _Size, typename _Op>
    void
    operator()(_Tag __tag, _Policy&& __exec, _Input __input, _Output __out, _Size __n, _Size __m, _Size __length,
               _Acc __init, _Op __op) const
    {
        using _Tuning = __segmented_reduce_chunk_tuning;
        using _Brick = __fixed_segment_brick<_Acc, _Size, _Op>;
        const _Size __active = std::min(__m, 1 + (__n - 1) / __length);
        auto __q = __exec.queue();
        const bool __gpu = __q.get_device().is_gpu();
        if (std::size_t(__length) <= _Tuning::__short_segment_max(__gpu))
        {
            __parallel_for(__tag, make_wrapped_policy<__fixed_segment_wrapper>(__exec),
                           _Brick{__n, __length, __active, __length, 1, __init, __op}, __m, __input, __out)
                .event()
                .wait_and_throw();
            return;
        }
        const _Size __size = _Tuning::__chunk_size(__gpu, __length);
        const _Size __chunks = 1 + (__length - 1) / __size;
        const _Size __last = std::min(__length, __n - (__active - 1) * __length);
        const _Size __count = (__active - 1) * __chunks + 1 + (__last - 1) / __size;
        __block_storage<_Acc, 0> __partials(__q, __count);
        auto __done = __parallel_for(__tag, make_wrapped_policy<__fixed_partial_wrapper>(__exec),
                                     _Brick{__n, __length, __count, __size, __chunks, __init, __op}, __count, __input,
                                     __partials.__all_view());
        __parallel_for(__tag, make_wrapped_policy<__fixed_combine_wrapper>(__exec), __done.event(),
                       __fixed_combine_brick<_Acc, _Size, _Op>{__active, __count, __chunks, __init, __op}, __m,
                       __partials.__all_view(), __out)
            .event()
            .wait_and_throw();
    }
};
} // namespace oneapi::dpl::__par_backend_hetero
#endif