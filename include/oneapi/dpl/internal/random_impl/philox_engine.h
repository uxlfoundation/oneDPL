// -*- C++ -*-
//===-- philox_engine.h ---------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The behavior of the Philox engine's scalar API was aligned with std::philox_engine generator: https://en.cppreference.com/w/cpp/numeric/random/philox_engine
//

#ifndef _ONEDPL_PHILOX_ENGINE_H
#define _ONEDPL_PHILOX_ENGINE_H

#include <cstdint>
#include <utility>
#include <type_traits>
#include <limits>
#include <array>
#include <istream>
#include <ostream>
#include <algorithm>

#include "random_common.h"

namespace oneapi
{
namespace dpl
{

template <typename _UIntType, std::size_t _w, std::size_t _n, std::size_t _r,
          oneapi::dpl::internal::element_type_t<_UIntType>... _consts>
class philox_engine;

template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
std::basic_ostream<__CharT, __Traits>&
operator<<(std::basic_ostream<__CharT, __Traits>&, const philox_engine<__UIntType, __w, __n, __r, __consts...>&);

template <typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
const sycl::stream&
operator<<(const sycl::stream&, const philox_engine<__UIntType, __w, __n, __r, __consts...>&);

template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
std::basic_istream<__CharT, __Traits>&
operator>>(std::basic_istream<__CharT, __Traits>&, philox_engine<__UIntType, __w, __n, __r, __consts...>&);

template <typename _UIntType, std::size_t _w, std::size_t _n, std::size_t _r,
          oneapi::dpl::internal::element_type_t<_UIntType>... _consts>
class philox_engine
{
  public:
    /* Types */
    using result_type = _UIntType;
    using scalar_type = oneapi::dpl::internal::element_type_t<result_type>;

  private:
    /* The size of the consts arrays */
    static constexpr std::size_t __array_size = _n / 2;

    /* Method for unpacking even and odd elements of input constants into an array */
    enum class __indices_offset : std::size_t
    {
        __even_indices = 0,
        __odd_indices = 1
    };
    template <__indices_offset _Offset, std::size_t... _Is>
    static constexpr auto
    __get_consts_by(std::index_sequence<_Is...>)
    {
        constexpr std::array __input_array{_consts...};
        return std::array<scalar_type, sizeof...(_Is)>{__input_array[_Is * 2 + static_cast<std::size_t>(_Offset)]...};
    }

  public:
    /* Engine characteristics */
    static constexpr std::size_t word_size = _w;
    static constexpr std::size_t word_count = _n;
    static constexpr std::size_t round_count = _r;

    static_assert(_n == 2 || _n == 4, "parameter n must be 2 or 4");
    static_assert(sizeof...(_consts) == _n, "the amount of consts must be equal to n");
    static_assert(_r > 0, "parameter r must be more than 0");
    static_assert(_w > 0 && _w <= std::numeric_limits<scalar_type>::digits,
                  "parameter w must satisfy 0 < w < std::numeric_limits<UIntType>::digits");
    static_assert(std::numeric_limits<scalar_type>::digits <= 64,
                  "size of the scalar UIntType (in case of sycl::vec<T, N> the size of T) must be less than 64 bits");
    static_assert(std::is_unsigned_v<scalar_type>, "UIntType must be unsigned type or vector of unsigned types");

    static constexpr std::array<scalar_type, __array_size> multipliers =
        __get_consts_by<__indices_offset::__even_indices>(std::make_index_sequence<__array_size>{});
    static constexpr std::array<scalar_type, __array_size> round_consts =
        __get_consts_by<__indices_offset::__odd_indices>(std::make_index_sequence<__array_size>{});

    static constexpr scalar_type
    min()
    {
        return 0;
    }

    static constexpr scalar_type
    max()
    {
        // equals to 2^w - 1
        return in_mask;
    }

    static constexpr scalar_type default_seed = 20111115u;

    /* Constructors */
    philox_engine() : philox_engine(default_seed) {}

    explicit philox_engine(scalar_type __seed) { seed(__seed); }

    /* Seeding function */
    void
    seed(scalar_type __seed = default_seed)
    {
        seed_internal(__seed & in_mask);
    }

    /* Set the state to arbitrary position */
    void
    set_counter(const std::array<scalar_type, word_count>& __counter)
    {
        for (std::size_t __i = 0; __i < word_count; ++__i)
        {
            // all counters are set in reverse order
            state_.X[word_count - __i - 1] = __counter[__i] & in_mask;
        }
        state_.idx = word_count - 1;
    }

    /* Generating functions */
    result_type
    operator()()
    {
        return generate_internal<oneapi::dpl::internal::type_traits_t<result_type>::num_elems>();
    }

    /* operator () overload for result portion generation */
    result_type
    operator()(unsigned int __random_nums)
    {
        return generate_internal<oneapi::dpl::internal::type_traits_t<result_type>::num_elems>(__random_nums);
    }

    /* Shift the counter only forward relative to its current position */
    void
    discard(unsigned long long __z)
    {
        discard_internal(__z);
    }

    /* Equality operators */
    friend bool
    operator==(const philox_engine& __x, const philox_engine& __y)
    {
        return (std::equal(__x.state_.X.begin(), __x.state_.X.end(), __y.state_.X.begin()) &&
                std::equal(__x.state_.K.begin(), __x.state_.K.end(), __y.state_.K.begin()) &&
                std::equal(__x.state_.Y.begin(), __x.state_.Y.end(), __y.state_.Y.begin()) &&
                __x.state_.idx == __y.state_.idx);
    }

    friend bool
    operator!=(const philox_engine& __x, const philox_engine& __y)
    {
        return !(__x == __y);
    }

    /* Inserters and extractors */
    template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n,
              std::size_t __r, oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
    friend std::basic_ostream<__CharT, __Traits>&
    operator<<(std::basic_ostream<__CharT, __Traits>&, const philox_engine<__UIntType, __w, __n, __r, __consts...>&);

    template <typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
              oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
    friend const sycl::stream&
    operator<<(const sycl::stream&, const philox_engine<__UIntType, __w, __n, __r, __consts...>&);

    template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n,
              std::size_t __r, oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
    friend std::basic_istream<__CharT, __Traits>&
    operator>>(std::basic_istream<__CharT, __Traits>&, philox_engine<__UIntType, __w, __n, __r, __consts...>&);

  private:
    /* Internal generator state */
    struct state
    {
        std::array<scalar_type, word_count> X;     // counters
        std::array<scalar_type, word_count / 2> K; // keys
        std::array<scalar_type, word_count> Y;     // results
        scalar_type idx;                           // index
    } state_;

    /* __word_mask<_W> - scalar_type with the low _W bits set */
    template <std::size_t _W, typename = std::enable_if_t<_W != 0>>
    static constexpr scalar_type __word_mask = ~scalar_type(0) >> (std::numeric_limits<scalar_type>::digits - _W);

    /* Processing mask */
    static constexpr auto in_mask = __word_mask<word_size>;

    void
    seed_internal(scalar_type __seed)
    {
        // set to zero counters and results
        for (std::size_t __i = 0; __i < word_count; ++__i)
        {
            state_.X[__i] = 0;
            state_.Y[__i] = 0;
        }
        // 0th key element is set as seed, others are 0
        state_.K[0] = __seed & in_mask;
        for (std::size_t __i = 1; __i < (word_count / 2); ++__i)
        {
            state_.K[__i] = 0;
        }

        state_.idx = word_count - 1;
    }

    /* Increment counter by 1 */
    void
    increase_counter_internal()
    {
        for (std::size_t __i = 0; __i < word_count; ++__i)
        {
            state_.X[__i] = (state_.X[__i] + 1) & in_mask;
            if (state_.X[__i])
            {
                return;
            }
        }
    }

    /* Increment counter by an arbitrary __z */
    void
    increase_counter_internal(unsigned long long __z)
    {
        unsigned long long __carry = 0;
        unsigned long long __ctr_inc = __z;

        for (std::size_t __i = 0; __i < word_count; ++__i)
        {
            scalar_type __initial_x = state_.X[__i];
            state_.X[__i] = (__initial_x + __ctr_inc + __carry) & in_mask;

            __carry = 0;
            // check overflow of the current chunk
            if (state_.X[__i] < __initial_x)
            {
                __carry = 1;
            }

            // select high chunk and shift for addition with the next counter chunk
            __ctr_inc = (word_size == std::numeric_limits<unsigned long long>::digits)
                            ? 0 // should be added only once for 64-bit word_size
                            : __ctr_inc >> word_size;
        }
    }

    /* Decrement counter by 1 */
    void
    decrease_counter_internal()
    {
        for (std::size_t __i = 0; __i < word_count; ++__i)
        {
            if (state_.X[__i])
            {
                state_.X[__i] = (state_.X[__i] - 1) & in_mask;
                return;
            }

            /* Borrow for zero counter chunk */
            state_.X[__i] = in_mask;
        }
    }

    /* Avoid dynamic indexing of state_.Y
       It avoids an Intel OpenCL CPU vectorizer bug (as of now, happens with icpx 2026.3 and older). */
    scalar_type
    get_y_element(scalar_type __idx) const
    {
        if constexpr (word_count == 2)
        {
            return (__idx == 0) ? state_.Y[0] : state_.Y[1];
        }
        else // word_count == 4
        {
            return (__idx == 0) ? state_.Y[0] : (__idx == 1) ? state_.Y[1] : (__idx == 2) ? state_.Y[2] : state_.Y[3];
        }
    }

    /* generate_internal() specified for sycl_vec output
       and overload for result portion generation */
    template <unsigned int _N>
    std::enable_if_t<(_N > 0), result_type>
    generate_internal(unsigned int __random_nums)
    {
        if (__random_nums >= _N)
            return operator()();

        result_type __loc_result;
        for (int __elm_count = 0; __elm_count < __random_nums; ++__elm_count)
        {
            ++state_.idx;

            // check if buffer is empty
            if (state_.idx == word_count)
            {
                philox_kernel();
                increase_counter_internal();
                state_.idx = 0;
            }
            __loc_result[__elm_count] = get_y_element(state_.idx);
        }

        return __loc_result;
    }

    /* generate_internal() specified for sycl_vec output */
    template <unsigned int _N>
    std::enable_if_t<(_N > 0), result_type>
    generate_internal()
    {
        result_type __loc_result;
        for (int __elm_count = 0; __elm_count < _N; ++__elm_count)
        {
            ++state_.idx;

            // check if buffer is empty
            if (state_.idx == word_count)
            {
                philox_kernel();
                increase_counter_internal();
                state_.idx = 0;
            }
            __loc_result[__elm_count] = get_y_element(state_.idx);
        }

        return __loc_result;
    }

    /* generate_internal() specified for a scalar output */
    template <unsigned int _N>
    std::enable_if_t<(_N == 0), result_type>
    generate_internal()
    {
        ++state_.idx;
        if (state_.idx == word_count)
        {
            philox_kernel();
            increase_counter_internal();
            state_.idx = 0;
        }

        return get_y_element(state_.idx);
    }

    void
    discard_internal(unsigned long long __z)
    {
        std::uint32_t __available_in_buffer = word_count - 1 - state_.idx;
        if (__z <= __available_in_buffer)
        {
            state_.idx += __z;
        }
        else
        {
            __z -= __available_in_buffer;
            int __tail = __z % word_count;
            if (__tail == 0)
            {
                increase_counter_internal(__z / word_count);
                state_.idx = word_count - 1;
            }
            else
            {
                if (__z > word_count)
                {
                    increase_counter_internal((__z - 1) / word_count);
                }
                philox_kernel();
                increase_counter_internal();
                state_.idx = __tail - 1;
            }
        }
    }

    /* Internal generation Philox kernel */
    void
    philox_kernel()
    {
        if constexpr (word_count == 2)
        {
            scalar_type& __v0 = state_.Y[0];
            scalar_type& __v1 = state_.Y[1];
            __v0 = state_.X[0];
            __v1 = state_.X[1];
            scalar_type __k0 = state_.K[0];
            for (std::size_t __i = 0; __i < round_count; ++__i)
            {
                auto [__hi0, __lo0] = mulhilo(__v0, multipliers[0]);
                __v0 = __hi0 ^ __k0 ^ __v1;
                __v1 = __lo0;
                __k0 = (__k0 + round_consts[0]) & in_mask;
            }
        }
        else if constexpr (word_count == 4)
        {
            scalar_type& __v0 = state_.Y[2];
            scalar_type& __v1 = state_.Y[1];
            scalar_type& __v2 = state_.Y[0];
            scalar_type& __v3 = state_.Y[3];

            // permute __x to V
            __v2 = state_.X[0];
            __v1 = state_.X[1];
            __v0 = state_.X[2];
            __v3 = state_.X[3];
            scalar_type __k0 = state_.K[0];
            scalar_type __k1 = state_.K[1];
            for (std::size_t __i = 0; __i < round_count; ++__i)
            {
                auto [__hi0, __lo0] = mulhilo(__v0, multipliers[0]);
                auto [__hi1, __lo1] = mulhilo(__v2, multipliers[1]);
                __v2 = __hi0 ^ __v1 ^ __k0;
                __v1 = __lo0;
                __v0 = __hi1 ^ __v3 ^ __k1;
                __v3 = __lo1;
                __k0 = (__k0 + round_consts[0]) & in_mask;
                __k1 = (__k1 + round_consts[1]) & in_mask;
            }
        }
    }

    /* Returns the word_size high and word_size low
       bits of the 2*word_size-bit product of __a and __b */
    static std::pair<scalar_type, scalar_type>
    mulhilo(scalar_type __a, scalar_type __b)
    {
        scalar_type __res_hi, __res_lo;

        /* multiplication fits standard types */
        if constexpr (word_size <= 32)
        {
            std::uint_fast64_t __mult_result = (std::uint_fast64_t)__a * (std::uint_fast64_t)__b;
            __res_hi = __mult_result >> word_size;
            __res_lo = __mult_result;
        }
        /* pen-and-pencil multiplication by 32-bit chunks */
        else if constexpr (word_size > 32)
        {
            constexpr std::size_t __chunk_size = 32;
            __res_lo = __a * __b;

            scalar_type __x0 = __a & __word_mask<__chunk_size>;
            scalar_type __x1 = __a >> __chunk_size;
            scalar_type __y0 = __b & __word_mask<__chunk_size>;
            scalar_type __y1 = __b >> __chunk_size;

            /* alias partial products to chunk variables to reduce register pressure */
            scalar_type __p00;
            scalar_type& __p01 = __x0;
            scalar_type& __p10 = __y0;
            scalar_type& __p11 = __x1;

            /* calculate parts of the final multiplication result */
            __p00 = __x0 * __y0;
            __p01 = __x0 * __y1;
            __p10 = __x1 * __y0;
            __p11 = __x1 * __y1;

            /* addition of three 32-bit values to get the carry for the hi part */
            scalar_type& __carry_hi = __y1;
            __carry_hi =
                ((__p10 & __word_mask<__chunk_size>)+(__p00 >> __chunk_size) + (__p01 & __word_mask<__chunk_size>)) >>
                __chunk_size;

            /* 64-bit product + two 32-bit values + carry from the lo part */
            __res_hi = (__p11 + (__p01 >> __chunk_size) + (__p10 >> __chunk_size) + __carry_hi);

            /* for w!=64 the result should be concatenated with the lo part */
            __res_hi =
                (word_size == std::numeric_limits<scalar_type>::digits)
                    ? __res_hi
                    : __res_hi << (std::numeric_limits<scalar_type>::digits - word_size) | (__res_lo >> word_size);
        }

        return {__res_hi & in_mask, __res_lo & in_mask};
    }
};

template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
std::basic_ostream<__CharT, __Traits>&
operator<<(std::basic_ostream<__CharT, __Traits>& __os,
           const philox_engine<__UIntType, __w, __n, __r, __consts...>& __engine)
{
    oneapi::dpl::internal::save_stream_flags<__CharT, __Traits> __flags(__os);

    __os.setf(std::ios_base::dec | std::ios_base::left);
    __CharT __sp = __os.widen(' ');
    __os.fill(__sp);

    for (auto __k_elm : __engine.state_.K)
    {
        __os << __k_elm << __sp;
    }
    for (auto __x_elm : __engine.state_.X)
    {
        __os << __x_elm << __sp;
    }
    __os << __engine.state_.idx;

    return __os;
}

template <typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
const sycl::stream&
operator<<(const sycl::stream& __os, const philox_engine<__UIntType, __w, __n, __r, __consts...>& __engine)
{
    for (auto __k_elm : __engine.state_.K)
    {
        __os << __k_elm << ' ';
    }
    for (auto __x_elm : __engine.state_.X)
    {
        __os << __x_elm << ' ';
    }
    __os << __engine.state_.idx;

    return __os;
}

template <typename __CharT, typename __Traits, typename __UIntType, std::size_t __w, std::size_t __n, std::size_t __r,
          oneapi::dpl::internal::element_type_t<__UIntType>... __consts>
std::basic_istream<__CharT, __Traits>&
operator>>(std::basic_istream<__CharT, __Traits>& __is, philox_engine<__UIntType, __w, __n, __r, __consts...>& __engine)
{
    oneapi::dpl::internal::save_stream_flags<__CharT, __Traits> __flags(__is);

    __is.setf(std::ios_base::dec);

    /* Number of elements in the state (K, X and idx) */
    constexpr std::size_t __state_size = __n / 2 + __n + 1;

    std::array<oneapi::dpl::internal::element_type_t<__UIntType>, __state_size> __tmp_inp;
    for (std::size_t __i = 0; __i < __state_size; ++__i)
    {
        __is >> __tmp_inp[__i];
    }

    if (!__is.fail())
    {
        int __inp_itr = 0;
        for (std::size_t __i = 0; __i < __n / 2; ++__i, ++__inp_itr)
        {
            __engine.state_.K[__i] = __tmp_inp[__inp_itr];
        }
        for (std::size_t __i = 0; __i < __n; ++__i, ++__inp_itr)
        {
            __engine.state_.X[__i] = __tmp_inp[__inp_itr];
        }
        __engine.state_.idx = __tmp_inp[__inp_itr];

        /* Counter is incremented right after the generation of Yi - to restore the unused sequence Yi, the counter has to be decremented */
        if (__engine.state_.idx != __n - 1)
        {
            __engine.decrease_counter_internal();
            /* setup Yi */
            __engine.philox_kernel();
        }
    }

    return __is;
}

} // namespace dpl
} // namespace oneapi

#endif //_ONEDPL_PHILOX_ENGINE_H
