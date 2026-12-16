// -*- C++ -*-
//===-- mismatch.pass.cpp -------------------------------------------------===//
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

#include "support/utils.h"

using namespace TestUtils;

template <typename Type>
struct test_mismatch
{
    template <typename Policy, typename Iterator1, typename Iterator2>
    void
    operator()(Policy&& exec, Iterator1 first1, Iterator1 last1, Iterator2 first2)
    {
        using namespace std;
        using T = typename iterator_traits<Iterator1>::value_type;
        {
            const auto expected = ::std::mismatch(first1, last1, first2, ::std::equal_to<T>());
            const auto res4 = mismatch(std::forward<Policy>(exec), first1, last1, first2);
            EXPECT_EQ(expected, res4, "wrong return result from mismatch");
        }
    }
    template <typename Policy, typename Iterator1, typename Iterator2>
    void
    operator()(Policy&& exec, Iterator1 first1, Iterator1 last1, Iterator2 first2, Iterator2 last2)
    {
        using namespace std;
        using T = typename iterator_traits<Iterator1>::value_type;
        {
            const auto expected = mismatch(oneapi::dpl::execution::seq, first1, last1, first2, last2, ::std::equal_to<T>());
            const auto res2 = mismatch(std::forward<Policy>(exec), first1, last1, first2, last2);
            EXPECT_EQ(expected, res2, "wrong return result from mismatch");
        }
    }
};

template <typename Type>
struct test_mismatch_predicate
{
    template <typename Policy, typename Iterator1, typename Iterator2>
    void
    operator()(Policy&& exec, Iterator1 first1, Iterator1 last1, Iterator2 first2)
    {
        using namespace std;
        using T = typename iterator_traits<Iterator1>::value_type;
        {
            const auto expected = ::std::mismatch(first1, last1, first2, ::std::equal_to<T>());
            const auto res3 = mismatch(std::forward<Policy>(exec), first1, last1, first2, std::equal_to<T>());
            EXPECT_EQ(expected, res3, "wrong return result from mismatch with predicate");
        }
    }
    template <typename Policy, typename Iterator1, typename Iterator2>
    void
    operator()(Policy&& exec, Iterator1 first1, Iterator1 last1, Iterator2 first2, Iterator2 last2)
    {
        using namespace std;
        using T = typename iterator_traits<Iterator1>::value_type;
        {
            const auto expected = mismatch(oneapi::dpl::execution::seq, first1, last1, first2, last2, ::std::equal_to<T>());
            const auto res1 = mismatch(std::forward<Policy>(exec), first1, last1, first2, last2, std::equal_to<T>());
            EXPECT_EQ(expected, res1, "wrong return result from mismatch with predicate");
        }
    }
};

template <template <std::size_t> class Invoke, typename T>
void
test_size(std::size_t size)
{
    using namespace std;
    const T val = T(-1);
    Sequence<T> in(size, [](size_t v) -> T { return T(v % 100); });
    {
        Sequence<T> in2(in);
        Invoke<0>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin(), in2.end());
#if !ONEDPL_FPGA_DEVICE
        Invoke<1>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin());
        Invoke<2>()(test_mismatch_predicate<T>(), in.begin(), in.end(), in2.begin(), in2.end());
#endif
        Invoke<3>()(test_mismatch_predicate<T>(), in.begin(), in.end(), in2.begin());

        // A single difference in the last element
        if (size > 0)
        {
            in2[size - 1] = val;
            Invoke<26>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin(), in2.end());
            Invoke<27>()(test_mismatch_predicate<T>(), in.begin(), in.end(), in2.begin());
            in2[size - 1] = in[size - 1];

            // Sequences of different lengths: the search covers the shorter one
            Invoke<28>()(test_mismatch<T>(), in.begin(), in.end() - 1, in2.begin(), in2.end());
            Invoke<29>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin(), in2.end() - 1);
        }

        const size_t min_size = 3;
        if (size > min_size)
        {
            const size_t idx_for_1 = size / min_size;
            in[idx_for_1] = val, in[idx_for_1 + 1] = val, in[idx_for_1 + 2] = val;
            Invoke<4>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin(), in2.end());
            Invoke<5>()(test_mismatch<T>(), in.begin(), in.end(), in2.begin());
            Invoke<6>()(test_mismatch_predicate<T>(), in.begin(), in.end(), in2.begin(), in2.end());
            Invoke<7>()(test_mismatch_predicate<T>(), in.begin(), in.end(), in2.begin());
        }

        const size_t idx_for_2 = 500;
        if (size >= idx_for_2 - 1)
        {
            in2[size / idx_for_2] = val;
            Invoke<8>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());
#if !ONEDPL_FPGA_DEVICE
            Invoke<9>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin());
            Invoke<10>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());
#endif
            Invoke<11>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin());
        }
    }
    {
        Sequence<T> in2(100, [](size_t v) -> T { return T(v); });
        Invoke<12>()(test_mismatch<T>(), in2.begin(), in2.end(), in.begin(), in.end());
        Invoke<13>()(test_mismatch_predicate<T>(), in2.begin(), in2.end(), in.begin(), in.end());
        // We can't call std::mismatch with semantic below when size of second sequence less than size of first sequence
        if (in2.size() <= in.size())
        {
            Invoke<14>()(test_mismatch<T>(), in2.begin(), in2.end(), in.begin());
            Invoke<15>()(test_mismatch_predicate<T>(), in2.begin(), in2.end(), in.begin());
        }

        const size_t idx = 97;
        in2[idx] = val;
        in2[idx + 1] = val;
        Invoke<16>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());
        Invoke<17>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());

        if (in.size() <= in2.size())
        {
            Invoke<18>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin());
            Invoke<19>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin());
        }
    }
    {
        Sequence<T> in2({});
        Invoke<20>()(test_mismatch<T>(), in2.begin(), in2.end(), in.begin(), in.end());
#if !ONEDPL_FPGA_DEVICE
        Invoke<21>()(test_mismatch_predicate<T>(), in2.begin(), in2.end(), in.begin(), in.end());
        Invoke<22>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());
#endif
        Invoke<23>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin(), in2.cend());

        if (in.size() == 0)
        {
            Invoke<24>()(test_mismatch<T>(), in.cbegin(), in.cend(), in2.cbegin());
            Invoke<25>()(test_mismatch_predicate<T>(), in.cbegin(), in.cend(), in2.cbegin());
        }
    }
}

template <typename T>
void
test_mismatch_by_type()
{
    for (size_t size = 0; size <= 100000; size = size <= 16 ? size + 1 : size_t(3.1415 * size))
        test_size<invoke_on_all_policies, T>(size);
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    // Exceeds the single work-group path of the SYCL backend; too slow to run on host policies
    for (std::size_t n : find_test_device_sizes)
        test_size<invoke_on_all_hetero_policies, T>(n);
#endif
}

template <typename T>
struct test_non_const
{
    template <typename Policy, typename FirstIterator, typename SecondInterator>
    void
    operator()(Policy&& exec, FirstIterator first_iter, SecondInterator second_iter)
    {
        mismatch(std::forward<Policy>(exec), first_iter, first_iter, second_iter, second_iter, non_const(std::less<T>()));
    }
};

int
main()
{

    test_mismatch_by_type<std::int32_t>();
#if !ONEDPL_FPGA_DEVICE
    test_mismatch_by_type<float64_t>();
#endif

#if !TEST_DPCPP_BACKEND_PRESENT
    test_mismatch_by_type<Wrapper<std::int32_t>>();
#endif
    test_algo_basic_double<std::int32_t>(run_for_rnd_fw<test_non_const<std::int32_t>>());

    return done();
}
