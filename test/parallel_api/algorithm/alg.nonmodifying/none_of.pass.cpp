// -*- C++ -*-
//===-- none_of.pass.cpp --------------------------------------------------===//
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

#include <type_traits>

/*
  TODO: consider implementing the following tests for a better code coverage
  - correctness
  - bad input argument (if applicable)
  - data corruption around/of input and output
  - correctly work with nested parallelism
  - check that algorithm does not require anything more than is described in its requirements section
*/

using namespace TestUtils;

template <typename T>
struct test_none_of
{
    template <typename ExecutionPolicy, typename Iterator, typename Predicate>
    void
    operator()(ExecutionPolicy&& exec, Iterator begin, Iterator end, Predicate pred, bool expected)
    {
        auto actualr = std::none_of(std::forward<ExecutionPolicy>(exec), begin, end, pred);
        EXPECT_EQ(expected, actualr, "result for none_of");
    }
};

template <template <std::size_t> class Invoke, typename T>
void
test_size(std::size_t n, size_t bits)
{
    // Sequence of odd values
    Sequence<T> in(n, [n, bits](size_t) { return T(2 * HashBits(n, bits - 1) ^ 1); });

    // Even value, or false when T is bool.
    T spike = 0;
    if constexpr (!std::is_same_v<T, bool>)
        spike = 2 * HashBits(n, bits - 1);

    Invoke<0>()(test_none_of<T>(), in.begin(), in.end(), is_equal_to<T>(spike), true);
    Invoke<1>()(test_none_of<T>(), in.cbegin(), in.cend(), is_equal_to<T>(spike), true);
    if (n > 0)
    {
        // A single hit in the last element
        const T last = in[n - 1];
        in[n - 1] = spike;
        Invoke<6>()(test_none_of<T>(), in.begin(), in.end(), is_equal_to<T>(spike), false);
        in[n - 1] = last;

        // Sprinkle in a hit
        in[2 * n / 3] = spike;
        Invoke<2>()(test_none_of<T>(), in.begin(), in.end(), is_equal_to<T>(spike), false);
        Invoke<3>()(test_none_of<T>(), in.cbegin(), in.cend(), is_equal_to<T>(spike), false);

        // Sprinkle in a few more hits
        in[n / 3] = spike;
        in[n / 2] = spike;
        Invoke<4>()(test_none_of<T>(), in.begin(), in.end(), is_equal_to<T>(spike), false);
        Invoke<5>()(test_none_of<T>(), in.cbegin(), in.cend(), is_equal_to<T>(spike), false);
    }
}

template <typename T>
void
test(size_t bits)
{
    for (size_t n = 0; n <= 100000; n = n <= 16 ? n + 1 : size_t(3.1415 * n))
        test_size<invoke_on_all_policies, T>(n, bits);
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    // Exceeds the single work-group path of the SYCL backend; too slow to run on host policies
    for (std::size_t n : find_test_device_sizes)
        test_size<invoke_on_all_hetero_policies, T>(n, bits);
#endif
}

struct test_non_const
{
    template <typename Policy, typename Iterator>
    void
    operator()(Policy&& exec, Iterator iter)
    {
        TestUtils::IsEven<float64_t> is_even;
        none_of(std::forward<Policy>(exec), iter, iter, non_const(is_even));
    }
};

int
main()
{
    test<std::int32_t>(8 * sizeof(std::int32_t));
    test<std::uint16_t>(8 * sizeof(std::uint16_t));
    test<float64_t>(53);
    test<bool>(1);
    test_algo_basic_single<std::int32_t>(run_for_rnd_fw<test_non_const>());

    return done();
}
