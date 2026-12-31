// -*- C++ -*-
//===----------------------------------------------------------------------===//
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

#include <oneapi/dpl/execution>

#if _ENABLE_RANGES_TESTING
#include <oneapi/dpl/ranges>
#endif

#include "support/utils.h"
#include "support/utils_invoke.h" // CLONE_TEST_POLICY_IDX

#include <numeric> // std::accumulate, std::inner_product
#include <iostream>

#if _ENABLE_RANGES_TESTING
template <typename Policy>
void
test_impl(Policy&& exec)
{
    constexpr int max_n = 10;
    int data[max_n] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    auto pred1 = TestUtils::Pow2<int>();

    auto res1 = -1, res2 = -1, res3 = -1, res4 = -1, res5 = -1;
    {
        sycl::buffer<int> A(data, sycl::range<1>(max_n));

        auto view = oneapi::dpl::experimental::ranges::all_view<int, sycl::access::mode::read>(A);

        res1 = oneapi::dpl::experimental::ranges::transform_reduce(CLONE_TEST_POLICY_IDX(exec, 0), A, view, 0);
        res2 = oneapi::dpl::experimental::ranges::transform_reduce(CLONE_TEST_POLICY_IDX(exec, 1), view, A, 0, std::plus<int>(), std::multiplies<int>());
        res3 = oneapi::dpl::experimental::ranges::transform_reduce(CLONE_TEST_POLICY_IDX(exec, 2), view, 0, std::plus<int>(), pred1);
        // Both ranges are all_view, which satisfies the C++20 range concepts
        res4 = oneapi::dpl::experimental::ranges::transform_reduce(CLONE_TEST_POLICY_IDX(exec, 3), view, view, 0, std::plus<int>(), std::multiplies<int>());

        // A oneDPL adaptor over all_view
        auto squares = view | oneapi::dpl::experimental::ranges::views::transform(pred1);
        res5 = oneapi::dpl::experimental::ranges::transform_reduce(CLONE_TEST_POLICY_IDX(exec, 4), squares, squares, 0, std::plus<int>(), std::multiplies<int>());
    }

    //check result
    auto expected1 = std::inner_product(data, data + max_n, data, 0);
    auto expected2 = std::inner_product(data, data + max_n, data, 0, std::plus<int>(), std::multiplies<int>());

    //the name nano::ranges::views::all is not injected into oneapi::dpl::experimental::ranges namespace
    auto data_view = __nanorange::nano::views::all(data) | oneapi::dpl::experimental::ranges::views::transform(pred1);
    auto expected3 = std::accumulate(data_view.begin(), data_view.end(), 0);

    EXPECT_EQ(expected1, res1, "wrong effect from transform_reduce1 with sycl ranges");
    EXPECT_EQ(expected2, res2, "wrong effect from transform_reduce2 with sycl ranges");
    EXPECT_EQ(expected3, res3, "wrong effect from transform_reduce3 with sycl ranges");
    EXPECT_EQ(expected2, res4, "wrong effect from transform_reduce with two all_view");

    auto expected5 = std::inner_product(data_view.begin(), data_view.end(), data_view.begin(), 0);
    EXPECT_EQ(expected5, res5, "wrong effect from transform_reduce with oneDPL adaptors over all_view");
}
#endif // _ENABLE_RANGES_TESTING

std::int32_t
main()
{
#if _ENABLE_RANGES_TESTING

    auto policy = TestUtils::get_dpcpp_test_policy();
    test_impl(policy);

#if TEST_CHECK_COMPILATION_WITH_DIFF_POLICY_VAL_CATEGORY
    TestUtils::check_compilation(policy, [](auto&& policy) { test_impl(std::forward<decltype(policy)>(policy)); });
#endif
#endif //_ENABLE_RANGES_TESTING

    return TestUtils::done(_ENABLE_RANGES_TESTING);
}
