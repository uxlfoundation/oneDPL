// -*- C++ -*-
//===-- find_or_non_trivially_copyable.pass.cpp ---------------------------===//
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

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

// Early-exit algorithms over elements the implementation may not copy: they are read in place.

#if TEST_DPCPP_BACKEND_PRESENT
struct NonTriviallyCopyable
{
    int v = 0;

    NonTriviallyCopyable() = default;
    NonTriviallyCopyable(int x) : v(x) {}
    NonTriviallyCopyable(const NonTriviallyCopyable& other) : v(other.v) {}
    NonTriviallyCopyable&
    operator=(const NonTriviallyCopyable& other)
    {
        v = other.v;
        return *this;
    }
};
static_assert(!std::is_trivially_copy_constructible_v<NonTriviallyCopyable>);

struct GreaterThan
{
    int bound;
    bool
    operator()(const NonTriviallyCopyable& x) const
    {
        return x.v > bound;
    }
};

struct EqualV
{
    bool
    operator()(const NonTriviallyCopyable& a, const NonTriviallyCopyable& b) const
    {
        return a.v == b.v;
    }
};

struct LessV
{
    bool
    operator()(const NonTriviallyCopyable& a, const NonTriviallyCopyable& b) const
    {
        return a.v < b.v;
    }
};

template <int call_id>
auto
policy(sycl::queue& q)
{
    return TestUtils::make_device_policy<TestUtils::unique_kernel_name<class NonTriviallyCopyableTest, call_id>>(q);
}

void
test_size(sycl::queue& q, std::size_t n, std::size_t needle)
{
    using T = NonTriviallyCopyable;
    std::vector<T> a(n), b(n), sorted(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        a[i] = T(int(i % 64));
        b[i] = a[i];
        sorted[i] = T(int(i));
    }
    if (needle < n)
    {
        a[needle] = T(1000);
        // adjacent_find matches a[needle - 1] == a[needle]; is_sorted_until breaks at needle
        if (needle > 0)
            a[needle - 1] = T(1000);
        sorted[needle] = T(-1);
    }

    T* d_a = sycl::malloc_shared<T>(n, q);
    T* d_b = sycl::malloc_shared<T>(n, q);
    T* d_sorted = sycl::malloc_shared<T>(n, q);
    std::copy(a.begin(), a.end(), d_a);
    std::copy(b.begin(), b.end(), d_b);
    std::copy(sorted.begin(), sorted.end(), d_sorted);

    auto res_find = oneapi::dpl::find_if(policy<0>(q), d_a, d_a + n, GreaterThan{100});
    auto exp_find = std::find_if(a.begin(), a.end(), GreaterThan{100});
    EXPECT_EQ(exp_find - a.begin(), res_find - d_a, "wrong result from find_if");

    bool res_any = oneapi::dpl::any_of(policy<1>(q), d_a, d_a + n, GreaterThan{100});
    EXPECT_EQ(needle < n, res_any, "wrong result from any_of");

    auto res_mismatch = oneapi::dpl::mismatch(policy<2>(q), d_a, d_a + n, d_b, EqualV{});
    auto exp_mismatch = std::mismatch(a.begin(), a.end(), b.begin(), EqualV{});
    EXPECT_EQ(exp_mismatch.first - a.begin(), res_mismatch.first - d_a, "wrong result from mismatch");

    auto res_adj = oneapi::dpl::adjacent_find(policy<3>(q), d_a, d_a + n, EqualV{});
    auto exp_adj = std::adjacent_find(a.begin(), a.end(), EqualV{});
    EXPECT_EQ(exp_adj - a.begin(), res_adj - d_a, "wrong result from adjacent_find");

    auto res_sorted = oneapi::dpl::is_sorted_until(policy<4>(q), d_sorted, d_sorted + n, LessV{});
    auto exp_sorted = std::is_sorted_until(sorted.begin(), sorted.end(), LessV{});
    EXPECT_EQ(exp_sorted - sorted.begin(), res_sorted - d_sorted, "wrong result from is_sorted_until");

    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_sorted, q);
}
#endif // TEST_DPCPP_BACKEND_PRESENT

int
main()
{
#if TEST_DPCPP_BACKEND_PRESENT
    sycl::queue q = TestUtils::get_test_queue();
    // The largest size exceeds the single work-group threshold, so the vectorized search runs
    for (std::size_t n : {std::size_t(2), std::size_t(7), std::size_t(1000), std::size_t((1 << 18) + 37)})
    {
        for (std::size_t needle : {std::size_t(0), n / 2, n - 1, n})
            test_size(q, n, needle);
    }
#endif // TEST_DPCPP_BACKEND_PRESENT

    return TestUtils::done(TEST_DPCPP_BACKEND_PRESENT);
}
