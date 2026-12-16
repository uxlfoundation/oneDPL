// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)

#include "support/utils.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <new>
#include <type_traits>
#include <vector>

// Early-exit algorithms over elements the implementation may not copy: they are read in place. The copy operations
// are deleted, so any copy of an element fails to compile.

#if TEST_DPCPP_BACKEND_PRESENT
struct NonCopyable
{
    int v = 0;

    NonCopyable(int x) : v(x) {}
    NonCopyable(const NonCopyable&) = delete;
    NonCopyable&
    operator=(const NonCopyable&) = delete;
};
static_assert(!std::is_copy_constructible_v<NonCopyable>);

struct GreaterThan
{
    int bound;
    bool
    operator()(const NonCopyable& x) const
    {
        return x.v > bound;
    }
};

struct EqualV
{
    bool
    operator()(const NonCopyable& a, const NonCopyable& b) const
    {
        return a.v == b.v;
    }
};

struct LessV
{
    bool
    operator()(const NonCopyable& a, const NonCopyable& b) const
    {
        return a.v < b.v;
    }
};

template <int call_id>
auto
policy(sycl::queue& q)
{
    return TestUtils::make_device_policy<TestUtils::unique_kernel_name<class NonCopyableTest, call_id>>(q);
}

NonCopyable*
make_device_sequence(sycl::queue& q, const std::vector<int>& values)
{
    NonCopyable* d = sycl::malloc_shared<NonCopyable>(values.size(), q);
    for (std::size_t i = 0; i < values.size(); ++i)
        new (d + i) NonCopyable(values[i]);
    return d;
}

void
test_size(sycl::queue& q, std::size_t n, std::size_t needle)
{
    std::vector<int> a(n), sorted(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        a[i] = int(i % 64);
        sorted[i] = int(i);
    }
    if (needle < n)
    {
        a[needle] = 1000;
        // adjacent_find matches a[needle - 1] == a[needle]; is_sorted_until breaks at needle
        if (needle > 0)
            a[needle - 1] = 1000;
        sorted[needle] = -1;
    }

    NonCopyable* d_a = make_device_sequence(q, a);
    NonCopyable* d_b = make_device_sequence(q, a);
    NonCopyable* d_sorted = make_device_sequence(q, sorted);

    auto res_find = oneapi::dpl::find_if(policy<0>(q), d_a, d_a + n, GreaterThan{100});
    auto exp_find = std::find_if(a.begin(), a.end(), [](int x) { return x > 100; });
    EXPECT_EQ(exp_find - a.begin(), res_find - d_a, "wrong result from find_if");

    bool res_any = oneapi::dpl::any_of(policy<1>(q), d_a, d_a + n, GreaterThan{100});
    EXPECT_EQ(needle < n, res_any, "wrong result from any_of");

    auto res_mismatch = oneapi::dpl::mismatch(policy<2>(q), d_a, d_a + n, d_b, EqualV{});
    EXPECT_EQ(std::ptrdiff_t(n), res_mismatch.first - d_a, "wrong result from mismatch");

    auto res_adj = oneapi::dpl::adjacent_find(policy<3>(q), d_a, d_a + n, EqualV{});
    auto exp_adj = std::adjacent_find(a.begin(), a.end());
    EXPECT_EQ(exp_adj - a.begin(), res_adj - d_a, "wrong result from adjacent_find");

    auto res_sorted = oneapi::dpl::is_sorted_until(policy<4>(q), d_sorted, d_sorted + n, LessV{});
    auto exp_sorted = std::is_sorted_until(sorted.begin(), sorted.end());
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
    std::vector<std::size_t> sizes = {2, 7, 1000};
    // These exceed the single work-group threshold, so the vectorized search runs
    sizes.insert(sizes.end(), std::begin(TestUtils::find_test_device_sizes),
                 std::end(TestUtils::find_test_device_sizes));
    for (std::size_t n : sizes)
    {
        for (std::size_t needle : {std::size_t(0), n / 2, n - 1, n})
            test_size(q, n, needle);
    }
#endif // TEST_DPCPP_BACKEND_PRESENT

    return TestUtils::done(TEST_DPCPP_BACKEND_PRESENT);
}
