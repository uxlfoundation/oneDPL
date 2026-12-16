// -*- C++ -*-
//===-- find.pass.cpp -----------------------------------------------------===//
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

// Tests for find
#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)

#include "support/utils.h"

using namespace TestUtils;

template <typename T>
struct test_find
{
    template <typename Policy, typename Iterator, typename Value>
    void
    operator()(Policy&& exec, Iterator first, Iterator last, Value value)
    {
        auto i = ::std::find(first, last, value);
        auto j = find(std::forward<Policy>(exec), first, last, value);
        EXPECT_TRUE(i == j, "wrong return value from find");
    }
};

template <template <std::size_t> class Invoke, typename T, typename Value, typename Hit, typename Miss>
void
test_size(std::size_t n, Value value, Hit hit, Miss miss)
{
    Sequence<T> in(n, [&](size_t k) -> T { return miss(n ^ k); });
    // A single match in the last element
    if (n > 0)
    {
        in[n - 1] = hit(n ^ (n - 1));
        Invoke<2>()(test_find<T>(), in.begin(), in.end(), value);
        in[n - 1] = miss(n ^ (n - 1));
    }
    // Try different find positions, including not found.
    // By going backwards, we can add extra matches that are *not* supposed to be found.
    // The decreasing exponential gives us O(n) total work for the loop since each find takes O(m) time.
    for (size_t m = n; m > 0; m *= 0.6)
    {
        if (m < n)
            in[m] = hit(n ^ m);
        Invoke<0>()(test_find<T>(), in.begin(), in.end(), value);
        Invoke<1>()(test_find<T>(), in.cbegin(), in.cend(), value);
    }
}

template <typename T, typename Value, typename Hit, typename Miss>
void
test(Value value, Hit hit, Miss miss)
{
    // Try sequences of various lengths.
    for (size_t n = 0; n <= 100000; n = n <= 16 ? n + 1 : size_t(3.1415 * n))
        test_size<invoke_on_all_policies, T>(n, value, hit, miss);
#if TEST_DPCPP_BACKEND_PRESENT && !ONEDPL_FPGA_DEVICE
    // Exceeds the single work-group path of the SYCL backend; too slow to run on host policies
    for (std::size_t n : find_test_device_sizes)
        test_size<invoke_on_all_hetero_policies, T>(n, value, hit, miss);
#endif
}

// Type defined for sake of checking that ::std::find works with asymmetric ==.
class Weird
{
    Number value;

  public:
    friend bool
    operator==(Number x, Weird y)
    {
        return x == y.value;
    }
    Weird(std::int32_t val, OddTag) : value(val, OddTag()) {}
};

void test_empty_list_initialization()
{
    std::vector<int> v{3,6,5,4,3,7,8,0,2,4};
    {
        auto it = oneapi::dpl::find(oneapi::dpl::execution::seq, v.begin(), v.end(), {});
        EXPECT_TRUE(it == (v.begin() + 7), "an empty list-initialized value is not found by oneapi::dpl::find with `seq` policy");
    }
    {
        auto it = oneapi::dpl::find(oneapi::dpl::execution::unseq, v.begin(), v.end(), {});
        EXPECT_TRUE(it == (v.begin() + 7), "an empty list-initialized value is not found by oneapi::dpl::find with `unseq` policy");
    }

    {
        std::vector<TestUtils::DefaultInitializedToOne> v_custom{{3},{6},{5},{4},{3},{7},{8},{2},{1},{4}};
        {
            auto it = oneapi::dpl::find(oneapi::dpl::execution::par, v_custom.begin(), v_custom.end(), {});
            EXPECT_TRUE(it == (v_custom.begin() + 8), "an empty list-initialized value is not found by oneapi::dpl::find with `par` policy");
        }
        {
            auto it = oneapi::dpl::find(oneapi::dpl::execution::par_unseq, v_custom.begin(), v_custom.end(), {});
            EXPECT_TRUE(it == (v_custom.begin() + 8), "an empty list-initialized value is not found by oneapi::dpl::find with `par_unseq` policy");
        }
    }
#if TEST_DPCPP_BACKEND_PRESENT
    sycl::buffer<int> buf(v);
    auto it = oneapi::dpl::find(oneapi::dpl::execution::dpcpp_default, oneapi::dpl::begin(buf), oneapi::dpl::end(buf), {});
    EXPECT_TRUE(it.get_idx() == 7, "an empty list-initialized value is not found by oneapi::dpl::find with `device_policy` policy");
#endif
}

int
main()
{
    // Note that the "hit" and "miss" functions here avoid overflow issues.
#if !TEST_DPCPP_BACKEND_PRESENT
    test<Number>(Weird(42, OddTag()), [](std::int32_t) { return Number(42, OddTag()); }, // hit
                 [](std::int32_t j) { return Number(j == 42 ? 0 : j, OddTag()); });      // miss
#endif

    // Test with value that is equal to two different bit patterns (-0.0 and 0.0)
    test<float32_t>(-0.0, [](std::int32_t j) { return j & 1 ? 0.0 : -0.0; }, // hit
                    [](std::int32_t j) { return j == 0 ? ~j : j; });         // miss

    test_empty_list_initialization();

    return done();
}
