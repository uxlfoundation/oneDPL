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

#include "support/utils_sort.h" // Umbrella for all needed headers

template <typename T>
struct test_non_const
{
    template <typename Policy, typename Iterator>
    void
    operator()(Policy&& exec, Iterator iter)
    {
        oneapi::dpl::sort(std::forward<Policy>(exec), iter, iter, TestUtils::non_const(std::less<T>()));
    }
};

#if TEST_DPCPP_BACKEND_PRESENT
// Orders sized_arith_device_copyable values by their first int
struct SizedValueLess
{
    template <std::size_t Bytes>
    bool
    operator()(const TestUtils::sized_arith_device_copyable<Bytes>& a,
               const TestUtils::sized_arith_device_copyable<Bytes>& b) const
    {
        return a.i[0] < b.i[0];
    }
};
#endif // TEST_DPCPP_BACKEND_PRESENT

int main()
{
    SortTestConfig cfg;
    cfg.is_stable = false;
    cfg.test_usm_shared = true;
    std::vector<std::size_t> sizes = test_sizes(TestUtils::max_n);

#if !TEST_ONLY_HETERO_POLICIES
    test_sort<TestUtils::float32_t>(SortTestConfig{cfg, "float, host, custom greater"}, sizes, Host{},
                                    Converter<TestUtils::float32_t>{}, ConstGreater{});
    test_sort<std::uint16_t>(SortTestConfig{cfg, "uint16_t, host, non-const custom less"}, sizes, Host{},
                                     Converter<std::uint16_t>{}, NonConstLess{});

    test_sort<ParanoidKey>(SortTestConfig{cfg, "ParanoidKey, host"}, sizes, Host{},
                           [](size_t k, size_t val) { return ParanoidKey(k, val, TestUtils::OddTag()); },
                           KeyCompare(TestUtils::OddTag()));

    TestUtils::test_algo_basic_single<std::int32_t>(TestUtils::run_for_rnd<test_non_const<std::int32_t>>());
#endif

#if TEST_DPCPP_BACKEND_PRESENT
    // A non-trivially-copyable value type large enough to make the local memory a limit of the merge sort work-group size
    using SizedValueType256 = TestUtils::sized_arith_device_copyable<256>;
    test_sort<SizedValueType256>(SortTestConfig{cfg, "sized_arith_device_copyable<256>, device, custom less"}, sizes,
                                 Device<4>{}, [](size_t, size_t val) { return SizedValueType256(static_cast<int>(val)); },
                                 SizedValueLess{});

    test_sort<TestUtils::float32_t>(SortTestConfig{cfg, "float, device, custom greater"}, sizes, Device<0>{},
                                    Converter<TestUtils::float32_t>{}, ConstGreater{});
    test_sort<std::uint16_t>(SortTestConfig{cfg, "uint16_t, device, non-const custom less"}, sizes, Device<1>{},
                             Converter<std::uint16_t>{}, NonConstLess{});

    // A comparator that needs many registers, which may not fit a work-group of the largest size of the device
    test_sort<std::int32_t>(SortTestConfig{cfg, "int32_t, device, register-heavy less"}, sizes, Device<3>{},
                            Converter<std::int32_t>{}, TestUtils::register_heavy<std::less<std::int32_t>>{});

    // Check radix-sort with to have a higher chance to hit synchronization issues if any
    sizes.push_back(8'000'000);
    test_sort<std::int32_t>(SortTestConfig{cfg, "int32_t, device, std::less"}, sizes, Device<2>{},
                            Converter<std::int32_t>{}, std::less{});
#if __SYCL_UNNAMED_LAMBDA__
    // Test potentially clashing naming for radix sort descending / ascending with minimal timing impact
    test_default_name_gen(SortTestConfig{cfg, "default name generation"});
#endif
#endif // TEST_DPCPP_BACKEND_PRESENT

    return TestUtils::done();
}
