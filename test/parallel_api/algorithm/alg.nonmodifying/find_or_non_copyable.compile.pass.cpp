// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(algorithm)

#include "support/utils.h"

#include <type_traits>

// Early-exit algorithms over elements the implementation may not copy: they are read in place. The copy operations
// are deleted, so any copy of an element fails to compile. Compilation is all that is checked; nothing is executed.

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

struct test_non_copyable
{
    template <typename Policy>
    void
    operator()(Policy&& exec) const
    {
        NonCopyable* first = nullptr;
        NonCopyable* last = nullptr;
        NonCopyable* first2 = nullptr;

        oneapi::dpl::find_if(CLONE_TEST_POLICY_IDX(exec, 0), first, last, GreaterThan{100});
        oneapi::dpl::any_of(CLONE_TEST_POLICY_IDX(exec, 1), first, last, GreaterThan{100});
        oneapi::dpl::mismatch(CLONE_TEST_POLICY_IDX(exec, 2), first, last, first2, EqualV{});
        oneapi::dpl::adjacent_find(CLONE_TEST_POLICY_IDX(exec, 3), first, last, EqualV{});
        oneapi::dpl::is_sorted_until(CLONE_TEST_POLICY_IDX(exec, 4), first, last, LessV{});
    }
};

int
main()
{
#if !TEST_ONLY_HETERO_POLICIES
    TestUtils::check_compilation(oneapi::dpl::execution::seq, test_non_copyable{});
    TestUtils::check_compilation(oneapi::dpl::execution::unseq, test_non_copyable{});
    TestUtils::check_compilation(oneapi::dpl::execution::par, test_non_copyable{});
    TestUtils::check_compilation(oneapi::dpl::execution::par_unseq, test_non_copyable{});
#endif

#if TEST_DPCPP_BACKEND_PRESENT
    TestUtils::check_compilation(TestUtils::get_dpcpp_test_policy(), test_non_copyable{});
#endif

    return TestUtils::done();
}
