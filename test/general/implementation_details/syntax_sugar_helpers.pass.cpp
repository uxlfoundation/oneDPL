// -*- C++ -*-
//===------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===------------------------------------------------------===//

#include "support/test_config.h"
#include "support/utils.h"
#include <type_traits>
#include <utility>
#include <cstddef>

#include <oneapi/dpl/execution> // __returns / __constrained

namespace dpl_impl
{
    using oneapi::dpl::__internal::__returns;
    using oneapi::dpl::__internal::__constrained;
}

namespace test_sfinae_helpers
{
template <typename... Args>
struct is_foo_invocable : std::false_type {};

template <typename... Args>
struct is_foo_invocable<std::void_t<decltype(foo(std::declval<Args>()...))>, Args...>
    : std::true_type {};

template <typename... Args>
constexpr bool is_foo_invocable_v = is_foo_invocable<void, Args...>::value;

namespace test_basics
{
    struct Type0 {};
    static_assert(std::is_same_v<dpl_impl::__returns<const int&, bool, int, void>, const int&>);
    static_assert(std::is_same_v<dpl_impl::__returns<Type0, void, void>, Type0>);

    using well_formed_1 = dpl_impl::__constrained<std::true_type>;
    using well_formed_2 = dpl_impl::__constrained<std::is_integral<int>, std::negation<std::false_type>>;

    // Checking __constrained to be ill-formed requires a SFINAE wrapper
    template <typename...>
    struct is_constrained_valid : std::false_type {};

    template <typename... Conditions>
    struct is_constrained_valid<std::void_t<dpl_impl::__constrained<Conditions...>>, Conditions...>
        : std::true_type {};

    template <typename... Conditions>
    constexpr bool is_constrained_valid_v = is_constrained_valid<void, Conditions...>::value;

    static_assert(!is_constrained_valid_v<std::false_type>);
    static_assert(!is_constrained_valid_v<std::true_type, std::false_type>);
    static_assert(!is_constrained_valid_v<std::is_integral<int&>, std::is_integral<int>>);
}

namespace test_single_condition
{
    struct Type1 { int value; };

    template <typename T>
    constexpr dpl_impl::__returns<Type1, dpl_impl::__constrained<std::is_integral<T>>>
    foo(T val) { return Type1{val}; }

    static_assert(std::is_same_v<decltype(foo(0)), Type1>, "return type must be exactly Type1");
    static_assert(foo(19 + 20).value == 39, "foo must be viable for an integral argument");
    static_assert(!is_foo_invocable_v<int*>, "foo must not be viable for a non-integral argument");
}

namespace test_dependent_conditions
{
    template <typename T, typename = void>
    struct has_value_type : std::false_type {};

    template <typename T>
    struct has_value_type<T, std::void_t<typename T::value_type>> : std::true_type {};

    // Dependent condition: deliberately made ill-formed if T has no value_type.
    // It must be a type, not an alias - otherwise, T::value_type would be immediately instantiated
    template <typename T>
    struct has_integral_value_type : std::is_integral<typename T::value_type> {};

    template <typename T>
    constexpr dpl_impl::__returns<int, dpl_impl::__constrained<has_value_type<T>, has_integral_value_type<T>>>
    foo(T) { return 1; }

    struct WithIntValueType { using value_type = int; };
    struct WithPtrValueType { using value_type = int*; };
    struct WithoutValueType {};

    static_assert(is_foo_invocable_v<WithIntValueType>, "foo must be viable for types with integral value_type");
    static_assert(!is_foo_invocable_v<WithPtrValueType>, "foo must not be viable for types with non-integral value_type");
    static_assert(!is_foo_invocable_v<WithoutValueType>, "foo must not be viable for types without value_type");
}

namespace test_selection // checks both possible redefinition and overload selection
{
    // Viable only when T1 is integral
    template <typename T1, typename T2>
    constexpr dpl_impl::__returns<T2, dpl_impl::__constrained<std::is_integral<T1>>>
    foo(T1, T2) { return T2{1}; }

    // Viable only when T2 is not integral
    template <typename T1, typename T2>
    constexpr dpl_impl::__returns<T2, dpl_impl::__constrained<std::negation<std::is_integral<T1>>>>
    foo(T1, T2) { return T2{2}; }

    static_assert(foo(short{}, int{}) == 1, "Overload 1 not selected for an integral argument");
    static_assert(foo(float{}, int{}) == 2, "Overload 2 not selected for a floating argument");
}

namespace test_multiple_conditions
{
    template <typename T1, typename T2, typename T3>
    constexpr dpl_impl::__returns<int,
        dpl_impl::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<T1>>,
                                std::is_integral<T2>, std::is_integral<T3>>>
    foo(T1&&, T2, T3) { return 1; }

    template <typename T1, typename T2, typename T3>
    constexpr dpl_impl::__returns<int,
        dpl_impl::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<T1>>,
                                std::is_integral<T2>, std::negation<std::is_integral<T3>>>>
    foo(T1&&, T2, T3) { return 2; }

    // Check that a correct overload is selected
    static_assert(foo(oneapi::dpl::execution::seq, std::size_t{}, std::size_t{}) == 1);
    static_assert(foo(oneapi::dpl::execution::par, std::size_t{}, (int*)nullptr) == 2);

    // Check that incorrect arguments do not pass
    static_assert(!is_foo_invocable_v<int, int, double>, "the first argument must be an execution policy");
    static_assert(!is_foo_invocable_v<oneapi::dpl::execution::parallel_policy, double, int>,
                  "the second argument must be an integral");
}
} // test_sfinae_helpers

int main()
{
    return TestUtils::done();
}
