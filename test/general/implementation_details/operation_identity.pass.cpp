// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Checks of the identity rules of P3732R2 (section 3.2) in oneapi::dpl::__internal: a run-time identity, the member
// operation_identity of the operation object, otherwise a compile-time one, the variable template operation_identity of
// the operation type; of the identity the backends take, only the one of the reduction of a range algorithm
// (__reduction_with_identity), not the one of an operation of a C++17 algorithm; and of the identity the code using the
// SYCL group algorithms takes with them.

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)
#include _PSTL_TEST_HEADER(functional)

#include <cmath>      // for std::signbit
#include <functional> // for std::plus, std::multiplies

#include "support/utils.h"

namespace dpl_internal = oneapi::dpl::__internal;

// An operation with a compile-time identity, as P3732R2 sketches it for std::plus
struct plus_with_compile_identity
{
    template <typename T>
    static constexpr T operation_identity = T(0);

    template <typename T>
    T
    operator()(T a, T b) const
    {
        return a + b;
    }
};

// A static data member is a run-time identity too: the expression op.operation_identity is well-formed
struct max_with_static_identity
{
    static constexpr int operation_identity = -100;

    int
    operator()(int a, int b) const
    {
        return a < b ? b : a;
    }
};

// A member function named operation_identity is not an identity
struct op_with_identity_function
{
    int
    operation_identity() const
    {
        return 0;
    }
    int
    operator()(int a, int b) const
    {
        return a + b;
    }
};

// A data member of another name is not an identity, e.g. one named identity
struct op_with_identity_member
{
    int identity = 1000;

    int
    operator()(int a, int b) const
    {
        return a + b;
    }
};

// A private member is not an identity
class op_with_private_identity
{
    int operation_identity = 0;

  public:
    int
    operator()(int a, int b) const
    {
        return a + b + operation_identity;
    }
};

static_assert(!dpl_internal::__has_runtime_identity<plus_with_compile_identity>::value);
static_assert(dpl_internal::__has_compile_identity<plus_with_compile_identity, float>::value);
static_assert(dpl_internal::__has_runtime_identity<max_with_static_identity>::value);
static_assert(!dpl_internal::__has_compile_identity<max_with_static_identity, int>::value);
static_assert(!dpl_internal::__has_operation_identity_v<std::plus<>, int>, "std::plus has no identity of P3732R2");
static_assert(!dpl_internal::__has_runtime_identity<op_with_identity_function>::value);
static_assert(!dpl_internal::__has_operation_identity_v<op_with_identity_function, int>);
static_assert(!dpl_internal::__has_operation_identity_v<op_with_identity_member, int>);
static_assert(!dpl_internal::__has_operation_identity_v<op_with_private_identity, int>);

static_assert(dpl_internal::__operation_identity_value<double>(plus_with_compile_identity{}) == 0.0);
static_assert(dpl_internal::__operation_identity_value<int>(max_with_static_identity{}) == -100);

// The backends take the identity of the reduction of a range algorithm only
using max_reduction = dpl_internal::__reduction_with_identity<max_with_static_identity>;
static_assert(dpl_internal::__has_identity_v<max_reduction, int>);
static_assert(!dpl_internal::__has_identity_v<max_with_static_identity, int>,
              "the identity of an operation of a C++17 algorithm is taken");
static_assert(!dpl_internal::__has_identity_v<dpl_internal::__reduction_with_identity<std::plus<>>, int>);
static_assert(dpl_internal::__identity_value<int>(max_reduction{}) == -100);

// binary_operation is available with the numeric range algorithms
#if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
using plus_binop = oneapi::dpl::binary_operation<std::plus<>, int>;
using plus_reduction = dpl_internal::__reduction_with_identity<plus_binop>;

static_assert(dpl_internal::__has_runtime_identity<plus_binop>::value, "binary_operation has a run-time identity");
static_assert(!dpl_internal::__has_compile_identity<plus_binop, int>::value);
static_assert(dpl_internal::__operation_identity_value<long>(plus_binop{std::plus<>{}, 7}) == 7L);
static_assert(dpl_internal::__has_identity_v<plus_reduction, int>);
static_assert(!dpl_internal::__has_identity_v<plus_binop, int>, "the identity of a C++17 algorithm is taken");
static_assert(dpl_internal::__identity_value<long>(plus_reduction{plus_binop{std::plus<>{}, 7}}) == 7L);
static_assert(std::is_same_v<dpl_internal::__native_binary_op_t<plus_reduction>, std::plus<>>);
#endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

#if TEST_DPCPP_BACKEND_PRESENT
namespace dpl_unseq = oneapi::dpl::unseq_backend;

static_assert(dpl_unseq::__known_or_given_identity<int>(std::multiplies<>{}) == 1, "the known identity");
#    if _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
static_assert(dpl_unseq::__known_or_given_identity<int>(plus_reduction{plus_binop{std::plus<>{}, 0}}) == 0,
              "the given identity");
static_assert(dpl_unseq::__known_or_given_identity<int>(plus_binop{std::plus<>{}, 1000}) == 0,
              "the identity given with the operation of a C++17 algorithm is taken");
#    endif // _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
#endif // TEST_DPCPP_BACKEND_PRESENT

int
main()
{
    bool bProcessed = false;

#if TEST_DPCPP_BACKEND_PRESENT && _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT
    // The identity given with the reduction of a range algorithm is taken: -0.0f, unlike the known identity 0.0f of
    // floating-point addition
    const oneapi::dpl::binary_operation<std::plus<>, float> plus_negative_zero{std::plus<>{}, -0.0f};
    const dpl_internal::__reduction_with_identity<oneapi::dpl::binary_operation<std::plus<>, float>> reduction{
        plus_negative_zero};
    EXPECT_TRUE(std::signbit(dpl_unseq::__known_or_given_identity<float>(reduction)),
                "the identity given with binary_operation is not taken");
    EXPECT_TRUE(!std::signbit(dpl_unseq::__known_or_given_identity<float>(plus_negative_zero)),
                "the identity given with the operation of a C++17 algorithm is taken");
    EXPECT_TRUE(!std::signbit(dpl_unseq::__known_or_given_identity<float>(std::plus<>{})),
                "the known identity of std::plus is not taken");
    bProcessed = true;
#endif // TEST_DPCPP_BACKEND_PRESENT && _ONEDPL_CPP20_NUMERIC_RANGE_ALGORITHMS_PRESENT

    return TestUtils::done(bProcessed);
}
