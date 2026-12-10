// -*- C++ -*-
//===------------------------------------------------------===//
//
// Copyright (C) 2026 UXL Foundation Contributors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===------------------------------------------------------===//

// Checks of oneapi::dpl::__internal::__returns and __constrained, the helpers that attach constraints to the returned
// type of public overloads such as reduce_by_segment: a failed constraint excludes an overload, and the constraints
// stay part of the signature, so overloads that differ only in their constraints are different function templates.

#include "support/test_config.h"

#include _PSTL_TEST_HEADER(execution)

#include <type_traits> // for std::is_same_v, std::is_integral, std::negation, std::void_t, std::true_type, std::false_type, std::decay_t
#include <utility>     // for std::declval

#include "support/utils.h"

namespace dpl_internal = oneapi::dpl::__internal;

//----------------------------------------------------------------------------//
// The types the helpers denote
//----------------------------------------------------------------------------//

static_assert(std::is_same_v<dpl_internal::__constrained<>, void>);
static_assert(std::is_same_v<dpl_internal::__constrained<std::true_type, std::is_integral<int>>, void>);
static_assert(std::is_same_v<dpl_internal::__returns<int, dpl_internal::__constrained<std::true_type>>, int>);
static_assert(std::is_same_v<dpl_internal::__returns<const int&, void, void>, const int&>);

//----------------------------------------------------------------------------//
// Overloads that differ only in their constraints
//----------------------------------------------------------------------------//

// The shape of reduce_by_segment with segments given by offsets and with segments of a fixed length: the same
// parameters, told apart only by whether the last argument is integral. Declared first and defined below with other
// names of the template parameters, as the declarations and the definitions of the public overloads are.
template <typename Policy, typename Iterator, typename OffsetIterator>
dpl_internal::__returns<int, dpl_internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                         std::negation<std::is_integral<OffsetIterator>>>>
segments(Policy&& policy, Iterator first, Iterator last, OffsetIterator offsets);

template <typename Policy, typename Iterator, typename SegmentLengthT>
dpl_internal::__returns<int, dpl_internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<Policy>>,
                                                         std::is_integral<SegmentLengthT>>>
segments(Policy&& policy, Iterator first, Iterator last, SegmentLengthT segment_length);

template <typename P, typename It, typename Offsets>
dpl_internal::__returns<int, dpl_internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<P>>,
                                                         std::negation<std::is_integral<Offsets>>>>
segments(P&&, It, It, Offsets)
{
    return 1;
}

template <typename P, typename It, typename Length>
dpl_internal::__returns<int, dpl_internal::__constrained<oneapi::dpl::is_execution_policy<std::decay_t<P>>,
                                                         std::is_integral<Length>>>
segments(P&&, It, It, Length)
{
    return 2;
}

template <typename Policy, typename Arg, typename = void>
struct segments_callable : std::false_type
{
};

template <typename Policy, typename Arg>
struct segments_callable<Policy, Arg,
                         std::void_t<decltype(segments(std::declval<Policy>(), std::declval<int*>(),
                                                       std::declval<int*>(), std::declval<Arg>()))>> : std::true_type
{
};

static_assert(segments_callable<const oneapi::dpl::execution::sequenced_policy&, int*>::value);
static_assert(segments_callable<const oneapi::dpl::execution::sequenced_policy&, int>::value);
static_assert(!segments_callable<int, int*>::value);
static_assert(!segments_callable<int, int>::value);

//----------------------------------------------------------------------------//
// The conditions are checked in order up to the first false one
//----------------------------------------------------------------------------//

// A condition that may only be asked about integral types
template <typename T>
struct only_for_integral
{
    static_assert(std::is_integral_v<T>, "only_for_integral must not be instantiated for a non-integral type");
    static constexpr bool value = true;
};

template <typename T>
dpl_internal::__returns<int, dpl_internal::__constrained<std::is_integral<T>, only_for_integral<T>>>
kind(T)
{
    return 1;
}

template <typename T>
dpl_internal::__returns<int, dpl_internal::__constrained<std::negation<std::is_integral<T>>>>
kind(T)
{
    return 2;
}

int
main()
{
    int data[4] = {};
    int offsets[3] = {0, 2, 4};

    EXPECT_EQ(1, segments(oneapi::dpl::execution::seq, data, data + 4, offsets),
              "wrong overload for segments given by offsets");
    EXPECT_EQ(2, segments(oneapi::dpl::execution::seq, data, data + 4, 2),
              "wrong overload for segments of a fixed length");

    EXPECT_EQ(1, kind(1), "wrong overload for an integral argument");
    EXPECT_EQ(2, kind(1.0), "wrong overload for a non-integral argument");

    return TestUtils::done();
}
