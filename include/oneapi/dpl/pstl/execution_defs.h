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

#ifndef _ONEDPL_EXECUTION_POLICY_DEFS_H
#define _ONEDPL_EXECUTION_POLICY_DEFS_H

#include <type_traits>
#include <iterator>

namespace oneapi
{
namespace dpl
{
namespace execution
{
inline namespace v1
{

// 2.4, Sequential execution policy
class sequenced_policy
{
};

// 2.5, Parallel execution policy
class parallel_policy
{
};

// 2.6, Parallel+Vector execution policy
class parallel_unsequenced_policy
{
};

class unsequenced_policy
{
};

// 2.8, Execution policy objects
inline constexpr sequenced_policy seq{};
inline constexpr parallel_policy par{};
inline constexpr parallel_unsequenced_policy par_unseq{};
inline constexpr unsequenced_policy unseq{};

// 2.3, Execution policy type trait
template <class T>
struct is_execution_policy : ::std::false_type
{
};

template <>
struct is_execution_policy<oneapi::dpl::execution::sequenced_policy> : ::std::true_type
{
};
template <>
struct is_execution_policy<oneapi::dpl::execution::parallel_policy> : ::std::true_type
{
};
template <>
struct is_execution_policy<oneapi::dpl::execution::parallel_unsequenced_policy> : ::std::true_type
{
};
template <>
struct is_execution_policy<oneapi::dpl::execution::unsequenced_policy> : ::std::true_type
{
};

template <class T>
inline constexpr bool is_execution_policy_v = oneapi::dpl::execution::is_execution_policy<T>::value;

} // namespace v1
} // namespace execution

using oneapi::dpl::execution::is_execution_policy;
using oneapi::dpl::execution::is_execution_policy_v;

namespace __internal
{

// Extension: host execution policy type trait
template <class _T>
struct __is_host_execution_policy : ::std::false_type
{
};

template <>
struct __is_host_execution_policy<oneapi::dpl::execution::sequenced_policy> : ::std::true_type
{
};
template <>
struct __is_host_execution_policy<oneapi::dpl::execution::parallel_policy> : ::std::true_type
{
};
template <>
struct __is_host_execution_policy<oneapi::dpl::execution::parallel_unsequenced_policy> : ::std::true_type
{
};
template <>
struct __is_host_execution_policy<oneapi::dpl::execution::unsequenced_policy> : ::std::true_type
{
};

//------------------------------------------------------------------------
// simple utilities needed in *_defs.h files
//------------------------------------------------------------------------

template <class _ExecPolicy, class _Tp = void>
using __enable_if_execution_policy =
    std::enable_if_t<oneapi::dpl::is_execution_policy_v<std::decay_t<_ExecPolicy>>, _Tp>;

// Syntax-sugar helpers to attach std::enable_if etc. to return value types
template <typename _Tp, typename... _Conditions>
struct __returns_impl { using type = _Tp; };

template <typename _Tp, typename... _Conditions>
using __returns = typename __returns_impl<_Tp, _Conditions...>::type;

template <typename... _Conditions>
using __constrained = std::enable_if_t<std::conjunction_v<_Conditions...>>;

// TODO: check if __ref_or_copy should really be here
template <typename _ExecPolicy, typename _Tp>
struct __ref_or_copy_impl
{
    using type = _Tp&;
};

template <typename _ExecPolicy, typename _Tp>
using __ref_or_copy = typename __ref_or_copy_impl<::std::decay_t<_ExecPolicy>, _Tp>::type;

//------------------------------------------------------------------------
// backend tags
//------------------------------------------------------------------------

struct __serial_backend_tag
{
};

struct __tbb_backend_tag
{
};

struct __omp_backend_tag
{
};

//------------------------------------------------------------------------
// dispatch tags
//------------------------------------------------------------------------

template <class _IsVector>
struct __serial_tag;

template <class _IsVector>
struct __parallel_tag;

struct __parallel_forward_tag;

} // namespace __internal

} // namespace dpl
} // namespace oneapi

#if _ONEDPL_BACKEND_SYCL
#    include "hetero/dpcpp/execution_sycl_defs.h"
#endif

#endif // _ONEDPL_EXECUTION_POLICY_DEFS_H
