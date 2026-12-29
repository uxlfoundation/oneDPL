// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Copyright (C) UXL Foundation Contributors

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

#ifndef _UTILS_ERROR_H
#define _UTILS_ERROR_H

#include <cstdlib>
#include <iostream>
#include <sstream>

namespace TestUtils
{

// Issue error message from outstr, adding a newline.
// Real purpose of this routine is to have a place to hang a breakpoint.
inline void
issue_error_message(const std::stringstream& outstr)
{
    std::cerr << outstr.str() << std::endl;
    std::exit(EXIT_FAILURE);
}

} // namespace TestUtils

#endif // _UTILS_ERROR_H
