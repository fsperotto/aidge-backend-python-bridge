/********************************************************************************
 * 
 * This program and the accompanying materials are made available under the
 * terms of the Eclipse Public License 2.0 which is available at
 * http://www.eclipse.org/legal/epl-2.0.
 *
 * SPDX-License-Identifier: EPL-2.0
 *
 * author: Filipo S. Perotto - ONERA - France
 *
 ********************************************************************************/

#include "../include/aidge/PyOpImpl.hpp"
#include <pybind11/pybind11.h>

std::unordered_map<std::string, PyOpImpl::Fn>
PyOpImpl::fns_;

PyOpImpl::PyOpImpl(const std::string& op) : op_(op) {
    //empty constructor
}

void PyOpImpl::register_fn(const std::string& op, Fn fn) {
    fns_[op] = fn;
}

void PyOpImpl::forward(Aidge::OpContext& ctx) {
    pybind11::gil_scoped_acquire gil;
    fns_[op_](std::ref(ctx));
    //fn_(std::ref(ctx));
}