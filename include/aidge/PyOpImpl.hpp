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

#ifndef AIDGE_BACKEND_PYTHON_BRIDGE_H_
#define AIDGE_BACKEND_PYTHON_BRIDGE_H_

#include <pybind11/pybind11.h>
#include "aidge/utils/Registrar.hpp"
#include "aidge/backend/OperatorImpl.hpp"
#include <unordered_map>
#include <string>

//namespace Aidge {

class Aidge::PyOpImpl : public Aidge::OperatorImpl {   //aidge::OpImpl
  public:
    using Fn = pybind11::object;
    explicit PyBinaryEltwiseImpl(const std::string& op);
    static void register_fn(const std::string& op, Fn fn);
    //PyOpImpl(Fn fn) : fn_(fn) {}
  protected:
    void forward(Aidge::OpContext& ctx) override;
  private:
    //Fn fn_;
    std::string op_;
    static std::unordered_map<std::string, Fn> fns_;
};

//}  // namespace Aidge

#endif /* AIDGE_BACKEND_PYTHON_BRIDGE_H_ */
