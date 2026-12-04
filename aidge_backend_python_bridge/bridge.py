"""Node-local Python operator implementations for Aidge CPU graphs."""

import aidge_core as ai
import numpy as np


class _PythonImpl(ai.OperatorImpl):
    def __init__(self, operator, backend, fn, label, backward):
        super().__init__(operator, backend)
        self._fn = fn
        self._backward = backward
        self._label = label

    def _array(self, tensor, port):
        if not isinstance(tensor, ai.Tensor):
            raise TypeError(f"{self._label}: {port} requires an Aidge Tensor")
        if tensor.backend != "cpu":
            raise ValueError(f"{self._label}: {port} requires CPU tensor storage")
        return np.asarray(tensor)

    def _readonly(self, tensor, port):
        view = self._array(tensor, port).view()
        view.flags.writeable = False
        return view

    def forward(self):
        op = self.get_operator()
        inputs = []
        for index in range(op.nb_inputs()):
            tensor = op.get_input(index)
            if tensor is None and op.is_optional_input(index):
                inputs.append(None)
                continue
            inputs.append(self._readonly(tensor, f"input {index}"))

        count = op.nb_outputs()
        outputs = [
            self._array(op.get_output(index), f"output {index}")
            for index in range(count)
        ]
        if any(not output.flags.writeable for output in outputs):
            raise ValueError(f"{self._label}: Aidge output buffers must be writable")

        try:
            result = self._fn(*inputs)
        except Exception as error:
            raise RuntimeError(f"{self._label}: Python callback failed: {error}") from error

        if count == 1:
            result = (result,)
        elif not isinstance(result, (tuple, list)) or len(result) != count:
            raise ValueError(f"{self._label}: callback must return {count} outputs in port order")

        arrays = tuple(np.asarray(value) for value in result)
        for index, (array, output) in enumerate(zip(arrays, outputs)):
            if array.shape != output.shape:
                raise ValueError(
                    f"{self._label}: output {index} has shape {array.shape}, "
                    f"expected {output.shape}"
                )
            if array.dtype != output.dtype:
                raise TypeError(
                    f"{self._label}: output {index} has dtype {array.dtype}, "
                    f"expected {output.dtype}"
                )
        for output, array in zip(outputs, arrays):
            np.copyto(output, array, casting="no")

    def backward(self):
        if self._backward is None:
            raise RuntimeError(f"{self._label}: no Python backward callback was attached")

        op = self.get_operator()
        inputs = tuple(op.get_input(i) for i in range(op.nb_inputs()))
        outputs = tuple(op.get_output(i) for i in range(op.nb_outputs()))
        input_views = tuple(
            None if value is None and op.is_optional_input(i)
            else self._readonly(value, f"input {i}")
            for i, value in enumerate(inputs)
        )
        output_views = tuple(
            None if value is None else self._readonly(value, f"output {i}")
            for i, value in enumerate(outputs)
        )
        upstream = tuple(
            self._readonly(value.grad, f"output {i} gradient")
            if value is not None and value.has_grad() else None
            for i, value in enumerate(outputs)
        )

        try:
            result = self._backward(input_views, output_views, upstream)
        except Exception as error:
            raise RuntimeError(
                f"{self._label}: Python backward callback failed: {error}"
            ) from error

        if not isinstance(result, (tuple, list)) or len(result) != len(inputs):
            raise ValueError(
                f"{self._label}: backward callback must return {len(inputs)} "
                "gradient contributions in input port order"
            )

        contributions = []
        for i, (value, gradient) in enumerate(zip(inputs, result)):
            if gradient is None:
                continue
            if value is None:
                raise ValueError(f"{self._label}: absent input {i} cannot receive a gradient")
            port = f"input {i} gradient"
            destination = self._array(value.grad, port)
            array = np.asarray(gradient)
            if array.shape != destination.shape:
                raise ValueError(
                    f"{self._label}: {port} has shape {array.shape}, "
                    f"expected {destination.shape}"
                )
            if array.dtype != destination.dtype:
                raise TypeError(
                    f"{self._label}: {port} has dtype {array.dtype}, "
                    f"expected {destination.dtype}"
                )
            if not destination.flags.writeable:
                raise ValueError(f"{self._label}: {port} buffer must be writable")
            # A returned view may alias a gradient buffer updated by another port.
            contributions.append((destination, array.copy()))

        for destination, array in contributions:
            np.add(destination, array, out=destination, casting="no")


def attach(node, fn, *, backward=None, infer_shapes=None, infer_dtypes=None):
    """Attach CPU forward and optional backward callables to one Aidge node.

    Prepare built-in nodes on CPU before attaching. For a GenericOperator, pass
    shape and dtype inference callbacks when creating its implementation before
    compilation. The callbacks and results use Aidge port order.
    Backward receives (inputs, outputs, grad_outputs) and returns one gradient
    contribution per input port. Use None for a port with no contribution.
    """
    if not isinstance(node, ai.Node):
        raise TypeError("node must be an aidge_core.Node")
    if not callable(fn):
        raise TypeError("fn must be callable")
    if backward is not None and not callable(backward):
        raise TypeError("backward must be callable")

    op = node.get_operator()
    label = f"{node.type()} {node.name()!r}"
    if not isinstance(op, ai.OperatorTensor) or op.nb_outputs() == 0:
        raise ValueError(f"{label}: expected a tensor operator with at least one output")
    generic = isinstance(op, ai.GenericOperatorOp)
    backend = op.backend()
    if backend != "cpu" and not (generic and backend == ""):
        raise ValueError(f"{label}: prepare the operator for CPU before attaching")
    if not generic and (infer_shapes is not None or infer_dtypes is not None):
        raise ValueError(f"{label}: inference callbacks require a GenericOperator")
    for callback, setter in (
        (infer_shapes, "set_forward_dims"),
        (infer_dtypes, "set_forward_dtype"),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{label}: {setter} requires a callable")

    # An unqualified GenericOperator implementation survives CPU backend selection
    # during graph compilation. Tensor storage is checked when the kernel is called.
    implementation = _PythonImpl(op, "" if generic else backend, fn, label, backward)
    if infer_shapes is not None:
        op.set_forward_dims(infer_shapes)
    if infer_dtypes is not None:
        op.set_forward_dtype(infer_dtypes)
    op.set_impl(implementation)
