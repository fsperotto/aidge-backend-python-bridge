# Aidge Python Backend Bridge

Attach a Python function to an Aidge node and run it inside the existing `SequentialScheduler`. This is a node-local CPU execution override. It uses Aidge's Python bindings and ships as a pure-Python package.

## Install

In a Python environment supported by Aidge, install the bridge and the Aidge CPU backend.

```bash
python -m pip install . aidge-backend-cpu
```

The implementation was tested with Aidge core and CPU backend 0.11.1. For development, install `.[test]` and run `python -m pytest`.

## Override a built-in operator

Compile the graph for CPU, then attach the override before creating the scheduler.

```python
import aidge_backend_cpu
import aidge_core as ai
import numpy as np

from aidge_backend_python_bridge import attach

add = ai.Add("add")
activation = ai.ReLU("activation")
add.link_to(activation)
graph = ai.GraphView().push(add, activation)
graph.compile("cpu", ai.dtype.float32, dims=[[2], [2]])

# Replace this ReLU node with a bounded activation.
attach(activation, lambda x: np.clip(x, 0, 1))
scheduler = ai.SequentialScheduler(graph)

x = ai.Tensor(np.array([-2.0, 2.0], dtype=np.float32))
y = ai.Tensor(np.array([1.0, 2.0], dtype=np.float32))
(result,) = scheduler.forward(data=[x, y])
print(np.asarray(result))  # [0. 1.]
```

## Implement a generic operator

Attach the function and inference callbacks before compiling so Aidge can infer the output buffers. Each inference callback receives a list in input-port order and returns a sequence with one entry per output.

```python
square = ai.GenericOperator("Square", nb_data=1, nb_param=0, nb_out=1)
graph = ai.GraphView().push(square)
attach(
    square,
    np.square,
    infer_shapes=lambda shapes: [shapes[0]],
    infer_dtypes=lambda dtypes: [dtypes[0]],
)
graph.compile("cpu", ai.dtype.float32, dims=[[2]])
(result,) = ai.SequentialScheduler(graph).forward(
    data=[ai.Tensor(np.array([2.0, 3.0], dtype=np.float32))]
)
print(np.asarray(result))  # [4. 9.]
```

## Callable contract

- Inputs are read-only NumPy views in port order. They include parameters, with `None` for an input that is optional and absent. Do not retain an input view beyond the callback.
- Return one array or NumPy scalar for a single output. For multiple outputs, return a tuple or list in port order. Shapes and dtypes must match the Aidge output buffers exactly.
- The scheduler retains its Aidge tensors. The bridge validates the results and copies them into the existing output buffers.

## Attach a backward callback

Pass `backward=` when attaching a node you want to differentiate. For example,
compile a one-input CPU node and attach the square function.

```python
square = ai.ReLU("square")
graph = ai.GraphView().push(square)
graph.compile("cpu", ai.dtype.float32, dims=[[2]])

def square_backward(inputs, outputs, grad_outputs):
    (x,) = inputs
    (dy,) = grad_outputs
    return (None if dy is None else 2 * x * dy,)

attach(square, np.square, backward=square_backward)
scheduler = ai.SequentialScheduler(graph)
(y,) = scheduler.forward(data=[ai.Tensor(np.array([-2.0, 3.0], dtype=np.float32))])
y.grad.copy_from(ai.Tensor(np.array([1.0, 2.0], dtype=np.float32)))
scheduler.backward()
print(np.asarray(square.get_operator().get_input(0).grad))  # [-4. 12.]
```

With `aidge-learning`, use the usual loss and optimizer calls around
`scheduler.backward()`. Backward dispatch is provided by Aidge core.

- The callback receives three tuples of read-only NumPy views in port order.
  Missing optional inputs and output gradients that have no Aidge buffer
  appear as `None`. Use the values during the callback only.
- Return a tuple or list with one contribution per input port, including
  parameter ports. Use `None` for any port with no contribution. Gradient
  shapes and dtypes must match Aidge's gradient buffers.
- The bridge adds contributions to the existing gradients on the operator's
  tensors. Aidge still owns when gradients are reset, including optimizer
  resets for trainable parameters.
- If the scheduler reaches a node with a forward callback but no backward
  callback, the bridge raises an error naming that node. Provide the derivative
  of the attached forward function, even when overriding a built-in operator.

The Eclipse GitLab draft is recorded in the repository history.
