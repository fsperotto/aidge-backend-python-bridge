# Aidge Python Backend Bridge

Attach a Python function to an Aidge node and run it inside the existing `SequentialScheduler`. This is a node-local CPU inference override. It uses Aidge's Python bindings and ships as a pure-Python package.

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
- Use this API for CPU `forward()`. Backend-wide registration, CUDA and backward implementations are outside this first version.

The Eclipse GitLab draft is recorded in the repository history.
