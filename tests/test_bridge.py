import aidge_backend_cpu  # Registers CPU operators.
import aidge_core as ai
import numpy as np
import pytest

from aidge_backend_python_bridge import attach


def tensor(values):
    return ai.Tensor(np.array(values, dtype=np.float32))


def test_override_is_local_and_feeds_downstream_nodes():
    replaced = ai.ReLU("replace")
    native = ai.ReLU("keep")
    replaced.link_to(native)
    graph = ai.GraphView().push(replaced, native)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])

    def negate(x):
        assert not x.flags.writeable
        return np.negative(x)

    attach(replaced, negate)
    scheduler = ai.SequentialScheduler(graph)
    for inputs, expected in (([-2, 3], [2, 0]), ([4, -5], [0, 5])):
        (out,) = scheduler.forward(data=[tensor(inputs)])
        np.testing.assert_array_equal(np.asarray(out), expected)

    native_graph = ai.GraphView().push(ai.ReLU("ordinary"))
    native_graph.compile("cpu", ai.dtype.float32, dims=[[2]])
    (unchanged,) = ai.SequentialScheduler(native_graph).forward(data=[tensor([-2, 3])])
    np.testing.assert_array_equal(np.asarray(unchanged), [0, 3])


def test_generic_operator_infers_multiple_outputs():
    node = ai.GenericOperator("SquareAndSum", nb_data=1, nb_param=0, nb_out=2, name="custom")
    graph = ai.GraphView().push(node)
    attach(
        node,
        lambda x: (np.square(x), np.sum(x, keepdims=True)),
        infer_shapes=lambda shapes: [shapes[0], [1]],
        infer_dtypes=lambda dtypes: [dtypes[0], dtypes[0]],
    )
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])
    square, total = ai.SequentialScheduler(graph).forward(data=[tensor([2, 3])])
    np.testing.assert_array_equal(np.asarray(square), [4, 9])
    np.testing.assert_array_equal(np.asarray(total), [5])


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (lambda x: x[:1], "output 0 has shape"),
        (lambda x: x.astype(np.float64), "output 0 has dtype"),
    ],
)
def test_invalid_callback_output_reports_node_and_port(fn, message):
    node = ai.ReLU("bad-result")
    graph = ai.GraphView().push(node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])
    attach(node, fn)
    with pytest.raises((RuntimeError, ValueError, TypeError), match=f"bad-result.*{message}"):
        ai.SequentialScheduler(graph).forward(data=[tensor([1, 2])])


def test_builtin_requires_cpu_preparation():
    with pytest.raises(ValueError, match="prepare the operator for CPU"):
        attach(ai.ReLU("unprepared"), np.negative)


def test_absent_optional_inputs_keep_their_port_positions():
    node = ai.Clip("clip")
    graph = ai.GraphView().push(node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])

    def clip(x, lower, upper):
        assert lower is None and upper is None
        return np.maximum(x, 0)

    attach(node, clip)
    (out,) = ai.SequentialScheduler(graph).forward(data=[tensor([-2, 1])])
    np.testing.assert_array_equal(np.asarray(out), [0, 1])
