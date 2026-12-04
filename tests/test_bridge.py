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


def test_backward_accumulates_at_a_native_fan_out():
    square, left, right = ai.ReLU("square"), ai.ReLU("left"), ai.ReLU("right")
    square.link_to(left)
    square.link_to(right)
    graph = ai.GraphView().push(square, left, right)
    graph.set_ordered_outputs([ai.Port(left, 0), ai.Port(right, 0)])
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])

    def backward(inputs, outputs, grad_outputs):
        (x,), (y,), (dy,) = inputs, outputs, grad_outputs
        assert all(not value.flags.writeable for value in (x, y, dy))
        np.testing.assert_array_equal(y, x * x)
        return (2 * x * dy,)

    attach(square, np.square, backward=backward)
    scheduler = ai.SequentialScheduler(graph)
    for _ in range(2):
        a, b = scheduler.forward(data=[tensor([-2, 3])])
        a.grad.copy_from(tensor([1, 2]))
        b.grad.copy_from(tensor([3, 4]))
        scheduler.backward()
        np.testing.assert_array_equal(
            np.asarray(square.get_operator().get_input(0).grad), [-16, 36]
        )


def test_backward_accumulates_producer_gradients_with_aidge_sgd():
    import aidge_learning as learning

    weight = ai.Producer(tensor([2, 3]), "weight")
    node = ai.Mul("scale")
    weight.link_to(node, 0, 1)
    graph = ai.GraphView().push(weight, node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])

    def backward(inputs, _, grad_outputs):
        x, w = inputs
        (dy,) = grad_outputs
        return dy * w, dy * x

    attach(node, np.multiply, backward=backward)
    optimizer = learning.SGD()
    optimizer.set_learning_rate_scheduler(learning.constant_lr(0.25))
    optimizer.set_parameters([weight])
    optimizer.reset_grad()
    scheduler = ai.SequentialScheduler(graph)
    for _ in range(2):
        (out,) = scheduler.forward(data=[tensor([2, 4])])
        out.grad.copy_from(tensor([1, 2]))
        scheduler.backward()

    param = weight.get_operator().get_output(0)
    np.testing.assert_array_equal(np.asarray(param.grad), [4, 16])
    optimizer.update()
    np.testing.assert_array_equal(np.asarray(param), [1, -1])


def test_backward_keeps_absent_optional_inputs_in_port_order():
    node = ai.Clip("optional")
    graph = ai.GraphView().push(node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])

    def backward(inputs, _, grad_outputs):
        assert inputs[1:] == (None, None)
        return grad_outputs[0], None, None

    attach(node, lambda x, *_: x, backward=backward)
    scheduler = ai.SequentialScheduler(graph)
    (out,) = scheduler.forward(data=[tensor([2, 4])])
    out.grad.copy_from(tensor([1, 2]))
    scheduler.backward()
    np.testing.assert_array_equal(
        np.asarray(node.get_operator().get_input(0).grad), [1, 2]
    )


def test_backward_reports_forward_only_node():
    node = ai.ReLU("inference-only")
    graph = ai.GraphView().push(node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])
    attach(node, np.square)
    scheduler = ai.SequentialScheduler(graph)
    scheduler.forward(data=[tensor([2, 4])])
    with pytest.raises(RuntimeError, match="inference-only.*no Python backward"):
        scheduler.backward()


def test_backward_rejects_bad_gradient_before_accumulating_other_ports():
    node = ai.Add("bad-gradient")
    graph = ai.GraphView().push(node)
    graph.compile("cpu", ai.dtype.float32, dims=[[2], [2]])
    attach(node, np.add, backward=lambda inputs, outputs, dy: (dy[0], dy[0][:1]))
    scheduler = ai.SequentialScheduler(graph)
    (out,) = scheduler.forward(data=[tensor([2, 4]), tensor([1, 1])])
    out.grad.copy_from(tensor([1, 2]))
    with pytest.raises(ValueError, match="bad-gradient.*input 1 gradient has shape"):
        scheduler.backward()
    np.testing.assert_array_equal(
        np.asarray(node.get_operator().get_input(0).grad), [0, 0]
    )


def test_backward_passes_unseeded_output_gradient_as_none():
    node = ai.GenericOperator("TwoOutputs", nb_data=1, nb_param=0, nb_out=2, name="two")
    graph = ai.GraphView().push(node)
    graph.set_ordered_outputs([ai.Port(node, 0), ai.Port(node, 1)])

    def backward(inputs, outputs, grad_outputs):
        dy, dz = grad_outputs
        assert dz is None
        return (dy,)

    attach(
        node, lambda x: (x, x * x),
        backward=backward,
        infer_shapes=lambda shapes: [shapes[0], shapes[0]],
        infer_dtypes=lambda dtypes: [dtypes[0], dtypes[0]],
    )
    graph.compile("cpu", ai.dtype.float32, dims=[[2]])
    scheduler = ai.SequentialScheduler(graph)
    first, second = scheduler.forward(data=[tensor([2, 4])])
    first.grad.copy_from(tensor([1, 2]))
    scheduler.backward()
    assert not second.has_grad()
    np.testing.assert_array_equal(np.asarray(node.get_operator().get_input(0).grad), [1, 2])
