# Aidge Python Backend Bridge

The bridge lets users attach ordinary Python callables to Aidge nodes. Use Aidge's existing Python bindings and scheduler. Keep the package pure Python for CPU execution.

- The first public API is `attach(node, fn)`. Attach to a prepared CPU node or attach to a `GenericOperator` with its shape and dtype inference callbacks before compiling.
- Callbacks receive the node's inputs in port order, including parameter inputs. Expose read-only NumPy views for CPU tensors. Pass `None` for absent optional inputs and require one result per output port.
- Check every result's shape and dtype before writing it. Copy into the existing Aidge output buffers so downstream port connections stay valid. Report failures with the node and port context.
- Support an optional backward callback through Aidge’s scheduler. Add validated contributions to the original port gradient buffers and follow Aidge’s reset conventions.
- Keep overrides local to the node. Backend-wide registration is a follow-up. It must use the current per-operator registrars, preserve backend isolation, and account for tensor storage registration separately.
- Keep the bridge independent of the Torch and NumPy exporters and their operator catalogues. The future NumPy ops backend can use the bridge for scheduled kernels. A full NumPy executor can call the same numerical kernels through its own schedule.
- Verify changes with `python -m pytest` against the real Aidge scheduler. Cover repeated inference, unaffected nodes, and generic operators. Update README examples when the public API changes.
