"""Only query roots may emit child spans; background/UI operations stay quiet."""
from contextlib import contextmanager, nullcontext

from langsmith import get_current_run_tree, trace, tracing_context


class QuietRun:
    def end(self, **kwargs):
        pass


@contextmanager
def workflow_step(name, *, inputs=None, metadata=None, tags=None, parent=None, enabled=None):
    parent = parent or get_current_run_tree()
    if parent is None or parent.extra.get('metadata', {}).get('trace_scope') != 'query':
        # Suppress automatic LangGraph traces too when rendering or doing setup.
        with tracing_context(enabled=False):
            yield QuietRun()
        return
    scope = tracing_context(enabled=enabled) if enabled is not None else nullcontext()
    with scope:
        with trace(name, inputs=inputs, metadata=metadata, tags=tags, parent=parent) as run:
            yield run
