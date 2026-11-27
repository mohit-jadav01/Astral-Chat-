"""Named LangSmith spans around the SQLite checkpointer's persistence calls."""
from langgraph.checkpoint.sqlite import SqliteSaver
from contextlib import contextmanager
from threading import RLock

from langsmith import get_current_run_tree
from langsmith.utils import tracing_is_enabled
from query_observability import workflow_step


class TracedSqliteSaver(SqliteSaver):
    def __init__(self, conn):
        super().__init__(conn)
        self._query_runs = {}
        self._query_lock = RLock()

    @contextmanager
    def query_scope(self, thread_id, root):
        # LangGraph may persist from worker threads. Give those writes an explicit
        # parent so they cannot become unrelated top-level dashboard rows.
        with self._query_lock:
            self._query_runs[thread_id] = (root, tracing_is_enabled())
        try:
            yield
        finally:
            with self._query_lock:
                self._query_runs.pop(thread_id, None)

    def _step(self, name, *, inputs, metadata, tags):
        with self._query_lock:
            scope = self._query_runs.get(inputs['thread_id'])
        if scope is None:
            return workflow_step(name, inputs=inputs, metadata=metadata, tags=tags)
        root, enabled = scope
        current = get_current_run_tree()
        parent = current if current and current.trace_id == root.trace_id else root
        return workflow_step(name, inputs=inputs, metadata=metadata, tags=tags,
                             parent=parent, enabled=enabled)
    @staticmethod
    def _trace_inputs(config):
        values = config.get('configurable', {})
        return {key: values[key] for key in ('thread_id', 'checkpoint_id', 'checkpoint_ns') if key in values}

    def get_tuple(self, config):
        inputs = self._trace_inputs(config)
        with self._step('sqlite_checkpoint_read', inputs=inputs,
                   metadata={'thread_id': inputs['thread_id']}, tags=['sqlite', 'checkpoint']) as run:
            result = super().get_tuple(config)
            run.end(outputs={'found': result is not None,
                             'checkpoint_id': result.checkpoint['id'] if result else None})
            return result

    def put(self, config, checkpoint, metadata, new_versions):
        inputs = {**self._trace_inputs(config), 'checkpoint_id': checkpoint['id'],
                  'source': metadata.get('source'), 'step': metadata.get('step')}
        with self._step('sqlite_checkpoint_write', inputs=inputs,
                   metadata={'thread_id': inputs['thread_id']}, tags=['sqlite', 'checkpoint']) as run:
            result = super().put(config, checkpoint, metadata, new_versions)
            run.end(outputs={'checkpoint_id': checkpoint['id'], 'saved': True})
            return result

    def put_writes(self, config, writes, task_id, task_path=''):
        inputs = {**self._trace_inputs(config), 'task_id': task_id,
                  'channels': [channel for channel, _ in writes]}
        with self._step('sqlite_pending_writes', inputs=inputs,
                   metadata={'thread_id': inputs['thread_id']}, tags=['sqlite', 'checkpoint']) as run:
            super().put_writes(config, writes, task_id, task_path)
            run.end(outputs={'write_count': len(writes), 'saved': True})

    def get_delta_channel_history(self, *, config, channels):
        inputs = {**self._trace_inputs(config), 'channels': list(channels)}
        with self._step('sqlite_channel_history', inputs=inputs,
                   metadata={'thread_id': inputs['thread_id']}, tags=['sqlite', 'checkpoint']) as run:
            result = super().get_delta_channel_history(config=config, channels=channels)
            run.end(outputs={'channels': list(result)})
            return result

