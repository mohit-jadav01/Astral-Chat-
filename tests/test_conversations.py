import sqlite3
import os
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.callbacks import BaseCallbackHandler
from conversation_store import ConversationStore


class ConversationTests(unittest.TestCase):
    def setUp(self):
        # Exercise tracing callbacks locally without uploading test conversations.
        tracing = patch.dict(os.environ, {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"})
        tracing.start()
        self.addCleanup(tracing.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'history.sqlite3'
        self.stores = []
        self.calls = []
        self.fail_response = False

    def tearDown(self):
        for store in self.stores:
            store.close()
        self.temp.cleanup()

    def responder(self, state):
        self.calls.append([m.content for m in state['messages']])
        if self.fail_response:
            raise RuntimeError('offline')
        return {'messages': [AIMessage(content='Saved answer')]}

    def open_store(self):
        store = ConversationStore(self.path, responder=self.responder)
        self.stores.append(store)
        return store

    def restart(self, store):
        store.close()
        self.stores.remove(store)
        return self.open_store()

    def test_trace_metadata_reaches_root_and_child_runs(self):
        events = []

        class Recorder(BaseCallbackHandler):
            def on_chain_start(self, serialized, inputs, *, parent_run_id=None, metadata=None, **kwargs):
                events.append((kwargs.get('name'), parent_run_id, metadata or {}))

        store = self.open_store()
        recorder = Recorder()
        original_config = store.config
        for prompt in ('First conversation', 'Second conversation'):
            thread = store.create_thread()
            store.add_user_message(thread, prompt)
            events.clear()
            with patch.object(store, 'config', side_effect=lambda tid: {
                    **original_config(tid), 'callbacks': [recorder]}):
                list(store.stream_reply(thread))
            root = [event for event in events if event[1] is None]
            children = [event for event in events if event[1] is not None]
            self.assertTrue(root)
            self.assertTrue(children)
            self.assertEqual(root[0][0], 'run_chat_graph')
            self.assertTrue(all(event[2].get('thread_id') == thread for event in events))

    def test_full_trace_tree_and_error_steps_without_uploading(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from langchain_core.tracers.langchain import wait_for_all_tracers
        from langsmith import tracing_context
        from langsmith.run_trees import RunTree

        recorded = []

        # Keep the real SDK's nesting/context propagation, intercept all uploads.
        with patch.object(RunTree, 'post', autospec=True,
                          side_effect=lambda run, *args, **kwargs: recorded.append(run)), \
                patch.object(RunTree, 'patch', autospec=True), \
                patch('langgraph_backend.get_llm', return_value=FakeListChatModel(responses=['Traced answer'])):
            with tracing_context(enabled=True):
                store = ConversationStore(self.path)
                self.stores.append(store)
                thread = store.create_thread()
                self.assertEqual(''.join(store.query(thread, 'Trace every operation')), 'Traced answer')
                wait_for_all_tracers()

            roots = [run for run in recorded if run.name == 'chat_query' and run.parent_run_id is None]
            self.assertEqual(len(roots), 1)
            root = roots[0]
            tree = [run for run in recorded if run.trace_id == root.trace_id]
            names = {run.name for run in tree}
            self.assertTrue({'submit_message', 'save_user_message', 'restore_conversation_state', 'sqlite_checkpoint_read',
                'stream_response', 'run_chat_graph', 'chat_node', 'prepare_conversation',
                'invoke_chat_model', 'validate_ai_response', 'sqlite_checkpoint_write',
                'update_conversation_metadata'} <= names, names)
            self.assertTrue(all(run.extra.get('metadata', {}).get('thread_id') == thread for run in tree))
            llm_runs = [run for run in tree if run.run_type == 'llm']
            self.assertTrue(llm_runs)
            by_id = {run.id: run for run in tree}
            self.assertTrue(all(by_id[run.parent_run_id].name == 'invoke_chat_model' for run in llm_runs))
            self.assertEqual(root.inputs, {'messages': [{'role': 'user', 'content': 'Trace every operation'}]})
            self.assertEqual(root.outputs, {'messages': [{'role': 'assistant', 'content': 'Traced answer'}]})
            self.assertEqual([r.name for r in recorded if r.parent_run_id is None], ['chat_query'])

            with patch('langgraph_backend.get_llm') as empty_model:
                empty_model.return_value.invoke.return_value = AIMessage(content='')
                with tracing_context(enabled=True):
                    with self.assertRaises(ValueError):
                        list(store.query(thread, 'Trigger invalid response'))
                    wait_for_all_tracers()
            validation_errors = [run for run in recorded if run.name == 'validate_ai_response' and run.error]
            self.assertTrue(validation_errors)
            self.assertTrue(any(run.name == 'chat_query' and run.error for run in recorded))
            self.assertEqual(store.messages(thread)[-1]['role'], 'user')

    def test_isolation_and_restart(self):
        store = self.open_store()
        a, b = store.create_thread(), store.create_thread()
        self.assertNotEqual(a, b)
        store.add_user_message(a, 'Remember garden')
        self.assertEqual(''.join(store.stream_reply(a)), 'Saved answer')
        store.add_user_message(b, 'Another conversation')
        store = self.restart(store)
        self.assertEqual(len(store.messages(a)), 2)
        self.assertEqual(len(store.messages(b)), 1)
        store.add_user_message(a, 'What project?')
        list(store.stream_reply(a))
        self.assertEqual(self.calls[-1], ['Remember garden', 'Saved answer', 'What project?'])
        self.assertEqual(len(store.messages(a)), 4)
        self.assertFalse(store.exists("' OR 1=1 --"))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertGreater(db.execute('SELECT count(*) FROM checkpoints').fetchone()[0], 0)
            # New databases use checkpoint storage, without a custom message table.
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='messages'").fetchone())

    def test_navigation_is_quiet_and_each_query_has_one_root(self):
        import streamlit as st
        from langsmith.utils import get_env_var
        from streamlit.testing.v1 import AppTest
        from langchain_core.tracers.langchain import wait_for_all_tracers
        from langsmith.run_trees import RunTree

        recorded = []
        store = self.open_store()
        st.cache_resource.clear()
        try:
            with patch.object(RunTree, 'post', autospec=True,
                    side_effect=lambda run, *args, **kwargs: recorded.append(run)), \
                    patch.object(RunTree, 'patch', autospec=True), \
                    patch.dict(os.environ, {'LANGSMITH_TRACING': 'true', 'LANGCHAIN_TRACING_V2': 'true'}), \
                    patch('conversation_store.ConversationStore', return_value=store):
                # The SDK caches environment reads; refresh after this test toggles tracing.
                get_env_var.cache_clear()
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'frontend.py'), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertEqual(recorded, [])
                first = app.session_state.thread_id
                app.chat_input[0].set_value('First question').run()
                app.run()  # ordinary rerender must not emit another trace
                app.chat_input[0].set_value('Follow-up question').run()
                app.button(key='new_chat').click().run()
                second = app.session_state.thread_id
                app.chat_input[0].set_value('Different conversation').run()
                app.button(key=first).click().run()
                self.assertFalse(app.exception)
                wait_for_all_tracers()

                roots = [run for run in recorded if run.parent_run_id is None]
                self.assertEqual([run.name for run in roots], ['chat_query'] * 3)
                self.assertEqual([run.extra['metadata']['thread_id'] for run in roots], [first, first, second])
                self.assertEqual([run.inputs['messages'][0]['content'] for run in roots],
                                 ['First question', 'Follow-up question', 'Different conversation'])
                self.assertTrue(all(run.outputs == {'messages': [{'role': 'assistant', 'content': 'Saved answer'}]}
                                    for run in roots))
                root_ids = {run.id for run in roots}
                self.assertTrue(all(run.trace_id in root_ids for run in recorded))
                self.assertFalse({'list_conversations', 'render_conversation', 'select_conversation'}
                                 & {run.name for run in roots})
        finally:
            st.cache_resource.clear()
            get_env_var.cache_clear()

    def test_retry_after_failure_and_restart(self):
        store = self.open_store()
        thread = store.create_thread()
        store.add_user_message(thread, 'Retry me')
        self.fail_response = True
        with self.assertRaises(RuntimeError):
            list(store.stream_reply(thread))
        store = self.restart(store)
        self.assertEqual(len(store.messages(thread)), 1)
        self.fail_response = False
        list(store.stream_reply(thread))
        self.assertEqual([m['role'] for m in store.messages(thread)], ['user', 'assistant'])
        with self.assertRaises(ValueError):
            list(store.stream_reply(thread))

    def test_legacy_migration_is_idempotent_and_keeps_backup(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript('''
                CREATE TABLE threads(id TEXT PRIMARY KEY, title TEXT, updated_at TEXT);
                CREATE TABLE messages(id INTEGER PRIMARY KEY, thread_id TEXT, role TEXT, content TEXT);
                INSERT INTO threads VALUES('old', 'My saved chat', '2026-10-24');
                INSERT INTO threads VALUES('pending', 'Unanswered', '2026-10-24');
                INSERT INTO messages VALUES(1, 'old', 'user', 'Old question');
                INSERT INTO messages VALUES(2, 'old', 'assistant', 'Old answer');
                INSERT INTO messages VALUES(3, 'pending', 'user', 'Pending question');
            ''')
            db.commit()
        store = self.open_store()
        self.assertEqual([m['content'] for m in store.messages('old')], ['Old question', 'Old answer'])
        self.assertEqual(self.calls, [])  # migration never invokes the model
        self.assertTrue(self.path.with_name('history.before-checkpoints.sqlite3').exists())
        store = self.restart(store)
        self.assertEqual(len(store.messages('old')), 2)
        store.add_user_message('old', 'Continue')
        list(store.stream_reply('old'))
        self.assertEqual(self.calls[-1], ['Old question', 'Old answer', 'Continue'])
        list(store.stream_reply('pending'))
        self.assertEqual(len(store.messages('pending')), 2)
        store = self.restart(store)
        self.assertEqual(len(store.messages('old')), 4)
        self.assertEqual(len(store.messages('pending')), 2)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM messages').fetchone()[0], 3)

    def test_fresh_visit_ignores_previous_thread(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        store = self.open_store()
        old_thread = store.create_thread()
        store.add_user_message(old_thread, 'Previous chat')
        list(store.stream_reply(old_thread))
        st.cache_resource.clear()
        try:
            with patch('conversation_store.ConversationStore', return_value=store):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'frontend.py'), default_timeout=20)
                app.query_params['thread'] = old_thread
                app.run()
                self.assertFalse(app.exception)
                fresh_thread = app.session_state.thread_id
                self.assertNotEqual(fresh_thread, old_thread)
                self.assertEqual(len(app.chat_message), 0)
                self.assertNotIn('thread', app.query_params)
                app.run()
                self.assertEqual(app.session_state.thread_id, fresh_thread)
                app.button(key=old_thread).click().run()
                self.assertEqual(len(app.chat_message), 2)
                self.assertEqual(app.session_state.thread_id, old_thread)
        finally:
            st.cache_resource.clear()

    def test_frontend_resume_and_retry(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        store = self.open_store()
        st.cache_resource.clear()
        try:
            with patch('conversation_store.ConversationStore', return_value=store):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'frontend.py'), default_timeout=20).run()
                self.assertFalse(app.exception)
                original = app.session_state.thread_id
                app.chat_input[0].set_value('Remember garden').run()
                self.assertFalse(app.exception)
                self.assertEqual(len(store.messages(original)), 2)
                app.button(key='new_chat').click().run()
                second = app.session_state.thread_id
                self.assertNotEqual(original, second)
                self.assertEqual(len(app.chat_message), 0)
                app.button(key=original).click().run()
                self.assertEqual(len(app.chat_message), 2)
                app.chat_input[0].set_value('What project?').run()
                self.assertEqual(self.calls[-1], ['Remember garden', 'Saved answer', 'What project?'])
                self.assertEqual(store.messages(second), [])
                self.fail_response = True
                app.chat_input[0].set_value('Retry this').run()
                self.assertFalse(app.exception)
                self.assertEqual(store.messages(original)[-1]['role'], 'user')
                self.fail_response = False
                next(b for b in app.button if b.label == 'Retry response').click().run()
                self.assertEqual(len(store.messages(original)), 6)
                self.assertEqual(store.messages(original)[-1]['role'], 'assistant')
                self.assertFalse(app.exception)
        finally:
            st.cache_resource.clear()


if __name__ == '__main__':
    unittest.main()







