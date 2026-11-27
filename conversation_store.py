"""LangGraph SQLite history with explicit, nested LangSmith operation traces."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START
from langsmith import trace as query_trace, tracing_context
from query_observability import workflow_step as trace

from langgraph_backend import build_chatbot
from traced_checkpointer import TracedSqliteSaver


class ConversationStore:
    def __init__(self, path, responder=None):
        self.path = Path(path)
        self.lock = RLock()
        with trace('initialize_conversation_store', inputs={'database': str(self.path)}, tags=['setup']):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with trace('setup_sidebar_database', tags=['sqlite', 'setup']):
                with self.connect() as db:
                    db.execute('''CREATE TABLE IF NOT EXISTS threads (
                        id TEXT PRIMARY KEY, title TEXT NOT NULL,
                        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f','now')))''')
            self._backup_legacy()
            self.checkpoint_connection = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
            self.checkpointer = TracedSqliteSaver(self.checkpoint_connection)
            with trace('setup_sqlite_checkpointer', tags=['sqlite', 'setup']):
                self.checkpointer.setup()
            with trace('build_chat_graph', tags=['langgraph', 'setup']):
                self.chatbot = build_chatbot(self.checkpointer, responder=responder)
            self._migrate_legacy()

    def close(self):
        with self.lock:
            self.checkpoint_connection.close()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def config(thread_id):
        return {'configurable': {'thread_id': thread_id},
                'metadata': {'thread_id': thread_id}, 'run_name': 'chat_turn',
                'recursion_limit': 16}

    def _get_state(self, thread_id):
        with trace('restore_conversation_state', inputs={'thread_id': thread_id},
                   metadata={'thread_id': thread_id}, tags=['history']) as run:
            state = self.chatbot.get_state(self.config(thread_id))
            run.end(outputs={'messages': state.values.get('messages', []), 'next_nodes': list(state.next)})
            return state

    def _backup_legacy(self):
        with trace('backup_legacy_database', tags=['migration', 'sqlite']) as run:
            backup = self.path.with_name(self.path.stem + '.before-checkpoints.sqlite3')
            with self.connect() as db:
                legacy = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'").fetchone()
                if not legacy or not db.execute('SELECT 1 FROM messages LIMIT 1').fetchone() or backup.exists():
                    run.end(outputs={'created': False, 'reason': 'No legacy messages or backup already exists'})
                    return
                destination = sqlite3.connect(backup)
                try:
                    db.backup(destination)
                finally:
                    destination.close()
                run.end(outputs={'created': True, 'backup': str(backup)})

    def _migrate_legacy(self):
        with trace('migrate_legacy_conversations', tags=['migration']) as run:
            with self.connect() as db:
                legacy = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'").fetchone()
                if not legacy:
                    run.end(outputs={'migrated_threads': 0})
                    return
                rows = [dict(row) for row in db.execute('SELECT * FROM messages ORDER BY id')]
            by_thread = {}
            for row in rows:
                kind = HumanMessage if row['role'] == 'user' else AIMessage
                by_thread.setdefault(row['thread_id'], []).append(
                    kind(content=row['content'], id=f"legacy-{row['id']}"))
            migrated = 0
            for thread_id, messages in by_thread.items():
                with trace('migrate_conversation', inputs={'thread_id': thread_id},
                           metadata={'thread_id': thread_id}, tags=['migration']) as child:
                    if self._get_state(thread_id).values:
                        child.end(outputs={'skipped': True, 'reason': 'Checkpoint already exists'})
                        continue
                    self.chatbot.update_state(self.config(thread_id), {'messages': messages},
                                              as_node=START if messages[-1].type == 'human' else 'chat_node')
                    migrated += 1
                    child.end(outputs={'message_count': len(messages), 'migrated': True})
            run.end(outputs={'migrated_threads': migrated})
            # Retain the old table read-only as an additional migration backup.

    def create_thread(self):
        thread_id = str(uuid4())
        with trace('create_conversation', inputs={'thread_id': thread_id},
                   metadata={'thread_id': thread_id}, tags=['sidebar', 'sqlite']) as run:
            with self.connect() as db:
                db.execute('INSERT INTO threads(id, title) VALUES (?, ?)', (thread_id, 'New conversation'))
            run.end(outputs={'thread_id': thread_id, 'title': 'New conversation'})
            return thread_id

    def exists(self, thread_id):
        with trace('validate_conversation', inputs={'thread_id': thread_id},
                   metadata={'thread_id': thread_id}, tags=['sqlite']) as run:
            with self.connect() as db:
                exists = db.execute('SELECT 1 FROM threads WHERE id = ?', (thread_id,)).fetchone() is not None
            run.end(outputs={'exists': exists})
            return exists

    def list_threads(self, thread_id=None):
        with trace('list_conversations', metadata={'thread_id': thread_id} if thread_id else {},
                   tags=['sidebar', 'sqlite']) as run:
            with self.connect() as db:
                threads = [dict(row) for row in db.execute('SELECT * FROM threads ORDER BY updated_at DESC, rowid DESC')]
            run.end(outputs={'conversations': threads, 'count': len(threads)})
            return threads

    def messages(self, thread_id):
        with self.lock, trace('load_conversation', inputs={'thread_id': thread_id},
                              metadata={'thread_id': thread_id}, tags=['history']) as run:
            state = self._get_state(thread_id)
            messages = [{'role': 'user' if m.type == 'human' else 'assistant', 'content': m.content}
                        for m in state.values.get('messages', [])
                        if m.type == 'human' or (m.type == 'ai' and not m.tool_calls and m.content)]
            run.end(outputs={'messages': messages, 'count': len(messages)})
            return messages

    def _touch(self, thread_id, first_prompt=None):
        with trace('update_conversation_metadata', inputs={'thread_id': thread_id, 'first_prompt': first_prompt},
                   metadata={'thread_id': thread_id}, tags=['sidebar', 'sqlite']) as run:
            with self.connect() as db:
                if first_prompt is not None:
                    title = ' '.join(first_prompt.split())[:55] or 'New conversation'
                    db.execute('UPDATE threads SET title = ? WHERE id = ?', (title, thread_id))
                db.execute("UPDATE threads SET updated_at = strftime('%Y-%m-%dT%H:%M:%f','now') WHERE id = ?", (thread_id,))
            run.end(outputs={'updated': True})

    def add_user_message(self, thread_id, content):
        with self.lock, trace('submit_message', inputs={'thread_id': thread_id, 'message': content},
                              metadata={'thread_id': thread_id}, tags=['chat', 'input']) as run:
            if not self.exists(thread_id):
                raise ValueError('Unknown conversation')
            first = not self.messages(thread_id)
            if not first and self._get_state(thread_id).next:
                raise ValueError('Retry the unfinished reply before sending another message.')
            with trace('save_user_message', inputs={'message': content}, tags=['history', 'checkpoint']) as child:
                saved = self.chatbot.update_state(self.config(thread_id),
                    {'messages': [HumanMessage(content=content, id=str(uuid4()))]}, as_node=START)
                child.end(outputs={'checkpoint_id': saved['configurable'].get('checkpoint_id'), 'saved': True})
            self._touch(thread_id, first_prompt=content if first else None)
            run.end(outputs={'saved': True, 'thread_id': thread_id})

    def stream_reply(self, thread_id):
        # This span stays open until the generator finishes, including database writes.
        with self.lock, trace('generate_response', inputs={'thread_id': thread_id},
                              metadata={'thread_id': thread_id}, tags=['chat', 'stream']) as run:
            state = self._get_state(thread_id)
            history = state.values.get('messages', [])
            # After a failed tool turn, the last checkpoint may be an AI tool call
            # or a ToolMessage. Resume its next node rather than adding input again.
            if not history or not state.next:
                raise ValueError('No unanswered message')
            chunks = []
            config = {**self.config(thread_id), 'run_name': 'run_chat_graph'}
            with trace('stream_response', inputs={'message_count': len(history)}, tags=['stream']) as child:
                for chunk, metadata in self.chatbot.stream(None, config=config, stream_mode='messages', durability='sync'):
                    # Tool results and tool-call messages are retained in checkpoints
                    # and traces, but are not displayed as the assistant's answer.
                    if metadata.get('langgraph_node') != 'chat_node' or chunk.type not in ('ai', 'AIMessageChunk'):
                        continue
                    if getattr(chunk, 'tool_calls', None) or getattr(chunk, 'tool_call_chunks', None):
                        continue
                    if isinstance(chunk.content, str):
                        chunks.append(chunk.content)
                        yield chunk.content
                    else:
                        for block in chunk.content:
                            if isinstance(block, dict) and block.get('text'):
                                chunks.append(block['text'])
                                yield block['text']
                child.end(outputs={'response': ''.join(chunks), 'chunk_count': len(chunks)})
            self._touch(thread_id)
            run.end(outputs={'response': ''.join(chunks), 'thread_id': thread_id, 'completed': True})

    def query(self, thread_id, content=None):
        """One query = one root, including input persistence and response generation."""
        with self.lock:
            # For retries, identify the pending user message without creating a trace.
            if content is None:
                with tracing_context(enabled=False):
                    history = self.messages(thread_id)
                if not history or history[-1]['role'] != 'user':
                    raise ValueError('No unanswered message')
                question = history[-1]['content']
            else:
                question = content
            # Only conversation messages are root I/O, keeping the Threads view clean.
            with query_trace('chat_query', run_type='chain',
                    inputs={'messages': [{'role': 'user', 'content': question}]},
                    metadata={'thread_id': thread_id, 'trace_scope': 'query'},
                    tags=['chat', 'query']) as root:
                with self.checkpointer.query_scope(thread_id, root):
                    if content is not None:
                        self.add_user_message(thread_id, content)
                    chunks = []
                    for chunk in self.stream_reply(thread_id):
                        chunks.append(chunk)
                        yield chunk
                    # Use the final persisted answer, excluding any tool-call preamble.
                    final = self.messages(thread_id)[-1]
                    if final['role'] != 'assistant':
                        raise ValueError('The workflow did not produce a final answer')
                    root.end(outputs={'messages': [final]})
