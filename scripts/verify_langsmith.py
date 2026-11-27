"""Send one short live query and verify its single trace in the new agent."""
import json
import os
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import requests
from dotenv import load_dotenv
from langsmith import Client
from langsmith.run_trees import get_cached_client
from langchain_core.tracers.langchain import wait_for_all_tracers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / '.env', override=True)
from conversation_store import ConversationStore


def main():
    client = Client()
    endpoint = os.environ.get('LANGSMITH_ENDPOINT', 'https://api.smith.langchain.com').rstrip('/')
    headers = {'x-api-key': os.environ['LANGSMITH_API_KEY']}
    if os.environ.get('LANGSMITH_WORKSPACE_ID'):
        headers['x-tenant-id'] = os.environ['LANGSMITH_WORKSPACE_ID']
    response = requests.get(f"{endpoint}/api/v1/agents/{os.environ['LANGSMITH_AGENT_ID']}", headers=headers, timeout=20)
    response.raise_for_status()
    local = next(env for env in response.json()['environments'] if env['environment'].lower() == 'local')
    project_id = local['tracer_session_id']
    tools_check = '--tools' in sys.argv
    question = (
        'Use each of your three tools once: calculate 8 multiplied by 4 with calculator, '
        'search DuckDuckGo for the official Python website, and get the latest available IBM stock quote. '
        'Give a concise final summary with source links and the quote trading date. '
        'If a provider is unavailable or rate-limited, say so without inventing data.'
    ) if tools_check else 'Reply with exactly: Tracing is ready.'
    with tempfile.TemporaryDirectory() as directory:
        with closing(ConversationStore(Path(directory) / 'verification.sqlite3')) as store:
            thread_id = store.create_thread()
            answer = ''.join(store.query(thread_id, question))
            # Exercise normal reads too; they must not add dashboard roots.
            store.messages(thread_id)
            store.list_threads(thread_id)
    wait_for_all_tracers()
    get_cached_client().flush(timeout=20)
    for attempt in range(4):
        roots = [run for run in client.list_runs(project_id=project_id, is_root=True, limit=30)
                 if (run.extra or {}).get('metadata', {}).get('thread_id') == thread_id]
        if roots and roots[0].outputs:
            break
        time.sleep(2)
    assert len(roots) == 1, f'Expected one query trace, found {len(roots)}'
    root = roots[0]
    runs = list(client.list_runs(project_id=project_id, trace_id=root.id, limit=100))
    assert root.name == 'chat_query' and root.inputs == {'messages': [{'role': 'user', 'content': question}]}
    assert root.outputs == {'messages': [{'role': 'assistant', 'content': answer}]}
    assert all(run.id == root.id or run.parent_run_id is not None for run in runs)
    tool_names = sorted({run.name for run in runs if run.run_type == 'tool'})
    if tools_check:
        assert {'calculator', 'duckduckgo_search', 'get_stock_price'} <= set(tool_names), tool_names
    report = {'agent': os.environ['LANGSMITH_AGENT_ID'], 'environment': 'local',
        'root_traces': len(roots), 'nested_runs': len(runs)-1, 'tool_runs': tool_names, 'thread_id': thread_id,
        'question': question, 'answer': answer,
        'trace_url': client.get_run_url(run=root, project_id=project_id)}
    report_name = 'langsmith_tools_verification.json' if tools_check else 'langsmith_verification.json'
    (ROOT / 'data' / report_name).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

