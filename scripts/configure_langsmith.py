"""Register a separate LangSmith tracing destination once, without logging secrets."""
import json
import os
from pathlib import Path

import requests
from dotenv import dotenv_values, load_dotenv, set_key
from langsmith import Client

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / '.env'
AGENT_ID = 'astral-chat-query-tracing'
AGENT_NAME = 'Astral Chat Query Tracing'


def main():
    load_dotenv(ENV, override=True)
    endpoint = os.environ.get('LANGSMITH_ENDPOINT', 'https://api.smith.langchain.com').rstrip('/')
    key = os.environ.get('LANGSMITH_API_KEY') or os.environ.get('LANGCHAIN_API_KEY')
    if not key:
        raise SystemExit('LANGSMITH_API_KEY is missing; no destination was changed.')
    old_project = os.environ.get('LANGSMITH_PROJECT') or os.environ.get('LANGCHAIN_PROJECT')
    workspace = os.environ.get('LANGSMITH_WORKSPACE_ID')
    client = Client(api_url=endpoint, api_key=key)
    if not workspace and old_project:
        try:
            workspace = str(client.read_project(project_name=old_project).tenant_id)
        except Exception:
            pass
    headers = {'x-api-key': key, 'Content-Type': 'application/json'}
    if workspace:
        headers['x-tenant-id'] = workspace
    # No conversation data is sent while configuring the destination.
    response = requests.get(f'{endpoint}/api/v1/agents/{AGENT_ID}', headers=headers, timeout=20)
    if response.status_code == 404:
        response = requests.post(f'{endpoint}/api/v1/agents', headers=headers,
            json={'id': AGENT_ID, 'name': AGENT_NAME, 'source_type': 'EXTERNAL'}, timeout=20)
    if response.status_code not in (200, 201):
        print(f'Agent registration returned HTTP {response.status_code}; destination settings unchanged.')
        if response.status_code == 403:
            print('Agent creation requires a setup credential with projects:create permission.')
        return 1
    agent = response.json()
    # Only routing fields are persisted or printed. Never print API keys or headers.
    previous_config = ROOT / 'data/langsmith_destination.json'
    if not old_project and previous_config.exists():
        old_project = json.loads(previous_config.read_text(encoding='utf-8')).get('previous_project')
    destination = {'agent_id': agent.get('id', AGENT_ID), 'name': agent.get('name', AGENT_NAME),
                   'environment': 'local', 'previous_project': old_project}
    (ROOT / 'data').mkdir(exist_ok=True)
    (ROOT / 'data/langsmith_destination.json').write_text(json.dumps(destination, indent=2), encoding='utf-8')
    from dotenv import unset_key
    existing_fields = dotenv_values(ENV)
    for field in ('LANGSMITH_PROJECT', 'LANGCHAIN_PROJECT', 'LANGCHAIN_SESSION'):
        if field in existing_fields:
            unset_key(ENV, field)
    set_key(ENV, 'LANGSMITH_AGENT_ID', destination['agent_id'])
    set_key(ENV, 'LANGSMITH_AGENT_ENVIRONMENT', 'local')
    if workspace:
        set_key(ENV, 'LANGSMITH_WORKSPACE_ID', workspace)
    print(json.dumps(destination))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

