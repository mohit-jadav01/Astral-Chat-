import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import tracing_context
from langsmith.run_trees import RunTree

from chatbot_tools import calculator, duckduckgo_search, get_stock_price
from conversation_store import ConversationStore
from langgraph_backend import validate_ai_response

QUOTE = {'Global Quote': {'01. symbol': 'IBM', '05. price': '123.45',
                          '07. latest trading day': '2026-11-05'}}
SEARCH = [{'title': 'Python', 'href': 'https://www.python.org/', 'body': 'Official Python website'}]


class ToolTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'LANGSMITH_TRACING': 'false', 'LANGCHAIN_TRACING_V2': 'false',
                                      'ALPHAVANTAGE_API_KEY': 'test-key'})
        env.start()
        self.addCleanup(env.stop)

    def test_calculator_operations_and_errors(self):
        for operation, expected in [('add', 12), ('sub', 4), ('mul', 32), ('div', 2)]:
            self.assertEqual(calculator.invoke({'first_num': 8, 'second_num': 4,
                                               'operation': operation})['result'], expected)
        for args in [dict(first_num=1, second_num=0, operation='div'),
                     dict(first_num=float('inf'), second_num=1, operation='add'),
                     dict(first_num=1e308, second_num=1e308, operation='mul')]:
            self.assertIn('error', calculator.invoke(args))
        with self.assertRaises(ValueError):
            calculator.invoke({'first_num': 1, 'second_num': 2, 'operation': 'eval'})

    def test_search_results_and_failure(self):
        with patch('chatbot_tools.DDGS') as ddgs:
            ddgs.return_value.text.return_value = SEARCH
            result = duckduckgo_search.invoke({'query': 'Python official website'})
            self.assertEqual(result['results'][0]['url'], 'https://www.python.org/')
            self.assertEqual(ddgs.return_value.text.call_args.kwargs['backend'], 'duckduckgo')
            ddgs.return_value.text.side_effect = RuntimeError('network unavailable')
            self.assertIn('error', duckduckgo_search.invoke({'query': 'Python'}))

    def test_stock_quote_errors_and_secret_redaction(self):
        response = Mock()
        response.json.return_value = QUOTE
        with patch('chatbot_tools.requests.get', return_value=response) as get:
            result = get_stock_price.invoke({'symbol': 'ibm'})
            self.assertEqual(result['symbol'], 'IBM')
            self.assertEqual(result['price'], 123.45)
            self.assertEqual(result['latest_trading_day'], '2026-11-05')
            self.assertEqual(get.call_args.kwargs['timeout'], 15)
            self.assertNotIn('test-key', json.dumps(result))
            response.json.return_value = {'Information': 'API quota reached'}
            self.assertIn('error', get_stock_price.invoke({'symbol': 'IBM'}))
            response.json.return_value = {}
            self.assertIn('error', get_stock_price.invoke({'symbol': 'BAD'}))
        with patch('chatbot_tools.requests.get', side_effect=requests.Timeout('apikey=test-key')):
            result = get_stock_price.invoke({'symbol': 'IBM'})
            self.assertIn('error', result)
            self.assertNotIn('test-key', json.dumps(result))
        with patch.dict(os.environ, {'ALPHAVANTAGE_API_KEY': ''}), patch('chatbot_tools.requests.get') as get:
            self.assertIn('error', get_stock_price.invoke({'symbol': 'IBM'}))
            get.assert_not_called()

    def test_empty_tool_call_is_valid_and_empty_answer_is_not(self):
        message = AIMessage(content='', tool_calls=[{'name': 'calculator',
            'args': {'first_num': 1, 'second_num': 2, 'operation': 'add'}, 'id': 'calc'}])
        self.assertIs(validate_ai_response(message), message)
        with self.assertRaises(ValueError):
            validate_ai_response(AIMessage(content=''))

    def test_three_tools_have_one_root_and_final_answer_only(self):
        calls = [
            {'name': 'calculator', 'args': {'first_num': 8, 'second_num': 4, 'operation': 'mul'}, 'id': 'calc'},
            {'name': 'duckduckgo_search', 'args': {'query': 'Python official website'}, 'id': 'search'},
            {'name': 'get_stock_price', 'args': {'symbol': 'IBM'}, 'id': 'stock'}]
        model = FakeMessagesListChatModel(responses=[
            AIMessage(content='Checking the tools now.', tool_calls=calls),
            AIMessage(content='32; Python: https://www.python.org/; IBM: 123.45, dated 2026-11-05.')])
        recorded = []
        response = Mock()
        response.json.return_value = QUOTE
        with tempfile.TemporaryDirectory() as directory, \
                patch('langgraph_backend.get_llm', return_value=model), \
                patch('chatbot_tools.DDGS') as ddgs, \
                patch('chatbot_tools.requests.get', return_value=response), \
                patch.object(RunTree, 'post', autospec=True,
                    side_effect=lambda run, *args, **kwargs: recorded.append(run)), \
                patch.object(RunTree, 'patch', autospec=True):
            ddgs.return_value.text.return_value = SEARCH
            path = Path(directory) / 'tools.sqlite3'
            with tracing_context(enabled=True):
                with closing(ConversationStore(path)) as store:
                    thread = store.create_thread()
                    answer = ''.join(store.query(thread, 'Use all three tools'))
                    visible = store.messages(thread)
                    saved = store.chatbot.get_state(store.config(thread)).values['messages']
                    wait_for_all_tracers()
                self.assertNotIn('Checking the tools', answer)
                self.assertEqual(len(visible), 2)
                self.assertEqual(visible[-1]['content'], answer)
                self.assertEqual(len([m for m in saved if m.type == 'tool']), 3)
                with closing(ConversationStore(path)) as reopened:
                    self.assertEqual(reopened.messages(thread), visible)
            roots = [run for run in recorded if run.parent_run_id is None]
            self.assertEqual([run.name for run in roots], ['chat_query'])
            tools = [run for run in recorded if run.run_type == 'tool']
            self.assertEqual({run.name for run in tools}, {'calculator', 'duckduckgo_search', 'get_stock_price'})
            self.assertTrue(all(run.trace_id == roots[0].id for run in recorded))
            self.assertTrue(all(run.extra['metadata']['thread_id'] == thread for run in tools))
            self.assertEqual(roots[0].outputs, {'messages': [visible[-1]]})

    def test_resume_after_model_fails_following_tool(self):
        fail = True
        def responder(state):
            if state['messages'][-1].type == 'human':
                return {'messages': [AIMessage(content='', tool_calls=[{'name': 'calculator',
                    'args': {'first_num': 3, 'second_num': 4, 'operation': 'add'}, 'id': 'one-calculation'}])]}
            if fail:
                raise RuntimeError('Model temporarily unavailable')
            return {'messages': [AIMessage(content='The result is 7.')]}
        original_calculate = calculator.func
        executions = []
        def counted_calculator(first_num: float, second_num: float, operation: str):
            executions.append(operation)
            return original_calculate(first_num, second_num, operation)
        with tempfile.TemporaryDirectory() as directory, patch.object(calculator, 'func', new=counted_calculator):
            path = Path(directory) / 'retry.sqlite3'
            with closing(ConversationStore(path, responder=responder)) as store:
                thread = store.create_thread()
                with self.assertRaises(RuntimeError):
                    list(store.query(thread, 'Calculate 3 + 4'))
                self.assertEqual(store.messages(thread), [{'role': 'user', 'content': 'Calculate 3 + 4'}])
                self.assertEqual(store.chatbot.get_state(store.config(thread)).next, ('chat_node',))
            fail = False
            with closing(ConversationStore(path, responder=responder)) as store:
                with self.assertRaises(ValueError):
                    list(store.query(thread, 'A new question before retry'))
                self.assertEqual(''.join(store.query(thread)), 'The result is 7.')
                self.assertEqual(len(store.messages(thread)), 2)
                self.assertEqual(len(executions), 1)


if __name__ == '__main__':
    unittest.main()

