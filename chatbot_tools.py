"""Read-only tools exposed to the chatbot through LangChain's tool interface."""
import math
import os
import re
from datetime import datetime, timezone
from typing import Literal

import requests
from ddgs import DDGS
from langchain_core.tools import tool


@tool
def duckduckgo_search(query: str) -> dict:
    """Search DuckDuckGo for up-to-date web information. Returns titles, links and snippets."""
    query = query.strip()
    if not query or len(query) > 500:
        return {'error': 'Enter a search query between 1 and 500 characters.'}
    try:
        results = list(DDGS(timeout=12).text(query, region='us-en', safesearch='moderate',
                                            max_results=5, backend='duckduckgo'))
        return {'query': query, 'source': 'DuckDuckGo', 'results': [
            {'title': row.get('title', ''), 'url': row.get('href', ''), 'snippet': row.get('body', '')}
            for row in results]}
    except Exception:
        return {'error': 'Web search is unavailable or rate-limited. Try again later.', 'source': 'DuckDuckGo'}


@tool
def calculator(first_num: float, second_num: float, operation: Literal['add', 'sub', 'mul', 'div']) -> dict:
    """Calculate using two numbers. Operations: add, sub (subtract), mul (multiply), div (divide)."""
    if not math.isfinite(first_num) or not math.isfinite(second_num):
        return {'error': 'Both numbers must be finite.'}
    if operation == 'div' and second_num == 0:
        return {'error': 'Division by zero is not allowed.'}
    if operation == 'add':
        result = first_num + second_num
    elif operation == 'sub':
        result = first_num - second_num
    elif operation == 'mul':
        result = first_num * second_num
    else:
        result = first_num / second_num
    if not math.isfinite(result):
        return {'error': 'The result is outside the supported numeric range.'}
    return {'first_num': first_num, 'second_num': second_num, 'operation': operation, 'result': result}


@tool
def get_stock_price(symbol: str) -> dict:
    """Get Alpha Vantage's latest available stock quote for a ticker such as AAPL or TSLA.

    Quotes may be delayed/end-of-day. Always report the returned trading date;
    never describe a quote as real-time unless the provider explicitly says so.
    """
    symbol = symbol.strip().upper()
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\^:-]{0,23}', symbol):
        return {'error': 'Provide a valid stock ticker symbol.'}
    api_key = os.environ.get('ALPHAVANTAGE_API_KEY')
    if not api_key:
        return {'error': 'Stock lookup requires ALPHAVANTAGE_API_KEY in the app environment.', 'symbol': symbol}
    try:
        response = requests.get('https://www.alphavantage.co/query',
            params={'function': 'GLOBAL_QUOTE', 'symbol': symbol, 'apikey': api_key}, timeout=15)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return {'error': 'The quote provider returned an invalid response.', 'symbol': symbol}
        if payload.get('Note') or payload.get('Information'):
            return {'error': 'The quote provider reports a quota or API access restriction. Try later or check your API plan.',
                    'symbol': symbol, 'source': 'Alpha Vantage'}
        quote = payload.get('Global Quote') or {}
        price = float(quote['05. price'])
        if not math.isfinite(price) or price < 0:
            raise ValueError('Invalid price')
        return {'symbol': quote.get('01. symbol', symbol), 'price': price,
                'latest_trading_day': quote.get('07. latest trading day'),
                'previous_close': quote.get('08. previous close'),
                'change': quote.get('09. change'), 'change_percent': quote.get('10. change percent'),
                'source': 'Alpha Vantage', 'quote_type': 'latest_available',
                'retrieved_at_utc': datetime.now(timezone.utc).isoformat()}
    except requests.RequestException:
        # Exceptions can contain URLs with credentials, so never return their text.
        return {'error': 'The quote provider could not be reached. Try again later.', 'symbol': symbol}
    except (ValueError, TypeError, KeyError):
        return {'error': 'No valid quote was available for this ticker.', 'symbol': symbol}


TOOLS = [duckduckgo_search, calculator, get_stock_price]
