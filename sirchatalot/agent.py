'''
The agent loop: lets the model call tools across multiple bounded iterations
using the modern OpenAI tools protocol (assistant message with tool_calls,
role:"tool" results, parallel calls supported).
'''

import asyncio
import json
import re
from dataclasses import dataclass, field

from sirchatalot.config import ModelSpec
from sirchatalot.engine import Usage
from sirchatalot.logging_setup import get_logger
from sirchatalot.model_registry import ModelRegistry
from sirchatalot.tools import ToolContext, ToolRegistry, ToolResult

logger = get_logger('agent')


def _wants_web_search(text: str) -> bool:
    """Catch explicit search requests and common time-sensitive questions."""
    value = (text or '').casefold()
    explicit = ('search the web', 'web search', 'search online', 'search the internet',
                'look it up online', 'web par search', 'internet par search',
                'web search karo')
    if any(phrase in value for phrase in explicit):
        return True
    return bool(re.search(
        r'\b(latest|current|right now|today|tonight|live|real[- ]time)\b', value
    ) and re.search(
        r'\b(price|rate|weather|news|score|schedule|exchange|market|gold|silver|stock)\b',
        value,
    ))


def _safe_fallback_text(messages: list, turn_start: int) -> str:
    search_result = next((m.get('content', '') for m in reversed(messages[turn_start:])
                          if m.get('role') == 'tool'
                          and str(m.get('content', '')).startswith('Web search results')),
                         '')
    if search_result:
        return ('I found web results but could not summarize them reliably. '
                'Here are the sources:\n\n' + search_result)
    return 'I could not complete a reliable answer. Please try again.'


def _web_search_query(text: str) -> str:
    """Remove chat instructions from an explicit search request."""
    query = (text or '').strip()
    query = re.sub(r'(?i)^\s*(please\s+)?search\s+the\s+web\s+(for\s+)?', '', query)
    query = re.sub(r'(?i)^\s*(please\s+)?web\s+search\s+(for\s+)?', '', query)
    query = re.split(
        r'(?i)[.!?]\s*(?:use\s+web_search|include\s+(?:a\s+)?source|'
        r'give\s+(?:me\s+)?(?:a\s+)?source|provide\s+(?:a\s+)?source)',
        query, maxsplit=1,
    )[0]
    return query.strip(' .!?') or (text or '').strip()


def _status_for(call: dict) -> str:
    '''Human-readable one-liner about a tool call for the live status message.'''
    name = call['function']['name']
    try:
        args = json.loads(call['function']['arguments'] or '{}')
        if not isinstance(args, dict):
            args = {}
    except json.JSONDecodeError:
        args = {}
    if name == 'web_search':
        return f'🔍 Searching the web: {str(args.get("query", ""))[:80]}'
    if name == 'url_opener':
        return f'📄 Opening {str(args.get("url", ""))[:80]}'
    if name == 'semantic_search':
        return f'🗂 Searching documents: {str(args.get("text", ""))[:60]}'
    if name == 'read_file':
        return f'📖 Reading {str(args.get("filename", ""))[:60]}'
    if name == 'generate_image':
        return '🎨 Generating an image…'
    if name == 'save_memory':
        return '📝 Saving a memory…'
    if name.startswith('mcp__'):
        parts = name.split('__', 2)
        if len(parts) == 3:
            return f'🔧 {parts[1]}: {parts[2]}…'
    return f'🔧 {name}…'


def describe_calls(calls: list[dict]) -> str:
    return '\n'.join(_status_for(c) for c in calls)


@dataclass
class AgentOutcome:
    text: str
    messages: list
    spec: ModelSpec
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0    # priced per call with the model actually used
    media: list[bytes] = field(default_factory=list)
    images_generated: int = 0
    web_searches: list[dict] = field(default_factory=list)  # list of {'query': str, 'results_count': int}


async def run_turn(user_id: int, messages: list, registry: ModelRegistry,
                   tools: ToolRegistry, ctx: ToolContext, max_iterations: int = 5,
                   end_user: str | None = None, primary=None,
                   on_status=None, max_turn_tokens: int | None = None) -> AgentOutcome:
    '''
    Run one conversation turn. `messages` is mutated in place (assistant/tool
    messages are appended) and returned inside the outcome for persistence.
    `on_status` (async callable) receives human-readable tool activity updates.
    '''
    total_usage = Usage()
    cost_usd = 0.0
    media: list[bytes] = []
    turn_start = len(messages)
    schemas = tools.enabled_schemas(ctx)
    # identical calls within one turn are dispatched once
    call_cache: dict[tuple[str, str], ToolResult] = {}
    web_searches: list[dict] = []

    # Do not leave an explicit web request to a small local model's tool-choice
    # guess. Search once, then ask the model to answer from the returned results.
    web_schema = next((s for s in schemas
                       if s.get('function', {}).get('name') == 'web_search'), None)
    forced_web_search = bool(web_schema and _wants_web_search(ctx.user_message))
    if forced_web_search:
        query = _web_search_query(ctx.user_message)
        call_id = 'forced-web-search'
        call = {'id': call_id, 'type': 'function', 'function': {
            'name': 'web_search', 'arguments': json.dumps({'query': query})}}
        messages.append({'role': 'assistant', 'content': None, 'tool_calls': [call]})
        if on_status is not None:
            try:
                await on_status(_status_for(call))
            except Exception:
                logger.debug('Status callback failed', exc_info=True)
        result = await tools.dispatch(ctx, 'web_search', json.dumps({'query': query}))
        call_cache[('web_search', call['function']['arguments'])] = result
        messages.append({'role': 'tool', 'tool_call_id': call_id,
                         'content': result.for_model})
        # Track web search for visibility
        results_count = result.for_model.count('\n\n') if result.for_model else 0
        web_searches.append({'query': query, 'results_count': max(1, results_count)})
        logger.info('Dispatched explicit web search for user %s', user_id)

    for iteration in range(max_iterations):
        result, spec = await registry.complete(
            user_id, messages,
            tools=None if forced_web_search else (schemas or None),
            end_user=end_user, primary=primary
        )
        total_usage += result.usage
        cost_usd += result.usage.cost(spec)
        assistant = result.message

        if not assistant.get('tool_calls'):
            text = assistant.get('content') or ''
            if not text.strip():
                text = _safe_fallback_text(messages, turn_start)
            messages.append({'role': 'assistant', 'content': text})
            return AgentOutcome(text=text, messages=messages,
                                spec=spec, usage=total_usage, cost_usd=cost_usd,
                                media=media, images_generated=len(media), web_searches=web_searches)

        if forced_web_search:
            # A few local OpenAI-compatible models emit a textual tool marker
            # even when no tools were supplied. Do not make a second slow model
            # call or persist an orphan tool request; use this turn's results.
            text = _safe_fallback_text(messages, turn_start)
            messages.append({'role': 'assistant', 'content': text})
            return AgentOutcome(text=text, messages=messages,
                                spec=spec, usage=total_usage, cost_usd=cost_usd,
                                media=media, images_generated=len(media), web_searches=web_searches)

        messages.append(assistant)
        calls = assistant['tool_calls']
        logger.debug(f'Iteration {iteration}: model called '
                     f'{[c["function"]["name"] for c in calls]} (user {user_id})')
        if on_status is not None:
            try:
                await on_status(describe_calls(calls))
            except Exception:
                logger.debug('Status callback failed', exc_info=True)

        # dispatch only calls not seen before in this turn
        fresh: dict[tuple[str, str], asyncio.Task] = {}
        for call in calls:
            key = (call['function']['name'], call['function']['arguments'] or '')
            if key not in call_cache and key not in fresh:
                fresh[key] = asyncio.ensure_future(
                    tools.dispatch(ctx, call['function']['name'],
                                   call['function']['arguments']))
        if fresh:
            for key, tool_result in zip(fresh, await asyncio.gather(*fresh.values())):
                call_cache[key] = tool_result
        media_taken: set[tuple[str, str]] = set()
        for call in calls:
            key = (call['function']['name'], call['function']['arguments'] or '')
            tool_result = call_cache[key]
            messages.append({'role': 'tool', 'tool_call_id': call['id'],
                             'content': tool_result.for_model})
            # Track web searches for visibility
            if call['function']['name'] == 'web_search':
                try:
                    args = json.loads(call['function']['arguments'] or '{}')
                    query = args.get('query', '')
                    if query:
                        results_count = tool_result.for_model.count('\n\n') if tool_result.for_model else 0
                        web_searches.append({'query': query, 'results_count': max(1, results_count)})
                except Exception:
                    pass
            # a repeated call reuses the text but does not resend the media
            if key in fresh and key not in media_taken:
                media.extend(tool_result.images)
                media_taken.add(key)

        if max_turn_tokens is not None and (
                total_usage.prompt_tokens + total_usage.completion_tokens) >= max_turn_tokens:
            logger.warning(f'Agent hit the token budget ({max_turn_tokens}) '
                           f'for user {user_id}')
            break

    # iteration/token budget exhausted: force a final text answer
    logger.warning(f'Agent forcing a final answer for user {user_id}')
    result, spec = await registry.complete(user_id, messages, tools=None,
                                           end_user=end_user, primary=primary)
    total_usage += result.usage
    cost_usd += result.usage.cost(spec)
    text = result.message.get('content') or ''
    if result.message.get('tool_calls') or not text.strip():
        text = _safe_fallback_text(messages, turn_start)
    messages.append({'role': 'assistant', 'content': text})
    return AgentOutcome(text=text, messages=messages, spec=spec, usage=total_usage,
                        cost_usd=cost_usd, media=media, images_generated=len(media), web_searches=web_searches)
