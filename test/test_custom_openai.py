"""custom_openai request tests using the real OpenAI SDK with a mocked HTTP transport."""

import json

import httpx
import openai
import pytest

from manga_translator.translators import custom_openai


async def send_request(monkeypatch, reasoning_effort):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            'id': 'test-completion', 'object': 'chat.completion', 'created': 0, 'model': 'test-model',
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': '<|1|>Hello'}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7},
        })

    client = openai.AsyncOpenAI(
        api_key='test-key', base_url='http://ollama.invalid/v1',
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setattr(custom_openai, 'CUSTOM_OPENAI_REASONING_EFFORT', reasoning_effort)
    monkeypatch.setattr(custom_openai.openai, 'AsyncOpenAI', lambda **kwargs: client)
    try:
        translator = custom_openai.CustomOpenAiTranslator(model='test-model', api_base='http://ollama.invalid/v1')
        result = await translator._request_translation('English', '<|1|>こんにちは')
    finally:
        await client.close()
    assert result == '<|1|>Hello'
    assert len(requests) == 1
    return requests[0]


@pytest.mark.asyncio
async def test_reasoning_effort_is_sent_when_configured(monkeypatch):
    payload = await send_request(monkeypatch, 'none')
    assert payload['reasoning_effort'] == 'none'


@pytest.mark.asyncio
async def test_reasoning_effort_is_omitted_by_default(monkeypatch):
    payload = await send_request(monkeypatch, '')
    assert 'reasoning_effort' not in payload
