"""ExecutorInstance -> worker requests, checked against the real MangaTranslator method signatures."""

import inspect
import pickle

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from manga_translator import Config, MangaTranslator
from manga_translator.mode.share import restricted_loads
from server.instance import ExecutorInstance

NONCE = 'test-nonce'


@pytest_asyncio.fixture
async def worker():
    """Stands in for the shared-mode worker: same nonce check, same unpickling, same kwargs call."""
    received = []

    async def simple_execute(request):
        if request.headers.get('X-Nonce') != NONCE:
            return web.Response(status=401, text='Nonce does not match')
        method_name = request.match_info['method_name']
        attributes = restricted_loads(await request.read())
        inspect.signature(getattr(MangaTranslator, method_name)).bind(None, **attributes)
        received.append((method_name, attributes))
        return web.Response(body=pickle.dumps(f'{method_name} ok'))

    app = web.Application()
    app.router.add_post('/simple_execute/{method_name}', simple_execute)
    server = TestServer(app)
    await server.start_server()
    yield server, received
    await server.close()


def make_instance(server, nonce=NONCE):
    return ExecutorInstance(ip=server.host, port=server.port, nonce=nonce)


@pytest.mark.asyncio
async def test_sent_batch_calls_translate_batch_with_every_image(worker):
    server, received = worker
    images = [Image.new('RGB', (4, 4)), Image.new('RGB', (8, 8))]
    config = Config()

    result = await make_instance(server).sent_batch(images, config, batch_size=2)

    assert result == 'translate_batch ok'
    [(method_name, attributes)] = received
    assert method_name == 'translate_batch'
    assert attributes['batch_size'] == 2
    pairs = attributes['images_with_configs']
    assert [image.size for image, _ in pairs] == [(4, 4), (8, 8)]
    assert all(isinstance(pair_config, Config) for _, pair_config in pairs)


@pytest.mark.asyncio
async def test_sent_calls_translate_with_image_and_config(worker):
    server, received = worker

    result = await make_instance(server).sent(Image.new('RGB', (4, 4)), Config())

    assert result == 'translate ok'
    [(method_name, attributes)] = received
    assert method_name == 'translate'
    assert attributes['image'].size == (4, 4)


@pytest.mark.asyncio
async def test_requests_without_the_worker_nonce_are_rejected(worker):
    server, received = worker

    with pytest.raises(Exception) as error:
        await make_instance(server, nonce=None).sent(Image.new('RGB', (4, 4)), Config())

    assert getattr(error.value, 'status_code', None) == 401
    assert received == []


@pytest.mark.asyncio
async def test_a_slow_batch_is_not_cut_off_by_a_total_time_limit(monkeypatch):
    import asyncio

    import aiohttp.client

    async def slow_batch(request):
        await asyncio.sleep(1.5)
        return web.Response(body=pickle.dumps('done'))

    app = web.Application()
    app.router.add_post('/simple_execute/{method_name}', slow_batch)
    server = TestServer(app)
    await server.start_server()
    # Stands in for aiohttp's 5 minute default, which a long batch would exceed.
    monkeypatch.setattr(aiohttp.client, 'DEFAULT_TIMEOUT', aiohttp.ClientTimeout(total=0.5))
    try:
        result = await make_instance(server).sent_batch([Image.new('RGB', (4, 4))], Config(), batch_size=1)
    finally:
        await server.close()

    assert result == 'done'
