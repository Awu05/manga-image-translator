"""The shared-mode worker's HTTP routes, with the translation models replaced by a stand-in."""

import pickle

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import manga_translator.mode.share as share
from manga_translator import Config, Context
from manga_translator.mode.share import restricted_loads

NONCE = 'test-nonce'


class StandInTranslator:
    """Reports progress and returns a Context the way MangaTranslator does, and records the streaming flag."""

    def __init__(self, params):
        self.hooks = []
        self.streaming_flags = []
        self._is_streaming_mode = False

    def add_progress_hook(self, hook):
        self.hooks.append(hook)

    async def _page(self, name):
        self.streaming_flags.append(self._is_streaming_mode)
        for hook in self.hooks:
            await hook(f'final_ready:{name}', False)
        return Context(
            result=Image.new('RGB', (4, 4)),
            text_regions=[],
            debug_folder=name,
            input=Image.new('RGB', (64, 64)),
            img_rgb='full page',
            mask='full page',
        )

    async def translate(self, image, config):
        return await self._page('stream-page')

    async def translate_batch(self, images_with_configs, batch_size):
        return [await self._page(f'batch-page-{i}') for i in range(len(images_with_configs))]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(share, 'MangaTranslator', StandInTranslator)
    shared = share.MangaShare({'nonce': NONCE})
    return shared, TestClient(shared.app(), headers={'X-Nonce': NONCE})


def web_ui_config():
    config = Config()
    config._web_frontend_optimized = True
    return config


def frames(body):
    """Splits a streamed response into (status, data) frames."""
    while body:
        size = int.from_bytes(body[1:5], 'big')
        yield body[0], body[5:5 + size]
        body = body[5 + size:]


def batch(client):
    response = client.post('/simple_execute/translate_batch', content=pickle.dumps({
        'images_with_configs': [(Image.new('RGB', (4, 4)), Config())] * 2, 'batch_size': 2,
    }))
    assert response.status_code == 200
    return restricted_loads(response.content)


def stream(client):
    response = client.post('/execute/translate', content=pickle.dumps({
        'image': Image.new('RGB', (4, 4)), 'config': web_ui_config(),
    }))
    assert response.status_code == 200
    return list(frames(response.content))


def test_batch_after_a_web_ui_page_returns_real_results(worker):
    shared, client = worker
    stream(client)

    batch(client)

    assert shared.manga.streaming_flags == [True, False, False]


def test_batch_progress_does_not_reach_the_next_web_ui_page(worker):
    shared, client = worker
    batch(client)

    progress = [data.decode() for status, data in stream(client) if status == 1]

    assert progress == ['final_ready:stream-page']


def test_results_carry_only_what_the_server_reads(worker):
    shared, client = worker

    pages = batch(client)

    assert [sorted(page) for page in pages] == [['debug_folder', 'result', 'text_regions']] * 2
    [(status, data)] = [frame for frame in stream(client) if frame[0] == 0]
    assert sorted(restricted_loads(data)) == ['debug_folder', 'result', 'text_regions']


def test_a_bad_request_does_not_leave_the_worker_locked(worker):
    shared, client = worker

    assert client.post('/simple_execute/no_such_method', content=pickle.dumps({})).status_code == 404
    assert client.post('/execute/no_such_method', content=pickle.dumps({})).status_code == 404

    assert client.get('/is_locked').json() == {'locked': False}
    batch(client)
