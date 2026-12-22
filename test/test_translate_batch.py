"""MangaTranslator.translate_batch results, run without models (detector and translator set to none)."""

import pytest
from PIL import Image

from manga_translator import Config, MangaTranslator

CONFIG = Config.model_validate({
    'detector': {'detector': 'none'},
    'translator': {'translator': 'none', 'target_lang': 'ENG'},
})


def make_translator():
    # models_ttl > 0 loads models lazily, so pages without text never load any.
    return MangaTranslator({'models_ttl': 60, 'kernel_size': 3})


def make_pages():
    return [Image.new('RGB', (64, 48), 'white'), Image.new('RGB', (32, 32), 'gray')]


@pytest.mark.asyncio
async def test_every_page_gets_a_result_image_and_debug_folder():
    pages = make_pages()

    results = await make_translator().translate_batch([(page, CONFIG) for page in pages], batch_size=2)

    assert [ctx.result.size for ctx in results] == [page.size for page in pages]
    assert all(isinstance(ctx.debug_folder, str) and ctx.debug_folder for ctx in results)


@pytest.mark.asyncio
async def test_page_whose_regions_are_all_filtered_still_gets_its_image(monkeypatch):
    translator = make_translator()

    async def filter_every_region(contexts_with_configs, batch_size):
        # What the translation stage leaves when every detected region is dropped,
        # e.g. text already in the target language.
        for ctx, _ in contexts_with_configs:
            ctx.result = None
            ctx.text_regions = []
        return contexts_with_configs

    monkeypatch.setattr(translator, '_batch_translate_contexts', filter_every_region)
    pages = make_pages()

    results = await translator.translate_batch([(page, CONFIG) for page in pages], batch_size=2)

    assert [ctx.result.size for ctx in results] == [page.size for page in pages]
