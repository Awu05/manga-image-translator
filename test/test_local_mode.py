"""Command-line batch mode: where pages are written and which translator they use."""

import json
import os

import pytest
from PIL import Image

from manga_translator.args import parser
from manga_translator.config import Translator
from manga_translator.mode.local import MangaTranslatorLocal


def make_chapter(tmp_path):
    chapter = tmp_path / 'Chapter 01'
    (chapter / 'extras').mkdir(parents=True)
    Image.new('RGB', (8, 8)).save(chapter / '001.png')
    Image.new('RGB', (8, 8)).save(chapter / 'extras' / 'bonus page.png')
    return chapter


async def run_local(monkeypatch, argv):
    """Runs `python -m manga_translator local <argv>` up to the per-page step, recording each page."""
    params = vars(parser.parse_args(['local', *argv]))
    translator = MangaTranslatorLocal(params)
    pages = []

    async def record_page(path, dest, page_params, config):
        pages.append((os.path.relpath(path, params['input'][0]), dest, config))
        return True

    monkeypatch.setattr(translator, 'translate_file', record_page)
    await translator.translate_path(params['input'][0], params['dest'], params)
    return pages


@pytest.mark.asyncio
async def test_folder_is_written_next_to_input_with_translated_suffix(monkeypatch, tmp_path):
    chapter = make_chapter(tmp_path)

    pages = await run_local(monkeypatch, ['-i', str(chapter)])

    output = str(tmp_path / 'Chapter 01-translated')
    assert sorted((source, dest) for source, dest, _ in pages) == [
        ('001.png', os.path.join(output, '001.png')),
        (os.path.join('extras', 'bonus page.png'), os.path.join(output, 'extras', 'bonus page.png')),
    ]


@pytest.mark.asyncio
async def test_translator_and_target_language_flags_override_config_file(monkeypatch, tmp_path):
    chapter = make_chapter(tmp_path)
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps({'translator': {
        'translator': 'sugoi', 'target_lang': 'CHS', 'translator_chain': 'sugoi:JPN;sugoi:ENG',
    }}))

    pages = await run_local(monkeypatch, [
        '-i', str(chapter), '--config-file', str(config_file),
        '--translator', 'custom_openai', '--target-lang', 'ENG',
    ])

    for _, _, config in pages:
        assert config.translator.translator == Translator.custom_openai
        assert config.translator.target_lang == 'ENG'
        assert config.translator.translator_chain is None


@pytest.mark.asyncio
async def test_target_language_alone_cannot_override_a_translator_chain(monkeypatch, tmp_path):
    chapter = make_chapter(tmp_path)
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps({'translator': {'translator_chain': 'sugoi:JPN;sugoi:ENG'}}))

    with pytest.raises(ValueError, match='--target-lang'):
        await run_local(monkeypatch, [
            '-i', str(chapter), '--config-file', str(config_file), '--target-lang', 'CHS',
        ])


@pytest.mark.asyncio
async def test_config_file_applies_when_no_flags_are_given(monkeypatch, tmp_path):
    chapter = make_chapter(tmp_path)
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps({'translator': {'translator': 'sugoi', 'target_lang': 'CHS'}}))

    pages = await run_local(monkeypatch, ['-i', str(chapter), '--config-file', str(config_file)])

    assert {(config.translator.translator, config.translator.target_lang) for _, _, config in pages} == {
        (Translator.sugoi, 'CHS'),
    }


def test_unknown_translator_is_rejected():
    with pytest.raises(SystemExit):
        parser.parse_args(['local', '-i', '.', '--translator', 'not-a-translator'])
