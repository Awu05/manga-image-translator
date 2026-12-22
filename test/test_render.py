import os
import cv2
import pytest
import numpy as np

from manga_translator.config import Direction, RenderConfig
from manga_translator.rendering import dispatch as dispatch_rendering, text_render
from manga_translator.utils import (
    TextBlock,
    visualize_textblocks,
)


RENDER_IMAGE_FOLDER = 'test/testdata/render'
os.makedirs(RENDER_IMAGE_FOLDER, exist_ok=True)

def save_result(path, img, regions):
    path = os.path.join(RENDER_IMAGE_FOLDER, path)
    cv2.imwrite(path, visualize_textblocks(img, regions))


@pytest.mark.asyncio
async def test_default_renderer():
    width, height = 1000, 1000
    img = np.zeros((height, width, 3))
    regions = [
        TextBlock(
            [[[10, 10], [200, 10], [10, 400], [200, 400]]],
            texts=['a', 'b','c', 'd', 'e', 'f'],
            translation='aaaaaa bbbbbbbbbbbb cccc ddddddddddd eeeeeeeeeeeeee fff'
        ),
        TextBlock(
            [[[410, 10], [900, 10], [410, 800], [900, 800]]],
            texts=['eng', 'pne'],
            translation=#'aaaaaa bbbbbbbbbbbb cccc' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd eeeeeeeeeeeeee fff' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd fff' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd ' \
                'normal english sentences can be hyphenated! ' \
                'Pneumonoultramicroscopicsilicovolcanoconiosis'
        ),
    ]
    for region in regions:
        region.target_lang = 'ENG'
        region.set_font_colors([255, 255, 255], [200, 200, 200])
        region.font_size = 100

    img_rendered = await dispatch_rendering(img, regions, hyphenate=False)
    save_result('default1.png', img_rendered, regions)


ARABIC = 'مرحبا يا صديقي، هل أنت مستعد للمغامرة؟'

def test_arabic_wraps_in_reading_order():
    text_render.set_font('')
    lines, widths = text_render.calc_horizontal_rtl(48, ARABIC, 300, 140)
    # Lines break at spaces only, keep the space after the comma,
    # and the sentence starts on the first line
    assert len(lines) > 1
    assert ' '.join(lines) == ARABIC
    assert lines[0].startswith('مرحبا')
    assert widths == [text_render.get_rtl_string_width(48, line) for line in lines]

def test_arabic_translation_is_rendered_as_is():
    # Shaping and right-to-left layout happen in the renderer, so the
    # translation keeps its logical order, Latin words and digits included
    region = TextBlock([[[10, 10], [200, 10], [10, 400], [200, 400]]], texts=['a'], translation='اقرأ manga كل يوم 3 مرات')
    region.target_lang = 'ARA'
    assert region.get_translation_for_rendering() == 'اقرأ manga كل يوم 3 مرات'

@pytest.mark.asyncio
async def test_default_renderer_arabic():
    width, height = 600, 600
    img = np.zeros((height, width, 3))
    region = TextBlock([[[10, 10], [500, 10], [10, 300], [500, 300]]], texts=['a'], translation=ARABIC)
    region.target_lang = 'ARA'
    region.set_font_colors([255, 255, 255], [0, 0, 0])
    region.font_size = 48

    blank = img.copy()
    img_rendered = await dispatch_rendering(img, [region], hyphenate=False)
    assert (img_rendered != blank).any()
    save_result('default_arabic.png', img_rendered, [region])


def test_latin_punctuation_keeps_word_spaces():
    text_render.set_font('')

    def rendered_width(text):
        box = text_render.put_text_horizontal(
            32, text, 400, 100, 'center', False, (0, 0, 0), (255, 255, 255), hyphenate=False
        )
        return box.shape[1]

    assert rendered_width('Wait! Stop.') > rendered_width('Wait!Stop.')


def test_explicit_line_breaks():
    text_render.set_font('')
    lines, _ = text_render.calc_horizontal(24, 'First\nSecond', 400, 200, hyphenate=False)
    columns, _ = text_render.calc_vertical(24, '東京\n大阪', 200)
    assert lines == ['First', 'Second']
    assert columns == ['東京', '大阪']


def test_wrap_without_hyphenation_preserves_words():
    text_render.set_font('')
    text = 'Look before you leap'
    lines, _ = text_render.calc_horizontal(24, text, 110, 200, hyphenate=False)
    assert len(lines) > 1 and ' '.join(lines) == text


def test_vertical_columns_balance_and_keep_commas_with_preceding_text():
    text_render.set_font('')
    columns, _ = text_render.calc_vertical(32, '甲乙丙丁、戊己', 128)
    assert sorted(map(len, columns)) == [3, 4]
    assert all(not column.startswith(('、', '︑')) for column in columns)


def test_vertical_long_vowel_mark_rotates():
    text_render.set_font('')
    box = text_render.put_text_vertical(32, 'ー', 64, 'center', (0, 0, 0), None, 0)
    _, _, width, height = cv2.boundingRect(box[:, :, 3])
    assert height > width > 0


def test_vertical_box_shorter_than_one_glyph():
    text_render.set_font('')
    box = text_render.put_text_vertical(32, '字', 8, 'center', (0, 0, 0), None, 0)
    assert box[:, :, 3].any()


def test_borderless_antialiasing_preserves_coverage():
    coverage = np.array([[0, 64, 128, 255]], dtype=np.uint8)
    box = text_render.add_color(coverage, (12, 34, 56), np.zeros_like(coverage), None)
    np.testing.assert_array_equal(box[:, :, 3], coverage)


@pytest.mark.asyncio
async def test_borderless_render_draws_ink():
    img = np.full((100, 220, 3), 255, dtype=np.uint8)
    region = TextBlock(
        [[[20, 20], [200, 20], [200, 80], [20, 80]]],
        texts=['Stop!'], translation='Stop!', target_lang='ENG', font_size=32,
    )
    rendered = await dispatch_rendering(img, [region], disable_font_border=True)
    assert np.any(rendered[20:80, 20:200] < 128)


def test_switching_fonts_refreshes_glyph_metrics():
    text_render.set_font('')
    default_width = text_render.get_char_glyph('W', 32, 0).metrics.horiAdvance
    try:
        text_render.set_font(os.path.join(text_render.BASE_PATH, 'fonts', 'comic shanns 2.ttf'))
        assert text_render.get_char_glyph('W', 32, 0).metrics.horiAdvance != default_width
    finally:
        text_render.set_font('')


def test_forced_direction_and_fractional_spacing():
    config = RenderConfig(direction='vertical', line_spacing=0.15)
    region = TextBlock([[[0, 0], [100, 0], [100, 20], [0, 20]]], texts=['abc'],
                       target_lang='ENG', direction=config.direction)
    assert config.line_spacing == 0.15
    assert region.vertical
    region._direction = Direction.h
    assert region.horizontal


@pytest.mark.asyncio
async def test_balloon_fit_keeps_art_and_neighboring_text_clear():
    page = np.full((200, 300, 3), 255, np.uint8)
    cv2.rectangle(page, (30, 10), (265, 190), (0, 0, 0), 1)
    blocks = [
        TextBlock([[[x, 30], [x + 24, 30], [x + 24, 170], [x, 170]]], texts=['text'],
                  translation='Where did you go?', font_size=24, target_lang='ENG')
        for x in (78, 198)
    ]
    mask = np.zeros((*page.shape[:2], 1), np.uint8)
    result = await dispatch_rendering(page.copy(), blocks, render_mask=mask, hyphenate=False)
    changed = (result != page).any(axis=2)
    assert not changed[mask[:, :, 0] == 0].any()
    assert not changed[:, :35].any() and not changed[:, 260:].any()
    assert not changed[:, 148:152].any()
    for offset in (0, 150):
        ink = np.where(changed[:, offset:offset+150])[1]
        assert np.ptp(ink) > 24  # Reclaimed blank space outside the narrow source column.


@pytest.mark.asyncio
async def test_balloon_fit_reclaims_space_behind_faint_hatching():
    page = np.full((200, 220, 3), 255, np.uint8)
    cv2.rectangle(page, (20, 10), (180, 190), (0, 0, 0), 1)
    # Light blush hatching: short strokes touching the outline, and long ones that
    # cross the source column and would join into one long line through it.
    for x in range(21, 170, 9):
        for y in range(40, 190, 30):
            if not 84 <= x <= 116:
                cv2.line(page, (x, y), (x + 10, y - 14), (200, 200, 200), 1)
    for y in range(60, 180, 40):
        cv2.line(page, (60, y), (140, y - 40), (200, 200, 200), 1)
    block = TextBlock([[[88, 30], [112, 30], [112, 170], [88, 170]]], texts=['text'],
                      translation="I'm coming again", font_size=24, target_lang='ENG')
    mask = np.zeros((*page.shape[:2], 1), np.uint8)
    result = await dispatch_rendering(page.copy(), [block], render_mask=mask, hyphenate=False)
    changed = (result != page).any(axis=2)
    assert not changed[mask[:, :, 0] == 0].any()
    assert not changed[:, :22].any() and not changed[:, 179:].any()  # stays inside the outline
    assert np.ptp(np.where(changed)[1]) > 80  # wider than the 24 px source column


@pytest.mark.asyncio
async def test_balloon_fit_does_not_spread_over_faint_gray_art():
    page = np.full((200, 220, 3), 190, np.uint8)
    page[:, 80:121] = 255  # borderless text on a white strip between light gray tones
    block = TextBlock([[[88, 30], [112, 30], [112, 170], [88, 170]]], texts=['text'],
                      translation="I'm coming again", font_size=24, target_lang='ENG')
    result = await dispatch_rendering(page.copy(), [block], hyphenate=False)
    changed = (result != page).any(axis=2)
    assert changed.any()
    assert not changed[:, :80].any() and not changed[:, 121:].any()


@pytest.mark.asyncio
async def test_balloon_fit_does_not_spread_over_light_screentone():
    page = np.full((200, 220, 3), 255, np.uint8)
    # Borderless text on a white strip between light halftone dots.
    for y in range(2, 200, 6):
        for x in range(2, 220, 6):
            if not 76 <= x <= 124:
                page[y:y + 2, x:x + 2] = 200 if (x + y) % 4 else 215
    block = TextBlock([[[88, 30], [112, 30], [112, 170], [88, 170]]], texts=['text'],
                      translation="I'm coming again", font_size=24, target_lang='ENG')
    result = await dispatch_rendering(page.copy(), [block], hyphenate=False)
    changed = (result != page).any(axis=2)
    assert changed.any()
    assert not changed[:, :76].any() and not changed[:, 126:].any()


@pytest.mark.asyncio
async def test_rotated_clipped_and_empty_regions():
    page = np.full((130, 240, 3), 255, np.uint8)
    mask = np.zeros(page.shape[:2], np.uint8)
    corners = cv2.boxPoints(((55, 62), (130, 52), 20)).astype(int)
    rotated = TextBlock([corners], texts=['abc'], translation='Hello!', angle=20,
                        font_size=32, target_lang='ENG')
    empty = TextBlock([[[150, 0], [220, 0], [220, 90], [150, 90]]],
                      texts=['x'], translation=' \n ', font_size=24)
    await dispatch_rendering(page, [rotated, empty], render_mask=mask, font_size_offset=3)
    changed = (page < 255).any(axis=2)
    assert changed.any() and not changed[mask == 0].any()
    assert rotated.font_size == 32
    # A blank translation draws nothing. Checked alone: on this plain white page the
    # tilted text may widen into the same area, as upright text already does.
    alone = np.full((130, 240, 3), 255, np.uint8)
    alone_mask = np.zeros(alone.shape[:2], np.uint8)
    await dispatch_rendering(alone, [empty], render_mask=alone_mask)
    assert not alone_mask.any() and (alone == 255).all()


@pytest.mark.asyncio
async def test_tilted_balloon_fit_reclaims_space_in_its_own_frame():
    page = np.full((220, 240, 3), 255, np.uint8)
    balloon = cv2.boxPoints(((120, 110), (110, 150), 20)).astype(np.int32)
    cv2.polylines(page, [balloon], True, (0, 0, 0), 1)
    column = cv2.boxPoints(((120, 110), (30, 100), 20)).astype(int)
    block = TextBlock([column], texts=['text'], translation='What?!', angle=20,
                      font_size=40, target_lang='ENG')
    mask = np.zeros(page.shape[:2], np.uint8)
    result = await dispatch_rendering(page.copy(), [block], render_mask=mask)
    changed = (result != page).any(axis=2)
    assert changed.any() and not changed[mask == 0].any()

    inside = np.zeros(page.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, balloon, 1)
    inside = cv2.erode(inside, np.ones((5, 5), np.uint8))
    assert not changed[inside == 0].any()  # stays inside the tilted outline
    ys, xs = np.nonzero(changed)
    across = xs * np.cos(np.deg2rad(20)) + ys * np.sin(np.deg2rad(20))
    assert np.ptp(across) > 45  # wider than the 30 px source column, along the tilt


def test_hyphenation_does_not_detach_punctuation(monkeypatch):
    from manga_translator.rendering import layout

    class Dictionary:
        def syllables(self, word):
            assert word == 'yourself'
            return ['your', 'self']

    monkeypatch.setattr(layout, 'select_hyphenator', lambda language: Dictionary())
    lines, lengths = layout.wrap_text('yourself!', 5, len, language='ENG')
    assert lines == ['your-', 'self!']
    assert lengths == [5, 5]
    assert layout.wrap_text('yourself!', 5, len)[0] == ['yourself!']


def test_compound_breaks_at_its_own_hyphen_without_a_dictionary(monkeypatch):
    from manga_translator.rendering import layout

    monkeypatch.setattr(layout, 'select_hyphenator', lambda language: None)
    assert layout.wrap_text('Eh, ah!? Kemotsume-san!?', 10, len, language='ENG')[0] == \
        ['Eh, ah!?', 'Kemotsume-', 'san!?']
    assert layout.wrap_text('art—no one', 4, len, language='ENG')[0] == ['art—', 'no', 'one']
    # A compound that fits stays whole, and hyphenate=False never splits it.
    assert layout.wrap_text('U-um...', 7, len, language='ENG')[0] == ['U-um...']
    assert layout.wrap_text('Kemotsume-san!?', 10, len)[0] == ['Kemotsume-san!?']


def test_hyphenation_keeps_opening_quotes_with_the_word(monkeypatch):
    from manga_translator.rendering import layout

    class Dictionary:
        def syllables(self, word):
            assert word == 'Kemotsume'
            return ['Ke', 'mot', 'sume']

    monkeypatch.setattr(layout, 'select_hyphenator', lambda language: Dictionary())
    lines, _ = layout.wrap_text('"Kemotsume"-san', 7, len, language='ENG')
    assert lines == ['"Kemot-', 'sume"-', 'san']


def test_fit_avoids_unnecessary_hyphenation(monkeypatch):
    from manga_translator.rendering import layout

    class Dictionary:
        def syllables(self, word):
            assert word == 'forward'
            return ['for', 'ward']

    monkeypatch.setattr(layout, 'select_hyphenator', lambda language: Dictionary())
    text_render.set_font('')
    width = text_render.get_string_width(32, 'forward')

    def fit(w):
        return text_render.fit_layout(32, 'forward', w, 140, False, None, 'ENG', True, None)

    (lines, _), shrink = fit(width - 4)
    assert lines == ['forward']
    assert 1 < shrink < 1.12
    (lines, _), _ = fit(max(text_render.get_string_width(32, word) for word in ('for-', 'ward')))
    assert lines == ['for-', 'ward']


@pytest.mark.asyncio
async def test_nearby_columns_can_widen_beyond_their_shared_rows():
    page = np.full((220, 200, 3), 255, np.uint8)
    page[:, [45, 157]] = 0
    blocks = [
        TextBlock([[[107, 20], [145, 20], [145, 92], [107, 92]]], texts=['a'],
                  translation='Hey, wait a minute.', font_size=35, target_lang='ENG'),
        TextBlock([[[71, 72], [108, 72], [108, 205], [71, 205]]], texts=['b'],
                  translation='Hey, wait.', font_size=35, target_lang='ENG'),
    ]
    result = await dispatch_rendering(page.copy(), blocks, hyphenate=False)
    reverse = await dispatch_rendering(page.copy(), blocks[::-1], hyphenate=False)
    np.testing.assert_array_equal(result, reverse)
    changed = (result != page).any(axis=2)
    assert np.ptp(np.where(changed[:72])[1]) > 38
    assert not changed[:, :46].any() and not changed[:, 157:].any()


@pytest.mark.asyncio
async def test_post_processing_respects_target_punctuation():
    from manga_translator.config import Config
    from manga_translator.manga_translator import MangaTranslator
    from manga_translator.utils import Context

    pipeline = MangaTranslator.__new__(MangaTranslator)
    pipeline.post_dict = None
    config = Config()
    config.translator.enable_post_translation_check = False
    ctx = Context(text_regions=[
        TextBlock([[[10, 10], [120, 10], [120, 80], [10, 80]]], texts=['私じゃない。'],
                  translation=text, target_lang=lang)
        for lang, text in [('ENG', '“It wasn’t me.”'), ('CHS', '“不是我。”')]
    ])
    processed = await pipeline._apply_post_translation_processing(ctx, config)
    assert [r.translation for r in processed] == ['“It wasn’t me.”', '「不是我。」']


def test_dense_vertical_translation_bounds_raster_size():
    text_render.set_font('')
    box = text_render.fit_text(300, '試験用の文章' * 20, 200, 400, True, 'center',
                               (0, 0, 0), (255, 255, 255), 'JPN', False, None)
    assert box.shape[0] <= 600 and box.shape[1] <= 300
    assert box[:, :, 3].any()


def test_cleanup_preserves_strokes_crossing_the_mask_or_ocr_line():
    from manga_translator.inpainting import clean_balloon_residue

    page = np.full((90, 60, 3), 255, np.uint8)
    region = TextBlock([[[15, 10], [45, 10], [45, 80], [15, 80]]], texts=['文'], translation='Text')
    mask = np.full(page.shape[:2], 255, np.uint8)
    mask[:, :20] = 0
    page[22, 17:28] = 0   # Crosses the mask boundary.
    page[38, 39:49] = 0   # Crosses the OCR polygon.
    page[43:77, 24] = 0   # Larger than a glyph.
    expected = page.copy()
    page[55:60, 30:33] = 150
    clean_balloon_residue(page, mask, [region])
    np.testing.assert_array_equal(page, expected)


@pytest.mark.parametrize('color, translation', [(215, 'Text'), (255, '')])
def test_cleanup_skips_tinted_balloons_and_untranslated_lines(color, translation):
    from manga_translator.inpainting import clean_balloon_residue

    page = np.full((50, 50, 3), color, np.uint8)
    page[21:24, 22:26] = 130
    original = page.copy()
    region = TextBlock([[[10, 10], [40, 10], [40, 40], [10, 40]]], texts=['文'], translation=translation)
    clean_balloon_residue(page, np.full(page.shape[:2], 255, np.uint8), [region])
    np.testing.assert_array_equal(page, original)
