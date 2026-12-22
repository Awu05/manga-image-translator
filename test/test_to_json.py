"""JSON results for pages the pipeline stopped on early."""

import numpy as np

from manga_translator import Context
from server.to_json import to_translation


def test_a_page_with_no_text_has_no_translations():
    # Detection found nothing, so the pipeline returned before setting text_regions.
    ctx = Context(img_inpainted=np.zeros((8, 8, 3), dtype=np.uint8), debug_folder='blank-page')

    response = to_translation(ctx)

    assert response.translations == []
    assert response.debug_folder == 'blank-page'
