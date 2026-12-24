import numpy as np
import pytest
from PIL import Image

from emotion.config import CLASSES, SPLITS


def blob_image(seed, size=48):
    """A smooth random grey picture. Different seeds look clearly different."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 6), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.BICUBIC)


@pytest.fixture
def make_dataset(tmp_path):
    def make(per_class=3, where="dataset"):
        root = tmp_path / where
        seed = 0
        for split in SPLITS:
            for emotion in CLASSES:
                folder = root / split / emotion
                folder.mkdir(parents=True)
                n = per_class[split] if isinstance(per_class, dict) else per_class
                n = n[emotion] if isinstance(n, dict) else n
                for i in range(n):
                    blob_image(seed).save(folder / f"{i}.png")
                    seed += 1
        return root

    return make
