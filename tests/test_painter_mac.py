import numpy as np
import pytest

from restoration.style.painter_mac import noise_amounts


def test_the_noise_schedule_is_the_one_the_other_painter_uses():
    """The expected numbers come from diffusers, for a 768 by 768 and a larger picture."""
    assert np.allclose(noise_amounts(2304), [1, 0.96223, 0.89466, 0.73897], atol=1e-4)
    assert np.allclose(noise_amounts(5000), [1, 0.91695, 0.78634, 0.55092], atol=1e-4)


def test_patches_go_back_to_where_they_came_from():
    mx = pytest.importorskip("mlx.core")
    from restoration.style.painter_mac import _from_patches, _to_patches

    latents = mx.random.normal((1, 32, 6, 8))
    patches = _to_patches(latents)
    assert patches.shape == (12, 128)
    assert mx.array_equal(_from_patches(patches, 3, 4), latents)
    # The first patch holds the top left block of every channel.
    assert mx.array_equal(patches[0], latents[0, :, :2, :2].reshape(-1))
