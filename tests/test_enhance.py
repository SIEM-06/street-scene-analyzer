import numpy as np

from street_scene import enhance_ops as ops
from street_scene.config import EnhanceConfig
from street_scene.stages.enhance import conditional_enhance


def test_noise_estimate_tracks_true_sigma():
    rng = np.random.default_rng(0)
    flat = np.full((200, 200, 3), 128.0)
    for sigma in (5.0, 15.0):
        noisy = np.clip(flat + rng.normal(0, sigma, flat.shape), 0, 255).astype(np.uint8)
        # per-channel sigma is averaged into luma, so compare against the luma noise level
        luma_sigma = sigma * np.sqrt(0.114**2 + 0.587**2 + 0.299**2)
        assert abs(ops.noise_sigma(noisy) - luma_sigma) < 0.2 * luma_sigma + 0.5


def test_clean_scene_is_left_untouched(scene):
    out, report = conditional_enhance(scene.image, EnhanceConfig())
    assert report["applied"] == []
    assert out is scene.image


def test_dark_image_gets_gamma_and_becomes_brighter(scene):
    dark = (scene.image.astype(np.float32) * 0.25).astype(np.uint8)
    out, report = conditional_enhance(dark, EnhanceConfig())
    assert any(op.startswith("gamma") for op in report["applied"])
    assert ops.luma(out).mean() > 1.5 * ops.luma(dark).mean()
    assert report["diagnostics"]["mean_luma"] < 0.30


def test_haze_raises_the_haze_score(scene):
    hazy = (scene.image.astype(np.float32) * 0.4 + 230 * 0.6).astype(np.uint8)
    assert ops.haze_score(hazy) > ops.haze_score(scene.image) + 0.3
    _, report = conditional_enhance(hazy, EnhanceConfig())
    assert "dehaze" in report["applied"]


def test_force_all_runs_every_operation(scene):
    _, report = conditional_enhance(scene.image, EnhanceConfig(force_all=True))
    names = [op.split("(")[0] for op in report["applied"]]
    assert names == ["denoise", "white_balance", "dehaze", "gamma", "clahe"]


def test_operations_keep_shape_and_dtype(scene):
    for op in (ops.white_balance, ops.dehaze, ops.clahe, lambda im: ops.denoise(im, 10.0)):
        out = op(scene.image)
        assert out.shape == scene.image.shape and out.dtype == np.uint8
