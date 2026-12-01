import pytest
import torch
from minisgl.layers.rotary import get_rope
from transformers import Qwen3Config
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


@pytest.mark.parametrize(
    "options",
    [
        {"factor": 1.0},
        {"factor": 4.0},
        {"factor": 4.0, "attention_factor": 1.5},
        {"factor": 4.0, "mscale": 2.0, "mscale_all_dim": 1.0},
    ],
)
def test_yarn_cos_sin_cache(options):
    scaling = {"rope_type": "yarn", "original_max_position_embeddings": 128, **options}
    config = Qwen3Config(
        hidden_size=128,
        head_dim=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_scaling=scaling,
    )
    inv_freq, scale = ROPE_INIT_FUNCTIONS["yarn"](config, torch.device("cpu"))
    positions = torch.tensor([0, 1, 127, 128, 511])
    angles = positions[:, None] * inv_freq
    expected = torch.cat((angles.cos(), angles.sin()), dim=-1) * scale

    rope = get_rope(128, 128, 512, 10000.0, tuple(scaling.items()))
    torch.testing.assert_close(rope._cos_sin_cache[positions], expected, atol=2e-5, rtol=2e-5)
