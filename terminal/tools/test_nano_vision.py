"""Small CPU-only checks for the Nano image subprocess. No model files required."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DEPENDENCIES = ("numpy", "torch", "PIL", "safetensors", "mistral_common", "cv2")
AVAILABLE = all(importlib.util.find_spec(name) for name in DEPENDENCIES)
if AVAILABLE:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    import nano_vision as vision


@unittest.skipUnless(AVAILABLE, "needs the Nano CPU image dependencies")
class TestNanoVision(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(vision, HIDDEN=16, MLP=32, HEADS=2, LAYERS=2, TEXT=24))
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng = torch.Generator().manual_seed(410)
        self.weights = {
            k: (torch.randn(shape, generator=rng) * 0.1 if len(shape) > 1 else torch.ones(shape)).bfloat16()
            for k, shape in vision._shapes().items()
        }
        self.image = Image.fromarray(np.arange(59 * 47 * 3, dtype=np.uint8).reshape(47, 59, 3))

    def test_grid(self):
        data = vision._preprocess(self.image, 1540)
        self.assertEqual(data.image.shape, (3, 56, 84))
        self.assertEqual(data.tokens, [10, 10, 10, 12, 10, 10, 10, 13])
        tiny = vision._preprocess(self.image, 28)
        self.assertEqual(tiny.image.shape, (3, 28, 28))
        self.assertEqual(tiny.tokens, [10, 13])
        with self.assertRaises(ValueError):
            vision._preprocess(self.image, 1541)

    def test_extract_and_encode(self):
        cfg = {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "num_hidden_layers": 2, "num_attention_heads": 2, "hidden_size": 16,
            "intermediate_size": 32, "patch_size": 14, "spatial_merge_size": 2,
            "rope_theta": 10000, "max_image_size": 1540, "mm_projector_id": "patch_merge",
            "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        }
        params = {"dim": 24, "norm_eps": 1e-5, "vision_encoder": cfg}
        (self.temp / "params.json").write_text(json.dumps(params))
        shard = self.temp / "test.safetensors"
        save_file({**self.weights, "language": torch.zeros(1)}, shard)
        index = {"weight_map": dict.fromkeys(self.weights, shard.name)}
        (self.temp / "consolidated.safetensors.index.json").write_text(json.dumps(index))
        packed = self.temp / "vision.safetensors"
        self.assertEqual(vision.extract(self.temp, packed), len(self.weights))
        with vision.safe_open(packed, framework="pt", device="cpu") as src:
            self.assertEqual(set(src.keys()), self.weights.keys())
            for key, tensor in self.weights.items():
                self.assertTrue(torch.equal(src.get_tensor(key), tensor))
        with self.assertRaises(FileExistsError):
            vision.extract(self.temp, packed)

        src, dst = self.temp / "test.png", self.temp / "test.f32"
        self.image.save(src)
        result = io.StringIO()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with contextlib.redirect_stdout(result):
            vision.main(["encode", "--input", str(src), "--output", str(dst), "--weights", str(packed),
                         "--max-edge", "56", "--threads", "1"])
        self.assertEqual(json.loads(result.getvalue()), {"ids": [10, 10, 12, 10, 10, 13], "cols": 2, "rows": 2})
        raw = np.fromfile(dst, dtype="<f4").reshape(4, 24)
        self.assertTrue(np.isfinite(raw).all())
        self.assertFalse(np.array_equal(raw[0], raw[1]))

    def test_reject_wrong_shape_and_nonfinite(self):
        packed = self.temp / "vision.safetensors"
        key = "vision_language_adapter.w_out.weight"
        save_file({**self.weights, key: self.weights[key][:1]}, packed)
        with self.assertRaisesRegex(ValueError, "w_out"):
            vision.NanoVision(packed)
        self.weights[key].fill_(float("nan"))
        save_file(self.weights, packed)
        with self.assertRaisesRegex(ValueError, "embeddings"):
            vision.NanoVision(packed).encode(self.image)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers reference")
    def test_pixtral_parity(self):
        from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
        from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
        from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

        config = PixtralVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, patch_size=14, image_size=84, hidden_act="silu")
        config._attn_implementation = "eager"
        ref = PixtralVisionModel(config).eval()
        tower = {}
        for name, value in self.weights.items():
            if not name.startswith("vision_encoder."):
                continue
            name = name.removeprefix("vision_encoder.")
            # Transformers stores the two components of a complex pair in separate half-heads.
            if name.endswith((".wq.weight", ".wk.weight")):
                value = value.reshape(2, 4, 2, 16).transpose(1, 2).reshape(16, 16)
            for original, hf in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj"),
                                 ("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
                name = name.replace(f".{original}.", f".{hf}.")
            tower[name] = value
        ref.load_state_dict(tower)

        projector = Mistral3MultiModalProjector(SimpleNamespace(
            vision_config=config, text_config=SimpleNamespace(hidden_size=24, rms_norm_eps=1e-5),
            spatial_merge_size=2, vision_feature_layer=-1, multimodal_projector_bias=False,
            projector_hidden_act="gelu_pytorch_tanh",
        )).eval()
        projector.load_state_dict({
            "norm.weight": self.weights["pre_mm_projector_norm.weight"],
            "patch_merger.merging_layer.weight": self.weights["patch_merger.merging_layer.weight"],
            "linear_1.weight": self.weights["vision_language_adapter.w_in.weight"],
            "linear_2.weight": self.weights["vision_language_adapter.w_out.weight"],
        })
        pixels = torch.from_numpy(vision._preprocess(self.image, 1540).image)
        with torch.inference_mode():
            hidden = ref(pixels.unsqueeze(0)).last_hidden_state[0]
            expected = projector(hidden, [(56, 84)])
            actual = vision._project(pixels, self.weights)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
