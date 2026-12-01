import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from pace_dllm.generation import Generator


def generator(backbone):
    gen = Generator.__new__(Generator)
    gen.backbone = backbone
    gen.method = "fast"
    gen.mask_id = 3
    gen.model = Mock(device=torch.device("cpu"))
    gen.tokenizer = Mock(eos_token_id=1, pad_token_id=1)
    return gen


class GenerationTests(unittest.TestCase):
    def test_llada_preserves_prompt_masks_at_each_full_forward(self):
        gen = generator("llada")
        prompt = torch.tensor([[2, 3, 3]])
        suffix = torch.full((1, 64), 3)
        full = torch.cat((prompt, suffix), dim=1)

        def sample(model, sampler_prompt, **kwargs):
            buf = torch.cat((sampler_prompt, suffix), dim=1)
            model(buf, use_cache=True)
            # Fast commits mask IDs up to the end of the current block.
            block = buf[:, :prompt.shape[1] + 32]
            block.masked_fill_(block.eq(3), 4)
            model(buf[:, -32:], past_key_values=[object()], use_cache=True)
            model(buf, use_cache=True)
            return buf.masked_fill(buf.eq(3), 4), 3

        gen.sampler = SimpleNamespace(generate_with_prefix_cache=sample)
        output = gen.generate_ids(prompt, 64)
        first, cached, second = (call.args[0] for call in gen.model.call_args_list)
        self.assertTrue(torch.equal(first, full))
        self.assertTrue(torch.equal(cached, suffix[:, :32]))
        self.assertTrue(torch.equal(second[:, :3], prompt))
        self.assertEqual(output.tolist(), [[4] * 64])

    def test_dream_attends_to_literal_eos_in_the_prompt(self):
        gen = generator("dream")
        prompt = torch.tensor([[2, 1, 5]])
        output = torch.full((1, 32), 4)
        sample = Mock(return_value=SimpleNamespace(sequences=torch.cat((prompt, output), dim=1)))
        gen.sampler = SimpleNamespace(DreamGenerationMixin=SimpleNamespace(diffusion_generate=sample))
        self.assertTrue(torch.equal(gen.generate_ids(prompt, 32), output))
        mask = sample.call_args.kwargs["attention_mask"]
        self.assertEqual(mask.tolist(), [[True, True, True]])

    def test_text_ends_at_first_eos_or_turn_end(self):
        for backbone, turn_end in (("llada", "<|eot_id|>"), ("dream", "<|im_end|>")):
            gen = generator(backbone)
            gen.tokenizer.convert_tokens_to_ids.side_effect = {turn_end: 2}.__getitem__
            for tokens, visible in (([4, 1, 5], [4]), ([4, 2, 5, 1], [4]), ([2, 5], []), ([4, 5], [4, 5])):
                with self.subTest(backbone=backbone, tokens=tokens):
                    gen.generate_ids = Mock(return_value=torch.tensor([tokens]))
                    gen.generate("Hello")
                    gen.tokenizer.decode.assert_called_with(visible, skip_special_tokens=True)
