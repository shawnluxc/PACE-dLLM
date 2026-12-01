"""Single-prompt generation on LLaDA and Dream."""

from types import MethodType

import torch
from transformers import AutoTokenizer

from . import pace
from .upstream import reference_modules


MODELS = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", 126336),
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", 151666),
}
PRESETS = ("reasoning", "humaneval", "mbpp")


class _LLaDAFastModel:
    """Restore the original prompt on full forwards and apply the HumanEval logit rule."""

    def __init__(self, model, original_prompt, suppress_eos):
        self.model = model
        self.device = model.device
        self.original_prompt = original_prompt
        self.suppress_eos = suppress_eos

    def __call__(self, ids, **kwargs):
        if self.original_prompt is not None and kwargs.get("past_key_values") is None:
            ids = torch.cat((self.original_prompt, ids[:, self.original_prompt.shape[1]:]), dim=1)
        output = self.model(ids, **kwargs)
        if self.suppress_eos:
            output.logits[..., 126081] = -torch.inf
        return output


class Generator:
    def __init__(self, backbone, method="pace", *, device="cuda", cache_dir=None, offline=False):
        if backbone not in MODELS or method not in ("pace", "fast"):
            raise ValueError("Choose llada or dream with pace or fast")
        self.backbone, self.method = backbone, method
        repo, revision, self.mask_id = MODELS[backbone]
        modeling, self.sampler = reference_modules(backbone)
        options = dict(revision=revision, cache_dir=cache_dir, local_files_only=offline)
        self.tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True, **options)
        if backbone == "llada":
            cls = modeling.LLaDAModelLM
            config = modeling.LLaDAConfig.from_pretrained(repo, **options)
            config.flash_attention = method == "fast"
        else:
            cls = modeling.DreamModel
            config = modeling.DreamConfig.from_pretrained(repo, **options)
        self.model = cls.from_pretrained(repo, config=config, torch_dtype=torch.bfloat16, **options).to(device).eval()
        if backbone == "dream" and method == "fast":
            self.model._sample = MethodType(self.sampler.DreamGenerationMixin._sample, self.model)

    @torch.inference_mode()
    def generate_ids(self, input_ids, length=512, preset="reasoning"):
        """Generate a full buffer of token IDs from one unpadded prompt, excluding the prompt."""
        if preset not in PRESETS or length < 1:
            raise ValueError("Choose a supported preset and a positive generation length")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("Expected one nonempty tokenized prompt of shape [1, tokens]")
        ids = input_ids.to(self.model.device)
        if self.method == "pace":
            return pace.generate(self.model, ids, dream=self.backbone == "dream", mask_id=self.mask_id,
                                 length=length, preset=preset)
        if length % 32:
            raise ValueError("Fast-dLLM requires a generation length divisible by 32")
        if self.backbone == "llada":
            # Upstream treats every mask ID in its buffer as editable, including the prompt.
            # Hide prompt masks from the sampler and restore the real IDs for the model.
            original_prompt = None
            prompt_masks = ids.eq(self.mask_id)
            if prompt_masks.any():
                original_prompt = ids
                ids = ids.masked_fill(prompt_masks, self.tokenizer.eos_token_id)
            model = self.model
            if original_prompt is not None or preset == "humaneval":
                model = _LLaDAFastModel(model, original_prompt, suppress_eos=preset == "humaneval")
            output, _ = self.sampler.generate_with_prefix_cache(
                model, ids, steps=length // 32, gen_length=length, block_length=32,
                temperature=0., mask_id=self.mask_id, threshold=0.9)
        else:
            output = self.sampler.DreamGenerationMixin.diffusion_generate(
                self.model, ids, attention_mask=torch.ones_like(ids, dtype=torch.bool),
                max_new_tokens=length, steps=length // 32, block_length=32, temperature=0.,
                top_p=None, top_k=None, alg="confidence_threshold", alg_temp=0., threshold=0.9,
                dual_cache=False, output_history=False, return_dict_in_generate=True).sequences
        return output[:, ids.shape[1]:]

    def generate(self, prompt, length=512, preset="reasoning"):
        """Accept a user prompt or a chat history and return decoded text."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        if not messages:
            raise ValueError("A chat history must contain a message")
        prefill = messages[-1]["role"] == "assistant"
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=not prefill,
                                                  continue_final_message=prefill)
        ids = self.tokenizer([text], add_special_tokens=False, return_tensors="pt").input_ids
        tokens = self.generate_ids(ids, length, preset)[0].tolist()
        turn_end = "<|eot_id|>" if self.backbone == "llada" else "<|im_end|>"
        stop_ids = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids(turn_end)}
        end = next((i for i, token in enumerate(tokens) if token in stop_ids), len(tokens))
        return self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
