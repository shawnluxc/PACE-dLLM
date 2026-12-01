# PACE-dLLM

Run PACE-dLLM or the Fast-dLLM v1 threshold sampler on LLaDA-8B-Instruct and Dream-v0-Instruct-7B. Both methods use prefix KV caching by default.

## Install

Use Python 3.10–3.12. From the repository root, install the package and check out the pinned upstream model and sampler code in a sibling directory.

```sh
python -m pip install .
git clone --filter=blob:none --no-checkout https://github.com/NVlabs/Fast-dLLM.git ../Fast-dLLM
git -C ../Fast-dLLM sparse-checkout set v1/llada v1/dream
git -C ../Fast-dLLM checkout --detach a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b
export FAST_DLLM_V1_ROOT="$(cd ../Fast-dLLM && pwd)"
```

Model weights and tokenizers are loaded from pinned Hugging Face revisions on first use.

## Generate

```sh
pace-dllm --backbone llada --prompt "Explain why the sky is blue."
pace-dllm --backbone dream --method fast --prompt "Explain why the sky is blue."
```

The default method is `pace` and the default generation length is 512. Use `--length` to change it. Fast-dLLM uses fixed 32-token blocks and accepts lengths divisible by 32.

PACE adapts its commit window every four passes. On Dream it uses a fixed 32-token cache grid. On LLaDA it fixes the cache segment length to the window on segment entry. The default `reasoning` preset uses a 16–64 token window. For LLaDA code generation, `--preset humaneval` and `--preset mbpp` select the 24–36 token window and their corresponding token rules.

For repeated requests, load the model once.

```python
from pace_dllm.generation import Generator

model = Generator("dream", method="pace")
print(model.generate("Explain why the sky is blue."))
```

`generate()` returns text up to the first end-of-text or end-of-turn token. Use `generate_ids(input_ids, length=512)` with a single unpadded prompt to obtain the full generated token buffer.

## License

PACE-dLLM is licensed under the [Apache License, Version 2.0](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.md) for the upstream code and model terms.

## Citation

If you use PACE-dLLM in your research, please cite our [NeurIPS 2026 paper](https://arxiv.org/abs/2609.26249).

```bibtex
@inproceedings{lu2026pacedllm,
  title     = {{PACE-dLLM}: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models},
  author    = {Lu, Xiaocheng and Guo, Shuhan and Ma, Ziyue and Zhang, Jie and
               Liu, Jian and Guo, Jingcai and Che, Haoxuan and Guo, Song},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2609.26249}
}
```
