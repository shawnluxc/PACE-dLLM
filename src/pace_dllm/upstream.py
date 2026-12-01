"""Adapter for the unmodified NVIDIA Fast-dLLM v1 threshold samplers."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
from threading import RLock
import sys

REVISION = "a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"
SOURCE_HASHES = {
    "llada": {
        "generate.py": "aed9a53c61e9ad49c30c45c32da898241845417bd43c12b88c66972e7acbd96a",
        "model/__init__.py": "1e50c30889851f7c96b7e6a0cc220b9e939ac47f9395cf9ef275540d50cf7429",
        "model/configuration_llada.py": "5a58ffb848ee7fa18c34ca9289d13aaec062d40bae694caa69552689417f7b06",
        "model/modeling_llada.py": "c60ed78a8f044c885f49c1ba0685b3cbb9c697232b4da85844c4a9cebc426459",
    },
    "dream": {
        "model/__init__.py": "189ed821ac35d2f757391df7acc932fe70b0bb06b7fcf03f2c1b3fdbfd4dff56",
        "model/configuration_dream.py": "440686d517b1da9d9b4c47637e85de6f0048b2f8908ff4773923c320402a160f",
        "model/generation_utils.py": "3b32243c808e77a0e9220f32664f81ff29fe52d8e891cdfdf926b15d516b1bdb",
        "model/generation_utils_block.py": "20ec315d3509835542d579f73c939d51521e4afd65c5a2444c79a75dec4c5819",
        "model/modeling_dream.py": "3f0dff3bc5829742703b73bfd40a134bf328fe2b1904985256f2e0e07f40665d",
    },
}


_import_lock = RLock()


def reference_modules(key):
    root = os.environ.get("FAST_DLLM_V1_ROOT")
    if not root or key not in {"llada", "dream"}:
        raise ValueError("Set FAST_DLLM_V1_ROOT to the pinned Fast-dLLM checkout and select llada or dream")
    with _import_lock:
        return _import_reference(Path(root).resolve() / "v1" / key, key)


@lru_cache(maxsize=4)
def _import_reference(folder, key):
    for name, expected in SOURCE_HASHES[key].items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} does not match Fast-dLLM {REVISION}")
    # Keep relative imports and HF class introspection bound to each backbone.
    package_name = "_pace_fast_dllm_v1_" + key
    model_folder = folder / "model"
    spec = importlib.util.spec_from_file_location(
        package_name, model_folder / "__init__.py",
        submodule_search_locations=[str(model_folder)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    modeling = importlib.import_module(f"{package_name}.modeling_{key}")
    if key == "dream":
        return modeling, importlib.import_module(f"{package_name}.generation_utils_block")

    # The LLaDA generator imports its CLI demo's model via an absolute name.
    # Leave the verified model registered under its own name for HF.
    aliases = {"model": package, "model.modeling_llada": modeling}
    previous = {name: sys.modules.get(name) for name in aliases}
    sys.modules.update(aliases)
    try:
        spec = importlib.util.spec_from_file_location(package_name + "_generate", folder / "generate.py")
        generate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generate)
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return modeling, generate
