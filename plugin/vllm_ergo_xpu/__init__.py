"""Out-of-tree vLLM plugin: Amazon Ergo on Intel XPU (Aurora)."""


def register() -> None:
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .config import ErgoConfig

    AutoConfig.register("ergo", ErgoConfig, exist_ok=True)
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY

        _CONFIG_REGISTRY["ergo"] = ErgoConfig
    except Exception:
        pass
    if "ErgoForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "ErgoForCausalLM", "vllm_ergo_xpu.model:ErgoForCausalLM"
        )
