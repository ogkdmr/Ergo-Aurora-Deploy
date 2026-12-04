"""Out-of-tree vLLM plugin: Amazon Ergo on Intel XPU (Aurora)."""

__version__ = "0.2.0"


def _register_chat() -> None:
    """Tokenizer, chat renderer and output parsers, all under the name `ergo`."""
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    if "ergo" not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register("ergo", "vllm_ergo_xpu.tokenizer", "ErgoTokenizer")
    if "ergo" not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register("ergo", "vllm_ergo_xpu.renderer", "ErgoRenderer")
    ReasoningParserManager.register_lazy_module("ergo", "vllm_ergo_xpu.parser", "ErgoParserReasoningAdapter")
    ToolParserManager.register_lazy_module("ergo", "vllm_ergo_xpu.parser", "ErgoParserToolAdapter")

    class ErgoForCausalLMConfig(VerifyAndUpdateConfig):
        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            # tokenizer_config.json names ErgoTokenizer, which HF AutoTokenizer can't load.
            if model_config.tokenizer_mode == "auto":
                model_config.tokenizer_mode = "ergo"

    MODELS_CONFIG_MAP.setdefault("ErgoForCausalLM", ErgoForCausalLMConfig)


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
    _register_chat()
