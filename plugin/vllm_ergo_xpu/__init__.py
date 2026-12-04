"""Out-of-tree vLLM plugin: Amazon Ergo on Intel XPU (Aurora)."""
import logging

__version__ = "0.2.0"

# The plugin uses internal vLLM APIs (vllm_xpu_kernels ops, the parser engine, the renderer and
# tokenizer registries, MODELS_CONFIG_MAP), which change between vLLM minor releases.
SUPPORTED_VLLM = "==0.26.*"

# A child of vLLM's logger, so messages share its handler, format and VLLM_LOGGING_LEVEL.
logger = logging.getLogger("vllm.ergo_xpu")


def supports_vllm(version: str) -> bool:
    """Whether vLLM `version` is in SUPPORTED_VLLM. Dev and local builds count (0.26.1.dev0+g568afb3a1);
    anything that is not a version string does not."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    try:
        return SpecifierSet(SUPPORTED_VLLM).contains(Version(version), prereleases=True)
    except (InvalidVersion, TypeError):
        return False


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
    _compose_ergo_parser()

    class ErgoForCausalLMConfig(VerifyAndUpdateConfig):
        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            # tokenizer_config.json names ErgoTokenizer, which HF AutoTokenizer can't load.
            if model_config.tokenizer_mode == "auto":
                model_config.tokenizer_mode = "ergo"
            # Strict thinking, as upstream serves Ergo (strict_thinking.py). It reads the Ergo tokenizer, and must be
            # in logits_processors for the V1 runner to fill in async-scheduled output ids before it reads them.
            from .strict_thinking import FQCN, enabled

            if enabled() and not model_config.skip_tokenizer_init and model_config.tokenizer_mode == "ergo":
                processors = list(model_config.logits_processors or [])
                if FQCN not in processors:
                    model_config.logits_processors = [*processors, FQCN]

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            # vLLM 0.26 runs custom logits processors on the V1 model runner only, and not with speculative
            # decoding, which refuses to start with one (the V2 runner would ignore it silently).
            from .strict_thinking import FQCN

            model_config = vllm_config.model_config
            processors = list(model_config.logits_processors or [])
            if FQCN not in processors:
                return
            reason = ("speculative decoding" if vllm_config.speculative_config is not None
                      else "the V2 model runner" if vllm_config.use_v2_model_runner else None)
            if reason is not None:
                model_config.logits_processors = [p for p in processors if p != FQCN] or None
                logger.warning("Ergo strict thinking is off: vLLM 0.26 runs no custom logits processors with %s",
                               reason)

    MODELS_CONFIG_MAP.setdefault("ErgoForCausalLM", ErgoForCausalLMConfig)


def _compose_ergo_parser() -> None:
    """With `--reasoning-parser ergo`, the server's parser is ErgoDelegatingParser, which gives the reasoning adapter
    the output's token ids when it parses a whole output (see parser.py). vLLM 0.26 composes every parser in
    ParserManager.get_parser and has no hook for a model's own composition (main has KimiK3Parser and others), so
    get_parser is wrapped, once."""
    from vllm.parser.parser_manager import ParserManager

    if getattr(ParserManager.get_parser, "ergo", False):
        return
    compose = ParserManager.get_parser   # bound to ParserManager

    def get_parser(cls, *args, **kwargs):
        from .parser import ergo_parser_class

        return ergo_parser_class(compose(*args, **kwargs))

    get_parser.ergo = True
    ParserManager.get_parser = classmethod(get_parser)


def register() -> None:
    """Entry point `vllm.general_plugins: ergo_xpu`. vLLM calls it in every process; idempotent."""
    import vllm

    # Before any vLLM API import: an incompatible vLLM may fail one, and should still get this warning.
    vllm_version = getattr(vllm, "__version__", "unknown")
    if not supports_vllm(vllm_version):
        logger.warning(
            "vllm-ergo-xpu %s supports vLLM %s, but this is vLLM %s. The plugin uses internal vLLM APIs, "
            "so expect import or runtime errors.", __version__, SUPPORTED_VLLM, vllm_version)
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
    logger.info("vllm-ergo-xpu %s registered ErgoForCausalLM and the ergo tokenizer, renderer and parsers "
                "(vLLM %s)", __version__, vllm_version)
