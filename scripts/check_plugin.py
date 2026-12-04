#!/usr/bin/env python3
"""Will vLLM in this python load the Ergo plugin, and from where? A preflight for serving.

usage: <python> scripts/check_plugin.py [--installed]

Prints where `vllm_ergo_xpu` and its `ergo_xpu` entry point come from, then runs vLLM's own
plugin loader, as every vLLM process does. Fails unless ErgoForCausalLM and the `ergo`
tokenizer, renderer and parsers get registered, and vLLM is in the plugin's supported range
(the plugin itself only warns).

--installed (serve_ergo.sh with ERGO_PYTHON) first requires the plugin to be installed in this
python's own environment. The imported package and the distribution that provides the entry
point must both resolve, symlinks followed, into its site-packages, and that distribution's
RECORD must list the imported file. A checkout on PYTHONPATH, a .pth file or editable install
pointing at one, a symlinked copy, or a copy in the parent env of a --system-site-packages
venv all fail.

Exits 1 on any failure.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

GROUP, NAME, VALUE = "vllm.general_plugins", "ergo_xpu", "vllm_ergo_xpu:register"
INIT = "vllm_ergo_xpu/__init__.py"


def site_dirs() -> set[Path]:
    """This python's own site-packages: not a --system-site-packages parent's, nor the user site."""
    return {Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}


def metadata_dir(dist) -> Path | None:
    """The distribution's own *.dist-info directory, symlinks resolved; None if importlib keeps no path."""
    path = getattr(dist, "_path", None)  # where importlib.metadata.PathDistribution keeps it
    return Path(path).resolve() if path is not None else None


def plugin_entry_points() -> list:
    """The ergo_xpu entry points vLLM's loader sees (one per distribution name, first on sys.path)."""
    return [ep for ep in importlib.metadata.entry_points(group=GROUP) if ep.name == NAME]


def provenance_problems(origin: str | None, eps: list, sites: set[Path]) -> list[str]:
    """Why the plugin imported from `origin` (its __init__.py), with entry points `eps`, is not
    an installation in `sites`. Empty if it is one."""
    if origin is None:
        return ["vllm_ergo_xpu is not importable"]
    init, inside = Path(origin).resolve(), " or ".join(sorted(map(str, sites)))
    problems = []
    if init.parent.parent not in sites:
        problems.append(f"vllm_ergo_xpu imports from {init.parent}, outside {inside}")
    if len(eps) != 1:
        problems.append(f"{len(eps)} {NAME} entry points in {GROUP}, expected 1")
    for ep in eps:
        meta = metadata_dir(ep.dist)
        label = f"{ep.dist.name} {ep.dist.version} at {meta}"
        if ep.value != VALUE:
            problems.append(f"{NAME} = {ep.value} ({label}), expected {VALUE}")
        if meta is None or meta.parent not in sites:
            problems.append(f"the {NAME} entry point comes from {label}, outside {inside}")
            continue
        leaving = sorted(f.name for f in meta.iterdir() if f.resolve().parent != meta)
        if leaving:  # e.g. an entry_points.txt symlinked from elsewhere
            problems.append(f"{label}: {', '.join(leaving)} resolve outside it")
        listed = [str(f) for f in ep.dist.files or ()]
        if INIT not in listed or Path(ep.dist.locate_file(INIT)).resolve() != init:
            problems.append(f"{label} provides the entry point, but its RECORD does not list {init}")
        # Every module it installed, since vLLM imports model.py, parser.py etc. only later.
        leaving = sorted(f for f in listed if f.startswith("vllm_ergo_xpu/")
                         and not any(Path(ep.dist.locate_file(f)).resolve().is_relative_to(s) for s in sites))
        if leaving:
            problems.append(f"{label}: {', '.join(leaving)} resolve outside {inside}")
    return problems


def git_revision(directory: Path) -> str | None:
    """`git describe --always --dirty` if `directory` is the plugin/ of a git checkout of this repo."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(directory), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() / "plugin" != directory.resolve():
            return None  # e.g. a venv's site-packages that happens to sit inside some repository
        return git("describe", "--always", "--dirty")
    except (OSError, subprocess.CalledProcessError):
        return None


def direct_url(dist) -> dict:
    """What pip recorded about where it installed `dist` from (PEP 610 direct_url.json), or {}."""
    try:
        return json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        return {}


def plugin_provenance() -> dict:
    """Which plugin code this python imports: its version and real directory, the distribution whose
    RECORD lists that code (None for the checkout's hand-written metadata), a revision when one is known
    (the git commit of a checkout's plugin/, else the commit pip recorded for a VCS install), and the
    URL pip installed it from."""
    import vllm_ergo_xpu

    init = Path(vllm_ergo_xpu.__file__).resolve()
    dist = next((d for d in importlib.metadata.distributions(name="vllm-ergo-xpu")
                 if INIT in {str(f) for f in d.files or ()} and Path(d.locate_file(INIT)).resolve() == init), None)
    pip = direct_url(dist) if dist else {}
    return {"version": vllm_ergo_xpu.__version__, "path": str(init.parent),
            "distribution": str(Path(dist.locate_file("")).resolve()) if dist else None,
            "revision": git_revision(init.parent.parent) or pip.get("vcs_info", {}).get("commit_id"),
            "source": pip.get("url")}


def registration_problems() -> list[str]:
    """Run vLLM's plugin loader, as every vLLM process does, and check what it registered."""
    allowed = os.environ.get("VLLM_PLUGINS")
    if allowed is not None and NAME not in allowed.split(","):
        return [f"VLLM_PLUGINS={allowed!r} does not include {NAME}"]
    import vllm
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    import vllm_ergo_xpu
    from vllm import ModelRegistry
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    problems = []
    if not vllm_ergo_xpu.supports_vllm(vllm.__version__):
        problems.append(f"vLLM {vllm.__version__} is outside the plugin's supported {vllm_ergo_xpu.SUPPORTED_VLLM}")
    if "ErgoForCausalLM" not in ModelRegistry.get_supported_archs():
        problems.append("vLLM's plugin loader did not register ErgoForCausalLM")
    registries = {"tokenizer": TokenizerRegistry.tokenizers, "renderer": RENDERER_REGISTRY.renderers,
                  "reasoning parser": ReasoningParserManager.lazy_parsers,
                  "tool parser": ToolParserManager.lazy_parsers}
    problems += [f"no {kind} named ergo is registered" for kind, names in registries.items() if "ergo" not in names]
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Will vLLM in this python load the Ergo plugin, and from where?")
    ap.add_argument("--installed", action="store_true",
                    help="also require the plugin to be installed in this python's environment")
    a = ap.parse_args(argv)
    spec = importlib.util.find_spec("vllm_ergo_xpu")
    origin = spec.origin if spec else None
    eps = plugin_entry_points()
    print(f"plugin: {Path(origin).resolve().parent if origin else 'not importable'}; entry points: "
          + (", ".join(f"{ep.dist.name} {ep.dist.version} at {metadata_dir(ep.dist)}" for ep in eps) or "none"))
    problems = provenance_problems(origin, eps, site_dirs()) if a.installed else []
    if not problems:
        try:
            problems = registration_problems()
        except Exception as e:  # e.g. register() raised
            problems = [f"loading the plugin raised {type(e).__name__}: {e}"]
    for problem in problems:
        print("FAIL", problem)
    if not problems:
        import vllm
        import vllm_ergo_xpu

        print(f"OK vLLM {vllm.__version__} registers vllm-ergo-xpu {vllm_ergo_xpu.__version__}"
              + (", installed in this environment" if a.installed else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    # Look where vLLM will. It starts as `python -m ...`, which puts the working directory first on sys.path,
    # where Python put this script's directory. In safe-path mode (-P, PYTHONSAFEPATH) it adds neither.
    if not sys.flags.safe_path and sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        sys.path[0] = os.getcwd()
    sys.exit(main())
