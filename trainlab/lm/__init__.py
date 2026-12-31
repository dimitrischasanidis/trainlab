"""Language modelling at GPU scale: the same question on a real task.

The CPU experiments use a task small enough to enumerate. This subpackage runs
the recipe and architecture comparisons on byte-level language modelling
(enwik8 by default) with models from about one to twenty-five million
parameters. It reuses ``Recipe``, the update rules, schedules, averaging and
budget accounting of the main package; only the data, the networks and the
training loop are new. See docs/GPU.md.
"""
from .data import ByteCorpus, load_corpus, synthetic_corpus
from .models import LM_ARCHITECTURES, LM_SIZES, build_lm
from .plans import LM_RECIPES, PRESETS, RunSpec, expand_preset
from .runtime import OutOfMemoryError, environment, pick_device
from .trainer import LMTrainer, configure_backend

__all__ = [
    "ByteCorpus",
    "load_corpus",
    "synthetic_corpus",
    "LM_ARCHITECTURES",
    "LM_SIZES",
    "build_lm",
    "LM_RECIPES",
    "PRESETS",
    "RunSpec",
    "expand_preset",
    "LMTrainer",
    "configure_backend",
    "environment",
    "pick_device",
    "OutOfMemoryError",
]
