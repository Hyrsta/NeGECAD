"""The program generator and its input interface."""

from transformers import AutoProcessor

from negecad.model.collate import collate
from negecad.model.generator import NeGECADModel

__all__ = ["BASE_MODEL", "PROCESSOR_KWARGS", "NeGECADModel", "collate", "load_processor"]

BASE_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
PROCESSOR_KWARGS = dict(min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28, padding_side="left")


def load_processor():
    """The Qwen2-VL processor with the settings of every reported generator."""
    return AutoProcessor.from_pretrained(BASE_MODEL, **PROCESSOR_KWARGS)
