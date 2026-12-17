"""Datasets and input preparation for the generator."""

from negecad.data.cad_recode import MODES, CadRecodeDataset, sample_key
from negecad.data.mesh_input import MESH_MODES, MeshInput

__all__ = ["MESH_MODES", "MODES", "CadRecodeDataset", "MeshInput", "sample_key"]
