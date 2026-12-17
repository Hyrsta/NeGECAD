"""NeGECAD: neural geometry encoding for CAD program reconstruction of curved surfaces.

Subpackages:

* :mod:`negecad.tokenizer` - the mesh tokenizer (encoder, occupancy pretraining, latent cache).
* :mod:`negecad.model` - the Qwen2-VL program generator and its input interface.
* :mod:`negecad.data` - the CAD-Recode dataset, point clouds and rendered views.
* :mod:`negecad.evaluation` - program execution and the reported metrics.
* :mod:`negecad.utils` - seeding and run provenance.
"""

__version__ = "1.0.0"
