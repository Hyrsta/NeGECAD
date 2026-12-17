# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Execute generated CadQuery programs and export their solids as meshes.

A generated program can hang or crash the OpenCascade kernel, and CadQuery leaks memory. Each
program therefore runs in its own process with a timeout. The scoring pool must create these
processes from its workers, so it uses non-daemon workers.

CadQuery is imported when this module is imported, so that a forked child process does not
spend its timeout on the import.
"""

import logging
import os
from multiprocessing import Process
from multiprocessing.pool import Pool

import cadquery as cq
import trimesh

logger = logging.getLogger(__name__)

TESSELLATION_TOLERANCE = 0.001
ANGULAR_TOLERANCE = 0.1


class _NonDaemonProcess(Process):
    @property
    def daemon(self):
        return False

    @daemon.setter
    def daemon(self, value):
        pass


class NonDaemonPool(Pool):
    """A process pool whose workers can start child processes."""

    def Process(self, *args, **kwargs):
        process = super().Process(*args, **kwargs)
        process.__class__ = _NonDaemonProcess
        return process


def program_to_mesh(py_path: str, mesh_path: str) -> None:
    """Run the program in ``py_path`` and export its result ``r`` to ``mesh_path`` (STL).

    The program must leave a CadQuery ``Workplane`` in the variable ``r``. A failure is logged,
    and no file is written.
    """
    try:
        with open(py_path) as f:
            code = f.read()
        namespace = {"__name__": "__main__", "cq": cq}
        exec(code, namespace)
        compound = namespace["r"].val()
        vertices, faces = compound.tessellate(TESSELLATION_TOLERANCE, ANGULAR_TOLERANCE)
        mesh = trimesh.Trimesh([(v.x, v.y, v.z) for v in vertices], faces)
        if len(mesh.faces) <= 2:
            raise ValueError("the solid has fewer than three faces")
        mesh.export(mesh_path)
    except Exception as error:
        logger.info(
            "%s did not give a solid: %s: %s",
            os.path.basename(py_path),
            type(error).__name__,
            error,
        )


def program_to_mesh_with_timeout(py_path: str, mesh_path: str, timeout: float = 3) -> None:
    """Run :func:`program_to_mesh` in a child process and stop it after ``timeout`` seconds."""
    process = Process(target=program_to_mesh, args=(py_path, mesh_path))
    process.start()
    process.join(timeout)
    if process.is_alive():
        logger.info("%s timed out after %s s", os.path.basename(py_path), timeout)
        process.terminate()
        process.join()
