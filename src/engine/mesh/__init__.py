# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Triangle meshes of trained models (#58): the 2.5D survey mesh from the surface model (#59), the 3D mesh
by fusion of rendered depth (#60), and what makes either usable (#61): clean-up, decimation, checks, files."""

from engine.mesh.mesh import Mesh

__all__ = ["Mesh"]
