# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Scale and elongation regularization added onto the parameter gradients (the opacity regularizer is in
the Adam step, #70)."""

from __future__ import annotations

import math

import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import GradientResources, PrimitiveStorage
from engine.config.config import RegularizationConfig


class Regularizer(ComputePass):
    KERNELS = {"regularization": ("losses/regularization.slang", "addRegularization")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, gradients: GradientResources,
                 cluster_visible: spy.Tensor, config: RegularizationConfig,
                 capacity: int) -> None:
        super().__init__(commands, kernels)
        self._primitive = primitive
        self._gradients = gradients
        self._cluster_visible = cluster_visible
        self.config = config
        self._capacity = capacity

    def record(self) -> None:
        config = self.config
        if config.scale_weight <= 0 and config.anisotropy_weight <= 0 and config.flatness_weight <= 0:
            return
        grads = self._gradients.params
        self._dispatch(self._k.regularization, "regularization",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            grad_log_scale_x=grads["log_scale_x"].storage,
            grad_log_scale_y=grads["log_scale_y"].storage,
            grad_log_scale_z=grads["log_scale_z"].storage,
            cluster_visible=self._cluster_visible.storage,
            w_scale=config.scale_weight,
            w_anisotropy=config.anisotropy_weight,
            log_max_anisotropy=math.log(max(config.max_anisotropy, 1.0)),
            w_flatness=config.flatness_weight)
