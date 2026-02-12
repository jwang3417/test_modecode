# -*- encoding=utf-8 -*-

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
from sail import tf
import sail.common as S
import sail.model as M
from sail import initializers
from sail import layers as L
from sail.modules.base_module import Module


class GradNorm(Module):
    """This a grad norm module
    ref: GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks(https://arxiv.org/abs/1711.02257)
    this implimentation doesn't consider the loss decreasing rate(r) since in recommendation, the loss is not always descending

    Args:
        loss_names: a list of loss names, it is used for display name in tensorboard
        scale: the scale applied to grad norm loss
        loss_pow: the power applied to grad norm loss
        relative_diff: if use relative difference as loss
        epsilon: epsilon used to avoid divide 0 for relative difference

    """
    def __init__(self, loss_names, gnorm_weights_name='grad_norm_weights', scale=1.0, loss_pow=2.0, relative_diff=False, epsilon=1e-6):
        self._loss_names = loss_names
        self._scale = scale
        self._loss_pow = loss_pow
        self._relative_diff = relative_diff
        self._epsilon = epsilon

        n = len(self._loss_names)

        self._weights = tf.nn.softmax(M.get_variable(gnorm_weights_name, [n], initializers.Zeros()))

        for i in range(n):
            tf.summary.scalar('gradnorm_weight/{}'.format(loss_names[i]), self._weights[i])

    def _get_norm(self, grad):
        return (tf.reduce_sum(tf.multiply(grad, grad)))**0.5

    def get_weights(self):
        """Get the weights tensor (softmax normalized) for losses
        """
        return self._weights

    def call(self, losses, shared_inputs):
        """Get the grad norm loss and weighted loss
        Args:
            losses: a list of original losses
            shared_inupts: a list of a tensor of shared inputs for these losses

        Return:
            gnorm_loss: grad norm loss
            weighted_loss: weighted loss
        """
        if not isinstance(shared_inputs, list):
            shared_inputs = [shared_inputs]

        grads  = [tf.gradients(loss, shared_inputs) for loss in losses]
        grads  = [tf.concat(gs, axis = 1) for gs in grads]

        gnorms = [self._get_norm(g) for g in grads]
        gnorms = tf.stop_gradient(tf.stack(gnorms, axis = 0))

        weights = self._weights
        n = len(self._loss_names)

        avgnorm = tf.reduce_sum(gnorms * weights) / n
        wgnorms = gnorms * weights

        grad_diff = tf.abs(wgnorms - avgnorm)
        if self._relative_diff:
            grad_diff = grad_diff / (avgnorm + self._epsilon)

        gnorm_loss = tf.reduce_sum(grad_diff ** self._loss_pow) * self._scale
        weighted_loss = tf.reduce_sum(tf.stack(losses, axis = 0) * tf.stop_gradient(weights))

        for i in range(n):
            tf.summary.scalar('gradnorm_gnorm/{}'.format(self._loss_names[i]), gnorms[i])
            tf.summary.scalar('gradnorm_wgnorm/{}'.format(self._loss_names[i]), wgnorms[i])

        return gnorm_loss, weighted_loss
