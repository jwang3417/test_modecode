#!/usr/bin/env python
# coding=utf8
from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

from sail import optimizers
import tensorflow as tf

from sail.feature import FeatureSlot
from sail.feature import FeatureColumnDense
from sail.feature import FeatureColumnV2
from sail.feature import FeatureColumn3D

from model_utils import add_tensor_summary

class FeatureRaw(object):
    def __init__(self,
                 slot_id,
                 fc_name,
                 dim,
                 allow_coverage_check):

        self._slot_id = slot_id
        self._fc_name = fc_name
        self._dim = dim
        self._feat_column = None
        self._feat_slice = []
        self._vec_raw = None
        self._bias_raw = None

        self._gen_raw_feat()

        if allow_coverage_check:
            self._feat_coverage_check()
    @property
    def slot_id(self):
        return self._slot_id
    @property
    def fc_name(self):
        return self._fc_name
    @property
    def dim(self):
        return self._dim
    def get_feat_column(self):
        return self._feat_column
    def get_feat_slice(self):
        return self._feat_slice
    def get_vec(self, idx = 0):
        assert self._vec_raw is not None, '{} does not have vec feature'.format(self._fc_name)
        assert isinstance(self._vec_raw, list) and idx < len(self._vec_raw), '{} {} not effective vec raw list'.format(self._fc_name, idx)
        return self._vec_raw[idx]
    def get_bias(self):
        assert self._bias_raw is not None, '{} does not have bias feature'.format(self._fc_name)
        return self._bias_raw
    def add_vec(self, dim, optimizer = None, exclude_norm_clip = False):
        pass
    def _gen_raw_feat(self):
        pass
    def _feat_coverage_check(self):
        self._feat_raw = self._vec_raw if self._vec_raw is not None else self._bias_raw
        self._feat_raw = self._feat_raw[0] if isinstance(self._feat_raw, list) else self._feat_raw
        if len(self._feat_raw.get_shape().as_list()) == 3:
            mask = tf.sign(tf.reduce_sum(tf.sign(tf.reduce_sum(tf.abs(self._feat_raw), axis=2)), axis=-1, keepdims=True))
        elif len(self._feat_raw.get_shape().as_list()) == 2:
            mask = tf.sign(tf.reduce_sum(tf.abs(self._feat_raw), axis=1, keepdims=True))
        else:
            raise ValueError
        add_tensor_summary('coverage_check/{}'.format(self._fc_name), mask)


class FeatureRawCategory2D(FeatureRaw):
    def __init__(self,
                 slot_id,
                 fc_name,
                 dim,
                 is_bias_slot = True,
                 is_vec_slot = True,
                 bias_opt = optimizers.FTRL(alpha=0.01, beta=1.0, lambda1=20.0),
                 vec_opt = optimizers.AdaGrad(alpha=0.025, beta=1.0, init_factor=0.01),
                 occurrence_threshold=8,
                 allow_coverage_check=False):
        self._is_bias_slot = is_bias_slot
        self._is_vec_slot = is_vec_slot
        self._bias_opt = bias_opt
        self._vec_opt = vec_opt
        self._occurrence_threshold = occurrence_threshold
        super(FeatureRawCategory2D, self).__init__(slot_id, fc_name, dim, allow_coverage_check)
    def _gen_raw_feat(self):
        fs = FeatureSlot(slot_id=self._slot_id,
                        bias_optimizer=self._bias_opt,
                        vec_optimizer=self._vec_opt,
                        occurrence_threshold=self._occurrence_threshold)
        self._feat_column = FeatureColumnV2(self._fc_name, fs)
        if self._is_bias_slot:
            self._bias_raw = self._feat_column.get_bias()
        if self._is_vec_slot:
            self._vec_raw = []
            for dim in self._dim:
                n_slice = fs.add_slice(dim)
                self._feat_slice.append(n_slice)
                self._vec_raw.append(self._feat_column.get_vector(n_slice))
    def add_vec(self, dim, optimizer = None, exclude_norm_clip = False):
        n_slice = self._feat_column.feature_slot.add_slice(dim, optimizer, exclude_norm_clip = exclude_norm_clip)
        self._feat_slice.append(n_slice)
        self._vec_raw.append(self._feat_column.get_vector(n_slice))
        self._dim.append(dim)
        return self._vec_raw[-1]

class FeatureShareCategory2D(FeatureRaw):
    def __init__(self,
                 slot_id,
                 fc_name,
                 shared_feat,
                 allow_coverage_check=False):
        self._shared_feat = shared_feat
        super(FeatureShareCategory2D, self).__init__(slot_id, fc_name, self._shared_feat._dim, allow_coverage_check)
    def _gen_raw_feat(self):
        fs = self._shared_feat.get_feat_column().feature_slot
        self._feat_column = FeatureColumnV2(self._fc_name, fs)
        self._vec_raw = []            
        for dim in self._shared_feat._dim:
            n_slice = fs.add_slice(dim)
            self._feat_slice.append(n_slice)
            self._vec_raw.append(self._feat_column.get_vector(n_slice))
    def add_vec(self, dim, optimizer = None, exclude_norm_clip = False):
        n_slice = self._feat_column.feature_slot.add_slice(dim, optimizer, exclude_norm_clip = exclude_norm_clip)
        self._feat_slice.append(n_slice)
        self._vec_raw.append(self._feat_column.get_vector(n_slice))
        self._dim.append(dim)
        return self._vec_raw[-1]
        
class FeatureRawCategory3D(FeatureRaw):
    def __init__(self,
                 slot_id,
                 fc_name,
                 dim,
                 max_len,
                 bias_opt = optimizers.FTRL(alpha=0.01, beta=1.0, lambda1=20.0),
                 vec_opt = optimizers.RMSPropV2(lr=0.02, momentum=0.99999, init_factor=0.005),
                 occurrence_threshold=8,
                 shared_feat=None,
                 allow_coverage_check=False):

        self._max_len = max_len
        self._bias_opt = bias_opt
        self._vec_opt = vec_opt
        self._shared_feat = shared_feat
        self._occurrence_threshold = occurrence_threshold
        super(FeatureRawCategory3D, self).__init__(slot_id, fc_name, dim, allow_coverage_check)

    def _gen_raw_feat(self):
        fs = None
        if self._shared_feat is not None:
            fs = self._shared_feat.get_feat_column().feature_slot
        else:
            fs = FeatureSlot(slot_id=self._slot_id,
                            bias_optimizer=self._bias_opt,
                            vec_optimizer=self._vec_opt,
                            occurrence_threshold=self._occurrence_threshold)
        self._feat_column = FeatureColumn3D(self._fc_name, self._max_len, fs)
        self._vec_raw = []
        if self._shared_feat is not None:
            self._dim = self._shared_feat._dim
            for sl in self._shared_feat.get_feat_slice():
                self._feat_slice.append(sl)
                self._vec_raw.append(self._feat_column.get_vector(sl))
        else:
            for dim in self._dim:
                n_slice = fs.add_slice(dim)
                self._feat_slice.append(n_slice)
                self._vec_raw.append(self._feat_column.get_vector(n_slice))


class FeatureRawDense(FeatureRaw):
    def __init__(self,
                 fc_name,
                 dim,
                 allow_coverage_check=False):
        super(FeatureRawDense, self).__init__(None, fc_name, dim, allow_coverage_check)
    def _gen_raw_feat(self):
        self._feat_column = FeatureColumnDense(self._fc_name, self._dim)
        self._vec_raw = [self._feat_column.get_tensor()]

