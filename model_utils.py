#!/usr/bin/env python
# coding=utf8
from __future__ import print_function
from __future__ import absolute_import
from __future__ import division
import sail.model as M
import tensorflow as tf
from sail import initializers
from sail import layers


def random_zero_sampling(tensor, sampling_rate):
    shape = tf.shape(tensor)
    zero_elements = tf.cast(tf.math.floor(sampling_rate * tf.cast(shape[0], tf.float32)), tf.int32)
    indices = tf.range(shape[0])
    indices = tf.random.shuffle(indices)
    m = indices < zero_elements
    m = tf.reshape(m, shape)
    zeros = tf.zeros(shape, dtype=tensor.dtype)
    fix_tensor = tf.where(m, zeros, tensor)
    return fix_tensor


def add_tensor_summary(name, tensor, first_n=10):
    tensor = tf.Print(tensor, [tf.shape(tensor), tensor], message=name, summarize=100, first_n=first_n)
    tf.compat.v1.summary.histogram(name.replace(':', '_'), tensor)
    tf.compat.v1.summary.scalar(name.replace(':', '_'), tf.reduce_mean(tensor))
    return tensor

def discretisize(f_name, val, factor, bucket_num, emb_sz, norm_f = 2.0):
    add_tensor_summary(f_name, val)
    if norm_f > 1:
        val_dis = tf.log(tf.math.maximum(val * factor, 0) + 1) / tf.log(norm_f) 
    else:
        val_dis = val * factor
    val_dis = tf.clip_by_value(tf.floor(val_dis), 0, bucket_num - 1)
    add_tensor_summary("{}_dis".format(f_name), val_dis)
    val_dis_index = tf.reshape(tf.cast(val_dis, tf.int32), [-1])
    val_dis_table = M.get_variable(name = "{}_table".format(f_name), shape = [bucket_num, emb_sz], initializer = initializers.VarianceScaling(scale=1., mode='fan_avg', distribution='uniform'))
    val_vec = tf.nn.embedding_lookup(val_dis_table, val_dis_index)
    return val_vec

def sequence_sum_pooling(seq_fc, seq_score_fc = None, mode = 'mix'):
    mask = seq_fc.get_feat_column().get_size_tensor()
    score = tf.ones_like(mask)
    score = tf.cast(score, dtype = seq_fc.get_vec().dtype)
    score = tf.expand_dims(score, 2)
    if seq_score_fc is not None:
        seq_vec = seq_score_fc.get_vec()
        if mode == 'max':
            max_v = tf.reduce_max(seq_vec, axis = 1, keepdims = True)
            eq_v = tf.equal(seq_vec, max_v)
            score = tf.cast(tf.where(eq_v, tf.ones_like(eq_v), tf.zeros_like(eq_v)), dtype = seq_fc.get_vec().dtype)
            score = tf.expand_dims(score, 2)
        elif mode == 'mix':
            w = M.get_variable("{}_score_w".format(seq_fc.fc_name), shape = (1,1), initializer = initializers.TruncatedNormal())
            b = M.get_variable("{}_score_b".format(seq_fc.fc_name), shape = (1,1), initializer = initializers.Zeros())
            score = tf.nn.sigmoid(tf.multiply(seq_vec, w) + b)
    mask = tf.clip_by_value(mask, 0, 1)
    tf.summary.histogram("seq_{}_length".format(seq_fc.fc_name), tf.reduce_sum(mask, axis = 1))
    eq = tf.equal(mask, tf.ones_like(mask))
    mask_n = tf.cast(tf.where(eq, tf.ones_like(eq), tf.zeros_like(eq)), dtype = seq_fc.get_vec().dtype)
    mask_n = tf.expand_dims(mask_n, 2)
    mix_score = tf.multiply(score, mask_n)
    output = seq_fc.get_vec()
    output = tf.multiply(output, mix_score)
    output = tf.reduce_sum(output, axis = 1)
    if seq_score_fc is not None:
        output = tf.Print(output, [seq_fc.get_vec()[0], seq_score_fc.get_vec()[0], mask[0], mask_n[0], score[0], mix_score, output], message='seq1_{}=== '.format(seq_fc.fc_name), summarize=100, first_n=10)
    else:
        output = tf.Print(output, [seq_fc.get_vec()[0], mask[0], mask_n[0], score[0], mix_score, output], message='seq0_{}=== '.format(seq_fc.fc_name), summarize=100, first_n=10)
    return output

def recall_at_k(predictions, top_k=[1, 5], example_weights=None, name='all'):
    max_k = max(top_k)
    _, indices = tf.nn.top_k(predictions, k=max_k, sorted=True)
    epsilon = 1.0e-6
    labels = tf.reshape(tf.range(0, tf.shape(predictions)[0]), [-1, 1])
    for k in top_k:
        top_k_indices = tf.slice(indices, [0, 0], [-1, k])
        tp = tf.cast(
          tf.reduce_any(
            tf.equal(top_k_indices, labels), axis=1), dtype=tf.float32)
        if example_weights is None:
          recall = tf.reduce_mean(tp)
        else:
          recall = tf.reduce_sum(tp * example_weights) / (tf.reduce_sum(example_weights) + epsilon)
        tf.summary.scalar("recall_k/{}_recall_at_{}".format(name, k), recall)

# def batch_softmax(user_embedding,
#                   group_embedding,
#                   labels,
#                   monitor_batch_recall = False,
#                   monitor_softmax_prob = False):
#     MIN_LOGITS = -1.0e6
#     MAX_LOGITS = 1.0e6
#     logits = tf.matmul(user_embedding, group_embedding, transpose_b = True)
#     num_row = tf.shape(logits)[0]
#     num_col = tf.shape(logits)[1]
#     onehot_labels = tf.eye(num_row, num_col)
#     Temp = 0.5 / tf.math.log(tf.cast(num_row, logits.dtype))
#     logits = logits * (1.0 / Temp)

#     logits = tf.clip_by_value(logits, MIN_LOGITS, MAX_LOGITS)
#     logits = logits - tf.reduce_mean(logits, axis = 1, keepdims = True)
#     if monitor_softmax_prob:
#         sfx_prob = tf.exp(tf.linalg.diag_part(logits)) / tf.reduce_sum(tf.exp(logits), axis=1)
#         add_tensor_summary("softmax_prob", sfx_prob)
#     if monitor_batch_recall:
#         recall_at_k(logits)
#         recall_at_k(logits, example_weights = labels)
#     loss_per_example = tf.nn.softmax_cross_entropy_with_logits_v2(labels=onehot_labels, logits=logits)
#     return logits, tf.reduce_mean(tf.multiply(labels, loss_per_example))
def batch_softmax(user_embedding,
                  group_embedding,
                  group_bias,
                  labels,
                  monitor_batch_recall = False,
                  monitor_softmax_prob = False, reduce_sum=False):
    MIN_LOGITS = -1.0e6
    MAX_LOGITS = 1.0e6
    logits = tf.matmul(user_embedding, group_embedding, transpose_b = True)
    num_row = tf.shape(logits)[0]
    num_col = tf.shape(logits)[1]
    onehot_labels = tf.eye(num_row, num_col)
    bias_broadcast = tf.expand_dims(tf.squeeze(group_bias), 0)
    logits = logits + tf.tile(bias_broadcast, [num_row, 1])
    Temp = 0.5 / tf.math.log(tf.cast(num_row, logits.dtype))
    logits = logits * (1.0 / Temp)

    logits = tf.clip_by_value(logits, MIN_LOGITS, MAX_LOGITS)
    logits = logits - tf.reduce_mean(logits, axis = 1, keepdims = True)
    if monitor_softmax_prob:
        sfx_prob = tf.exp(tf.linalg.diag_part(logits)) / tf.reduce_sum(tf.exp(logits), axis=1)
        add_tensor_summary("softmax_prob", sfx_prob)
    if monitor_batch_recall:
        recall_at_k(logits)
        recall_at_k(logits, example_weights = labels)
    loss_per_example = tf.nn.softmax_cross_entropy_with_logits_v2(labels=onehot_labels, logits=logits)
    return logits, tf.reduce_sum(tf.multiply(labels, loss_per_example)) if reduce_sum else tf.reduce_mean(tf.multiply(labels, loss_per_example))


def negative_sample(query_encoder, doc_encoder, qd_weight_matrix, sample_size):
    exclude_matrix = tf.eye(tf.shape(query_encoder)[0], tf.shape(doc_encoder)[0])
    exclude_matrix = tf.cast(exclude_matrix, dtype = tf.bool)
    min_weight_matrix = tf.reduce_min(qd_weight_matrix, axis = 1) - 1.
    min_weight_matrix = tf.tile(tf.reshape(min_weight_matrix, [-1,1]), [1, tf.shape(qd_weight_matrix)[1]])
    weight_matrix = tf.where(exclude_matrix, min_weight_matrix, qd_weight_matrix)
    sample_weights, sample_indices = tf.nn.top_k(weight_matrix, k = sample_size)
    sample_indices = tf.reshape(tf.transpose(sample_indices), [-1])
    neg_query_encoder = tf.tile(query_encoder, [sample_size, 1])
    neg_doc_encoder = tf.gather(doc_encoder, sample_indices)
    return tf.concat([neg_query_encoder, neg_doc_encoder], axis = 1)

def negative_sample_bias(query_encoder, doc_encoder, doc_encoder_bias, qd_weight_matrix, sample_size):
    exclude_matrix = tf.eye(tf.shape(query_encoder)[0], tf.shape(doc_encoder)[0])
    exclude_matrix = tf.cast(exclude_matrix, dtype = tf.bool)
    min_weight_matrix = tf.reduce_min(qd_weight_matrix, axis = 1) - 1.
    min_weight_matrix = tf.tile(tf.reshape(min_weight_matrix, [-1,1]), [1, tf.shape(qd_weight_matrix)[1]])
    weight_matrix = tf.where(exclude_matrix, min_weight_matrix, qd_weight_matrix)
    sample_weights, sample_indices = tf.nn.top_k(weight_matrix, k = sample_size)
    sample_indices = tf.reshape(tf.transpose(sample_indices), [-1])
    neg_query_encoder = tf.tile(query_encoder, [sample_size, 1])
    neg_doc_encoder = tf.gather(doc_encoder, sample_indices)
    neg_doc_encoder_bias = tf.gather(doc_encoder_bias, sample_indices)
    return neg_query_encoder, neg_doc_encoder,neg_doc_encoder_bias
