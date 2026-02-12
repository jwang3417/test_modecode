import tensorflow as tf

from sail import initializers
from sail import modules
from sail import layers
import sail.model as M


def din_attention(query, facts, mask, name):
    batch_size, max_len, dim = facts.get_shape().as_list()
    mask = tf.cast(mask, tf.float32)
    queries = tf.tile(tf.expand_dims(query, 1), [1, max_len, 1])
    din_all = tf.concat([queries, facts, queries - facts, queries * facts], axis=-1)
    scores = modules.DenseTower(
        name="din_attention_{}".format(name),
        output_dims=[16, 1],
        activations=[layers.Relu()] * 2,
        initializers=initializers.GlorotNormal(mode="fan_in"),
    )(din_all)
    scores = tf.squeeze(scores, -1)
    tf.summary.histogram("{}_attention_outputs".format(name), scores * mask)
    output = tf.reduce_sum(tf.expand_dims(scores * mask, -1) * facts, 1)
    return output

def transformer_component(query_input, action_list_input, action_sequence_length, name, nh=4, att_emb_size=8, output_emb_size=16):
    """
    query_input.shape = [batch_size, 1, embedding_dim]
    action_list_input.shape=[batch_size, sequence_len, embedding_dim]
    action_sequence_length.shape=(batch_size, seqence_maxlen) eg. [[1,1,1,0,0]] means len=3
    """
    col = query_input.get_shape().as_list()[-1]
    action_item_size = action_list_input.get_shape().as_list()[-1]
    print("col={}".format(col))
    print("{}. query_input {}".format(name, query_input))
    print("{}. action_list_input {}".format(name, action_list_input))

    Y_init = initializers.GlorotNormal(mode="fan_in")

    querys = modules.DenseTower(
        name="{}_trans_q".format(name), output_dims=[att_emb_size * nh], initializers=Y_init, activations=None,
        use_bias=False, use_weight_norm=False, use_learnable_weight_norm=False
    )(query_input)
    tf.summary.histogram("{}_trans_q".format(name), querys)

    keys = modules.DenseTower(
        name="{}_trans_k".format(name), output_dims=[att_emb_size * nh], initializers=Y_init, activations=None,
        use_bias=False, use_weight_norm=False, use_learnable_weight_norm=False
    )(action_list_input)
    tf.summary.histogram("{}_trans_k".format(name), keys)

    values = modules.DenseTower(
        name="{}_trans_v".format(name), output_dims=[output_emb_size * nh], initializers=Y_init, activations=None,
        use_bias=False, use_weight_norm=False, use_learnable_weight_norm=False
    )(action_list_input)
    tf.summary.histogram("{}_trans_v".format(name), values)

    print("querys {}".format(querys))
    print("keys {}".format(keys))
    print("values {}".format(values))

    querys = tf.stack(tf.split(querys, nh, axis=2))  # (head_num,batch,1,att_embedding_size)
    keys = tf.stack(tf.split(keys, nh, axis=2))  # (head_num,batch,seq_len,att_embedding_size)
    values = tf.stack(tf.split(values, nh, axis=2))  # (head_num,batch,seq_len,att_embedding_size)

    inner_product = tf.matmul(querys, keys, transpose_b=True) / (att_emb_size**0.5)  # (head_num,batch,seq_len,att_embedding_size)

    # mask
    mask = tf.expand_dims(action_sequence_length, 1)  # [batch, 1, seq_len]
    mask = tf.cast(mask, dtype=tf.float32)
    padding_num = -(2**15) + 1
    inner_product = inner_product + (1 - mask) * padding_num

    normalized_att_scores = tf.nn.softmax(inner_product)  # (head_num,batch,1,seq_len)
    tf.summary.histogram("{}_attention".format(name), normalized_att_scores)
    result = tf.matmul(normalized_att_scores, values)  # (head_num,batch,1,seq_len)
    result = tf.transpose(result, perm=[1, 2, 0, 3])  # (batch,1,head_num,seq_len)
    mha_result = tf.reshape(result, (-1, nh * output_emb_size))
    return mha_result