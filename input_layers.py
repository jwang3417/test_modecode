#!/usr/bin/env python
# coding=utf8
from config import name_feature_map,name_feature_map,creator_features,inspiration_features,default_dim,match_features,session_features,seq_features,cross_match_features
from feature import FeatureRaw, FeatureRawCategory2D, FeatureRawCategory3D, FeatureRawDense,FeatureShareCategory2D
import tensorflow as tf
from sail import optimizers
import model_utils
import Attn_
import sail.modules as CORE
from sail import losses
from sail import initializers
# input_nn_init = initializers.TruncatedNormal(mean=0., stddev=1)
input_nn_init = initializers.HeNormal()


def input_layer(conf):
    fc_dict={}
    fc_vec_dict={}
    def _fc_parse(feature_names):
        fs_input=[]
        bias_input=[]
        input_dim=[]
        input_feature_columns=[]
        for name in feature_names:
            f_info = name_feature_map[name]
            fc = None
            fc_vec = None
            fc_bias = None
            if f_info["type"] == 0:
                if f_info["share_feature"]:
                    fc = FeatureShareCategory2D(f_info["slot"], f_info["name"], fc_dict[f_info["share_feature"]])
                else:
                    fc = FeatureRawCategory2D(f_info["slot"], f_info["name"], [f_info["dim"]], is_bias_slot=False, is_vec_slot=True)
                    # fc_bias = fc.get_bias()
                    # bias_input.append(fc_bias)
                fc_vec = fc.get_vec()
            elif f_info["type"]==1:
                if f_info["share_feature"]:
                    # print(f_info["name"],"share feature {}".format(f_info["share_feature"]))
                    fc = FeatureRawCategory3D(f_info["slot"], f_info["name"], [f_info["dim"]], f_info["topk"],shared_feat=fc_dict[f_info["share_feature"]])
                else:
                    fc = FeatureRawCategory3D(f_info["slot"], f_info["name"], [f_info["dim"]], f_info["topk"],
                                        vec_opt=optimizers.AdaGrad(alpha=0.025, beta=1.0, init_factor=0.01))
                fc_vec = model_utils.sequence_sum_pooling(fc)
            elif f_info["type"]==2:
                fc = FeatureRawDense(f_info["name"], f_info["dim"])
                fc_vec = fc.get_vec()
                if f_info["dim"] >64:
                    fc_vec = tf.nn.l2_normalize(fc_vec, axis=-1)
                    fc_vec = CORE.DenseTower(
                        name=name+"_tower",
                        output_dims=[32],
                        initializers=input_nn_init,
                        enable_batch_normalization=False
                    )(fc_vec)
                    f_info["dim"] = 32
            else:
                continue
            print("fc {}. shape {}".format(name, fc_vec.shape))
            fs_input.append(fc_vec)
            input_dim.append(f_info["dim"])
            input_feature_columns.append(fc.get_feat_column())
            fc_dict[name] = fc
            fc_vec_dict[name] = fc_vec
            
        return fs_input, bias_input, input_dim, input_feature_columns
            
    inspiration_input, inspiration_bias_input, inspiration_input_dim, inspiration_input_feature_columns = _fc_parse(inspiration_features)
    creator_input, creator_bias_input, creator_input_dim, creator_input_feature_columns = _fc_parse(creator_features)
    session_input, session_bias_input, session_input_dim, session_input_feature_columns = _fc_parse(session_features)
    cross_match_input, cross_match_bias_input, cross_match_input_dim, cross_match_input_feature_columns = _fc_parse(cross_match_features)

    match_input=[]
    match_bias_input=[]
    match_input_dim=[]
    match_input_feature_columns=[]

    for pair_names in match_features:
        if pair_names[2]=="att":
            q_info = name_feature_map[pair_names[0]]
            k_info = name_feature_map[pair_names[1]]
            fc_bias = None
            q_fc_vec=fc_dict[q_info["name"]].get_vec()
            q_fc_vec = tf.expand_dims(q_fc_vec, axis=1)
            fc = FeatureRawCategory3D(k_info["slot"], k_info["name"], [k_info["dim"]], k_info["topk"],shared_feat=fc_dict[k_info["share_feature"]])
            k_fc_vec = fc.get_vec()
            fc_length = fc.get_feat_column().get_size_tensor()
            fc_vec = Attn_.transformer_component(q_fc_vec,k_fc_vec, fc_length,k_info["name"],k_info["head_num"], k_info["dim"],k_info["dim"]/k_info["head_num"])
        elif pair_names[2]=="multiply":
            q_info = name_feature_map[pair_names[0]]
            k_info = name_feature_map[pair_names[1]]
            fc_bias = None
            q_fc_vec=fc_dict[q_info["name"]].get_vec()
            fc = fc_dict.get(k_info["name"])
            fc_vec = tf.multiply(q_fc_vec, model_utils.sequence_sum_pooling(fc))
        elif pair_names[2]=="dence_multiply":
            q_info = name_feature_map[pair_names[0]]
            k_info = name_feature_map[pair_names[1]]
            fc_bias = None
            q_fc_vec=fc_dict[q_info["name"]].get_vec()
            fc = fc_dict.get(k_info["name"])
            fc_vec = tf.multiply(q_fc_vec, fc.get_vec())
        match_input.append(fc_vec)
        match_input_dim.append(k_info["dim"])
        match_input_feature_columns.append(fc.get_feat_column())


    creator_raw_input = tf.concat(creator_input, axis=1)
    inspiration_raw_input = tf.concat(inspiration_input, axis=1)
    session_raw_input = tf.concat(session_input, axis=1)
    # inspiration_bias_input = tf.concat(inspiration_bias_input, axis=1)
    inspiration_bias_input=None
    match_raw_input = tf.concat(match_input, axis=1)
    cross_raw_match_input = tf.concat(cross_match_input, axis=1)


    ######seq att#############
    ATTN_MODULE_DIM=128
    def _seq(query_emb,seq_feature_list,seq_length,name):
        # lenth_slot = name_feature_map[length_feature_name]["slot"]
        # seq_length = fc_dict[length_slot].get_size_tensor()  # (B, L)
        print("{}_seq_length: {}".format(name,seq_length))
        seq_feature_emb_concat = tf.concat(seq_feature_list, axis=-1)
        # make transformer component
        seq_attention = Attn_.transformer_component(
            query_emb,
            seq_feature_emb_concat,
            seq_length,
            name+"_seq_transformer",
            nh=1,
            att_emb_size=ATTN_MODULE_DIM,
            output_emb_size=ATTN_MODULE_DIM)
        return seq_attention
    def _share_f(name):
        k_info = name_feature_map[name]
        print("{}_share_feature: {}".format(name,k_info["share_feature"]))
        if not k_info["share_feature"]:
            fc = FeatureRawCategory3D(k_info["slot"], k_info["name"], [k_info["dim"]], k_info["topk"],
                                    vec_opt=optimizers.AdaGrad(alpha=0.025, beta=1.0, init_factor=0.01))
            fc_dict[name]=fc
        else:
            fc = FeatureRawCategory3D(k_info["slot"], k_info["name"], [k_info["dim"]], k_info["topk"],shared_feat=fc_dict[k_info["share_feature"]])
        k_fc_vec = fc.get_vec()
        fc_length = fc.get_feat_column().get_size_tensor()
        return k_fc_vec,fc_length

    seq_input_list=[]
    f_7d_list=seq_features[0]
    seq_feature_7d_list,seq_7d_length=[],[]
    for f in f_7d_list:
        k_fc_vec,fc_length=_share_f(f)
        seq_feature_7d_list.append(k_fc_vec)
        seq_7d_length.append(fc_length)
    f_60d_list=seq_features[1]
    seq_60d_feature_list,seq_60d_length=[],[]
    for f in f_60d_list:
        k_fc_vec,fc_length=_share_f(f)
        seq_60d_feature_list.append(k_fc_vec)
        seq_60d_length.append(fc_length)
    query_emb =  tf.expand_dims(inspiration_raw_input, axis=1)
    seq_input_list.append(_seq(query_emb,seq_feature_7d_list,seq_7d_length[0],"7d"))
    seq_input_list.append(_seq(query_emb,seq_60d_feature_list,seq_60d_length[0],"60d"))
    seq_input = tf.concat(seq_input_list, axis=1)

    return  creator_raw_input, None, creator_input_feature_columns, inspiration_raw_input, inspiration_bias_input, inspiration_input_feature_columns,match_raw_input,session_raw_input,seq_input,cross_raw_match_input,fc_vec_dict
