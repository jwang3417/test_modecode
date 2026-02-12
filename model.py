#!/usr/bin/env python
# coding=utf8
from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

import tensorflow as tf
import sail.model as M
import sail.modules as CORE
from sail import losses
from sail import initializers
from sail import optimizers
from sail import layers
from grad_norm import GradNorm
from config import SLOTNET_SLOTS, POSO_FEATURES, POSO_USER_GROUPS

import model_utils
import input_layers

nn_init = initializers.HeNormal()
nn_activation = layers.LeakyRelu()
# nn_activation = layers.Relu()


class Target(object):
    def __init__(self, name, idx, loss_type, weight=1, scale=1.0, filter_target=str()):
        self.name = name
        self.idx = idx
        self.loss_type = loss_type
        self.scale = scale
        self.filter_target = filter_target
        self.label = M.get_label(name, idx)
        self.weight = M.get_label("show", 0)
        if name.startswith("info"):
            self.weight = M.get_label("click", 1)
        elif name == "click":
            click_label = M.get_label(name, idx)
            dislike_label = M.get_label("dislike", 6)
            collection_label = M.get_label("collection", 2)
            shoot_label = M.get_label("shoot", 3)
            info_collection_label = M.get_label("info_collection", 4)
            cond_info_collection = tf.equal(info_collection_label, 1)
            info_shoot_label = M.get_label("info_shoot", 5)
            cond_info_shoot = tf.equal(info_shoot_label, 1)
            cond_not_dislike = tf.less(dislike_label, 1)
            cond_click = tf.equal(click_label, 1)
            cond_collection = tf.equal(collection_label, 1)
            cond_shoot = tf.equal(shoot_label, 1)
            cond = tf.logical_or(cond_click, cond_collection)
            cond = tf.logical_or(cond, cond_shoot)
            cond = tf.logical_or(cond, cond_info_collection)
            cond = tf.logical_or(cond, cond_info_shoot)
            cond = tf.logical_and(cond, cond_not_dislike)
            self.label = tf.cast(cond, click_label.dtype)
            self.weight = self.weight + self.label
        elif name == "collection":
            label = M.get_label(name, idx)
            dislike_label = M.get_label("dislike", 6)
            info_collection_label = M.get_label("info_collection", 4)
            cond_not_dislike = tf.less(dislike_label, 1)
            cond = tf.equal(label, 1)
            cond_info_collection = tf.equal(info_collection_label, 1)
            cond = tf.logical_or(cond, cond_info_collection)
            cond = tf.logical_and(cond, cond_not_dislike)
            self.label = tf.cast(cond, label.dtype)
        elif name == "shoot":
            label = M.get_label(name, idx)
            dislike_label = M.get_label("dislike", 6)
            info_shoot_label = M.get_label("info_shoot", 5)
            cond_not_dislike = tf.less(dislike_label, 1)
            cond = tf.equal(label, 1)
            cond_info_shoot = tf.equal(info_shoot_label, 1)
            cond = tf.logical_or(cond, cond_info_shoot)
            cond = tf.logical_and(cond, cond_not_dislike)
            self.label = tf.cast(cond, label.dtype)
        elif name == "strict_publish":
            label = M.get_label(name, idx)
            cond = tf.equal(label, 1)
            self.label = tf.cast(cond, label.dtype)
        elif name == "wide_publish":
            label = M.get_label(name, idx)
            cond = tf.equal(label, 1)
            self.label = tf.cast(cond, label.dtype)
        elif name !="dislike":
            label = M.get_label(name, idx)
            dislike_label = M.get_label("dislike", 6)
            cond_not_dislike = tf.less(dislike_label, 1)
            cond = tf.equal(label, 1)
            cond = tf.logical_and(cond, cond_not_dislike)
            self.label = tf.cast(cond, label.dtype)

        # # # 计算正样本和负样本数量
        # pos_mask = tf.cast(tf.greater(self.label, 0), self.label.dtype)
        # num_pos = tf.reduce_sum(pos_mask)
        # sample_num = tf.reduce_sum(self.weight)
        # mr = tf.minimum(1 - 6 * num_pos / sample_num, 0.9)
        # def f1(): 
        #     r_mask= model_utils.random_zero_sampling(self.weight,mr)
        #     mask =  self.label + r_mask
        #     return mask
        # def f2(): 
        #     mask = self.weight
        #     return mask
        # mask = tf.cond(tf.greater(mr, 0), f1, f2)
        # mask = mask > 0
        # self.weight = tf.where(mask, self.weight, tf.zeros_like(self.weight))

targets = [
    # Target("show", 0, losses.binary_cross_entropy),
    Target("click", 1, losses.binary_cross_entropy),
    Target("collection", 2, losses.binary_cross_entropy),
    Target("shoot", 3, losses.binary_cross_entropy),
    Target("info_collection", 4, losses.binary_cross_entropy),
    Target("info_shoot", 5, losses.binary_cross_entropy),
    # Target("dislike", 6, losses.binary_cross_entropy),
    Target("strict_publish", 7, losses.binary_cross_entropy), # TODO check slot
    Target("wide_publish", 8, losses.binary_cross_entropy) # TODO check slot    
    
]
dislike_label = M.get_label("dislike", 6)


class SailModel(object):
    def __init__(self, conf, use_poso=True):
        """
        Args:
            conf: Model configuration
            use_poso: Enable POSO (Personalized Cold Start Modules) for better cold-start user modeling
                     Set to True to use group-specific experts for low-active/high-active users
        """
        self.use_bn = False
        self.rank_pred = None
        self.recall_pred = None
        self.inspiration_embedding = None
        self.creator_embedding = None
        self.inspiration_input_feature_columns = None
        self.creator_input_feature_columns = None
        self.conf = conf
        
        # Original PLE parameters
        self.expert_num = 3
        self.task_num = len(targets)
        self.expert_dims = [1024, 512, 128] 
        self.gate_dims = [512, 128, self.expert_num]
        self.specific_dims = [128, 64]
        self.target_dims = [64, 32, 1]
        self.first_n = 100
        
        # POSO parameters
        self.use_poso = use_poso
        self.poso_user_groups = POSO_USER_GROUPS  # Number of user groups (2: low-active vs high-active)
        self.poso_gate_dims = [128, 64, self.poso_user_groups]  # POSO gate network dimensions
        
        self.build()
    
    def _extract_poso_features(self, fc_vec_dict):
        """
        Extract POSO features for user group classification.
        
        These features capture the user's publishing behavior and activity level,
        which are strong signals for distinguishing cold-start users from mature users.
        
        Args:
            fc_vec_dict: Dictionary of feature column vectors
            
        Returns:
            poso_features: Concatenated tensor of POSO features [batch, poso_feature_dim]
        """
        poso_feature_list = []
        
        for feat_name in POSO_FEATURES:
            if feat_name in fc_vec_dict:
                poso_feature_list.append(fc_vec_dict[feat_name])
                print("POSO feature added: {} with shape {}".format(feat_name, fc_vec_dict[feat_name].shape))
            else:
                print("Warning: POSO feature {} not found in fc_vec_dict, skipping.".format(feat_name))
        
        if len(poso_feature_list) == 0:
            raise ValueError("No POSO features found! Please check POSO_FEATURES configuration.")
        
        poso_features = tf.concat(poso_feature_list, axis=1)
        print("POSO features concatenated shape: {}".format(poso_features.shape))
        
        return poso_features
    
    def _build_poso_gate(self, poso_features):
        """
        Build POSO gate network for user group classification.
        
        The gate network takes personalized features and outputs weights for each user group.
        Group 0: Low-active users (cold-start, low publish, low engagement)
        Group 1: High-active users (mature creators, regular publishers, high engagement)
        
        Args:
            poso_features: POSO feature tensor [batch, poso_feature_dim]
            
        Returns:
            poso_gate_weights: Softmax-normalized weights [batch, poso_user_groups]
            low_active_mask: Boolean mask for low-active users (gate[:, 0] > 0.5)
        """
        poso_gate_output = CORE.DenseTower(
            name='poso_group_gate',
            output_dims=self.poso_gate_dims,
            activations=nn_activation,
            initializers=nn_init,
            enable_batch_normalization=self.use_bn,
            use_bias=True,
            last_layer_use_activation=False
        )(poso_features)
        
        poso_gate_weights = tf.nn.softmax(poso_gate_output, name='poso_gate_softmax')
        
        # Add monitoring
        tf.summary.histogram('poso/gate_weights_all', poso_gate_weights)
        tf.summary.scalar('poso/gate_weight_low_active_mean', tf.reduce_mean(poso_gate_weights[:, 0]))
        tf.summary.scalar('poso/gate_weight_high_active_mean', tf.reduce_mean(poso_gate_weights[:, 1]))
        
        # Monitor distribution of gate decisions
        low_active_mask = tf.greater(poso_gate_weights[:, 0], 0.5)
        low_active_ratio = tf.reduce_mean(tf.cast(low_active_mask, tf.float32))
        tf.summary.scalar('poso/low_active_ratio', low_active_ratio)
        
        return poso_gate_weights, low_active_mask
    
    def _build_group_experts(self, group_name, all_raw_input):
        """
        Build group-specific experts for a user group.
        
        Args:
            group_name: Name of the user group (e.g., 'low_active', 'high_active')
            all_raw_input: Concatenated input features
            
        Returns:
            group_expert_outputs: List of expert outputs for this group
        """
        group_expert_outputs = []
        
        # Dense experts for this group
        for idx in range(self.expert_num):
            expert_name = 'expert_{}_{}'.format(group_name, idx)
            deep_output = CORE.DenseTower(
                name=expert_name,
                output_dims=self.expert_dims,
                use_bias=True,
                enable_batch_normalization=self.use_bn,
                activations=nn_activation,
                initializers=nn_init,
                last_layer_use_activation=True
            )(all_raw_input)
            group_expert_outputs.append(deep_output)
            tf.summary.histogram('poso/{}_out'.format(expert_name), deep_output)
        
        return group_expert_outputs
    
    def _fuse_group_experts(self, low_active_experts, high_active_experts, poso_gate_weights):
        """
        Fuse experts from different user groups using POSO gate weights.
        
        Formula: expert_fused[i] = gate[0] * low_active_expert[i] + gate[1] * high_active_expert[i]
        
        Args:
            low_active_experts: List of expert outputs for low-active users
            high_active_experts: List of expert outputs for high-active users
            poso_gate_weights: POSO gate weights [batch, 2]
            
        Returns:
            fused_expert_outputs: List of fused expert outputs
        """
        fused_expert_outputs = []
        
        # Expand gate weights for broadcasting: [batch, 2] -> [batch, 1]
        gate_low = tf.expand_dims(poso_gate_weights[:, 0], axis=1)
        gate_high = tf.expand_dims(poso_gate_weights[:, 1], axis=1)
        
        for idx in range(self.expert_num):
            # POSO fusion: weighted combination
            fused_expert = gate_low * low_active_experts[idx] + gate_high * high_active_experts[idx]
            fused_expert_outputs.append(fused_expert)
            
            tf.summary.histogram('poso/fused_expert_{}'.format(idx), fused_expert)
        
        return fused_expert_outputs

    def build(self):
        # labels = M.get_label("label_relevance",0)
        creator_raw_input, _, creator_input_feature_columns, inspiration_raw_input, inspiration_bias_input, inspiration_input_feature_columns,match_raw_input,session_raw_input,seq_input,cross_raw_match_input,fc_vec_dict = input_layers.input_layer(self.conf)

        self.creator_input_feature_columns = creator_input_feature_columns
        self.inspiration_input_feature_columns = inspiration_input_feature_columns
        all_raw_input = tf.concat([creator_raw_input, inspiration_raw_input,session_raw_input,match_raw_input,seq_input,cross_raw_match_input], axis=1)
        
        # ===== POSO Module or Original PLE =====
        if self.use_poso:
            print("\n" + "="*80)
            print("Building POSO (Personalized Cold Start Modules)...")
            print("="*80)
            
            # Extract POSO features for user group classification
            poso_features = self._extract_poso_features(fc_vec_dict)
            
            # Build POSO gate network
            poso_gate_weights, low_active_mask = self._build_poso_gate(poso_features)
            self.low_active_mask = low_active_mask  # Save for monitoring
            
            # Build experts for low-active users (cold-start)
            low_active_experts = self._build_group_experts('low_active', all_raw_input)
            
            # Build experts for high-active users (mature creators)
            high_active_experts = self._build_group_experts('high_active', all_raw_input)
            
            # Fuse experts using POSO gate weights
            expert_outputs = self._fuse_group_experts(low_active_experts, high_active_experts, poso_gate_weights)
            
            print("POSO experts built and fused. Total experts: {}".format(len(expert_outputs)))
            print("="*80 + "\n")
        else:
            # Original PLE experts (without POSO)
            expert_outputs = []
            for idx in range(self.expert_num):
                deep_output = CORE.DenseTower(name='expert_' + str(idx),
                                              output_dims=self.expert_dims,
                                              use_bias=True,
                                              enable_batch_normalization=self.use_bn,
                                              activations=nn_activation,
                                              initializers=nn_init,
                                              last_layer_use_activation=True
                                              )(all_raw_input)
                expert_outputs.append(deep_output)
                tf.summary.histogram('expert_out_{}'.format(idx), deep_output)
            low_active_mask = None  # No POSO mask when disabled
        
        gates_output = []
        specific_outs = []
        for idx, task in enumerate(targets):
            task_gate_output = CORE.DenseTower(name='task_weight_tower_' + str(idx),
                                               output_dims=self.gate_dims,
                                                activations=nn_activation,
                                               initializers=nn_init,
                                               enable_batch_normalization=self.use_bn,
                                               use_bias=True,
                                               last_layer_use_activation=False
                                               )(all_raw_input)
            weight = tf.nn.softmax(task_gate_output)
            tf.summary.histogram('task_weights_{}'.format(task.name), weight)
            gates_output.append(weight)

            task_specific_output = CORE.DenseTower(name='task_specific_tower_' + str(idx),
                                                   output_dims=self.specific_dims,
                                                   initializers=nn_init,
                                                   activations=nn_activation,
                                                   enable_batch_normalization=self.use_bn,
                                                   use_bias=True,
                                                   last_layer_use_activation=True
                                                   )(all_raw_input)
            tf.summary.histogram('task_specific_tower_{}'.format(task.name), task_specific_output)
            specific_outs.append(task_specific_output)

        experts = tf.stack(expert_outputs, axis=2)  # batch, hidden, expert
        gates = tf.stack(gates_output, axis=2)  # batch, expert, task
        sb_output = tf.einsum('aij,ajk->aik', experts, gates)
        sb_output_unstack = tf.unstack(sb_output, axis=2)


        # ######slot net########################
        # slotnet_input = [seq_input]
        # for fc_name in SLOTNET_SLOTS:
        #     slotnet_input.append(fc_vec_dict[fc_name])
        # slotnet_input = tf.concat(slotnet_input, axis=1)
        # def slotnet_network(inputs, dim1, dim2, init=nn_init):
        #     output = CORE.DenseTower(
        #         name="slotnet_layer", output_dims=[dim1, dim2], initializers=init
        #     )(inputs)
        #     return output
        # ##############################

        all_preds = []
        all_losses = []
        all_labels = []
        all_loss_names = []
        for idx, target in enumerate(targets):
            task_input = tf.concat([sb_output_unstack[idx], specific_outs[idx]], axis=1)
            # slot_input = tf.concat([tf.stop_gradient(task_input), slotnet_input], axis=1)
            # slot_output = slotnet_network(slot_input,256,64)
            # final_task_input = tf.concat([task_input, slot_output], axis=1)
            final_task_input = task_input
            tf.summary.histogram('final_task_input_{}'.format(target.name), final_task_input)
            output = CORE.DenseTower(name=target.name + '_task_tower',
                                     output_dims=self.target_dims,
                                     initializers=nn_init,
                                     activations=nn_activation,
                                     enable_batch_normalization=self.use_bn,
                                     use_bias=True,
                                     last_layer_use_activation=False
                                     )(final_task_input)
            label = target.label
            loss_name = "{}_loss".format(target.name)
            all_loss_names.append(loss_name)
            logit = tf.reduce_sum(output, axis=1, keepdims=True)
            # Sample rate correction
            logit = layers.SampleRateCorrection(activation=None,
                                                name='sample_rate_correction')(logit)
            target_pred = tf.sigmoid(logit, name='oracle_pred_' + target.name)
            #mask
            mask = tf.greater(target.weight, 0)
            blabel = tf.boolean_mask(label, mask)
            blogit = tf.boolean_mask(logit, mask)
            bweight = tf.boolean_mask(target.weight, mask)
            target_loss = target.loss_type(
                y_label=blabel, y_pred=blogit, name=loss_name, weight=bweight
            )
            all_preds.append(target_pred)
            all_losses.append(target_loss)
            all_labels.append(label)
            tf.summary.histogram(target.name + '_pred', target_pred)
            tf.summary.scalar(target.name + '_loss', target_loss)
            
            # POSO-specific monitoring for publish tasks
            if self.use_poso and target.name in ['strict_publish', 'wide_publish']:
                # Analyze prediction distribution by user group
                pred_low_active = tf.reduce_mean(tf.boolean_mask(target_pred, low_active_mask))
                pred_high_active = tf.reduce_mean(tf.boolean_mask(target_pred, tf.logical_not(low_active_mask)))
                tf.summary.scalar('poso/{}_pred_low_active'.format(target.name), pred_low_active)
                tf.summary.scalar('poso/{}_pred_high_active'.format(target.name), pred_high_active)
        
        #loss norm
        grad_norm = GradNorm(loss_names=all_loss_names, scale=1e3)
        gnorm_loss, weighted_loss = grad_norm(all_losses, shared_inputs=all_raw_input)
        loss = tf.add_n([gnorm_loss, weighted_loss * len(all_loss_names)])
        tf.summary.scalar("loss_M/grad", gnorm_loss)
        tf.summary.scalar("loss_M/wloss", weighted_loss)
        # metric
        self.all_preds = all_preds
        self.all_losses = all_losses
        self.all_labels = all_labels
        self.all_losse_names = all_losses

    def run(self):

        # pred run step
        run_pred = M.RunStep(name="pred", run_type="INFERENCE")
        run_pred.add_feeds(M.get_all_input_feature_columns())
        for idx, target in enumerate(targets):
            run_pred.add_head(name=target.name + "_prediction", prediction=self.all_preds[idx])

        # train run step
        run_train = M.RunStep(name='train', run_type='TRAIN')
        for idx, target in enumerate(targets):
            run_train.add_head(name=target.name + "_pred", prediction=self.all_preds[idx],
                               label=self.all_labels[idx],
                               loss=self.all_losses[idx],
                               sample_rate=M.get_sample_rate())
        run_train.add_feeds(M.get_all_input_feature_columns())

        M.set_global_gradient_clip_norm(10000)
        M.compile(
            default_hidden_layer_optimizer=optimizers.AdaMom(lr=0.000005, ada_decay=.9999, mom_decay=.99,
                                                             init_factor=1.0),
            run_steps=[run_train, run_pred],
            num_estimated_bias_features=12000000,
            num_estimated_vec_features=12000000,
            cold_feature_filter_capacity=20000000,
        )
