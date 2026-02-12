#!/usr/bin/env python
# coding=utf8

#feature slot
# type 0 single,1 multi,2 dense,3 seq
default_dim = 16
id_dim = 64
uid_dim = 64
value_dim = 4
name_feature_map={
    "fc_gid": {"name": "fc_gid", "slot": 1027, "dim": id_dim, "share_feature":None,"type": 0},
    "fc_creator_id": {"name": "fc_creator_id", "slot": 1076, "dim": uid_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_country_code": {"name": "fc_ddc_query_country_code", "slot": 1100, "dim": default_dim, "topk": 3,"share_feature":None,"type": 1},
    "fc_ddc_query_id": {"name": "fc_ddc_query_id", "slot": 1095, "dim": id_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_language": {"name": "fc_ddc_query_language", "slot": 1094, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_search_cnt": {"name": "fc_ddc_query_search_cnt", "slot": 1093, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_g_basic_query_emb": {"name": "fc_g_basic_query_emb", "slot": 1082, "dim": 768, "share_feature":None,"type": 2},
    "fc_ddc_search_cnt_discrete": {"name": "fc_ddc_search_cnt_discrete", "slot": 1098, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_layer2": {"name": "fc_ddc_query_layer2", "slot": 1113, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_layer1": {"name": "fc_ddc_query_layer1", "slot": 1114, "dim": default_dim, "share_feature":None,"type": 0},
   "fc_ddc_query_layer3": {"name": "fc_ddc_query_layer3", "slot": 1399, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_layer4": {"name": "fc_ddc_query_layer4", "slot": 1400, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_llm_topic": {"name": "fc_ddc_query_llm_topic", "slot": 1116, "dim": default_dim, "share_feature":None,"type": 0},

    "fc_query_all_click_num_discrete": {"name": "fc_query_all_click_num_discrete", "slot": 1130, "dim": default_dim,"share_feature":None,"type": 0},
    "fc_query_click_num_discrete": {"name": "fc_query_click_num_discrete", "slot": 1128, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_collection_num_discrete": {"name": "fc_query_collection_num_discrete", "slot": 1125, "dim": default_dim,"share_feature":None,"type": 0},
    "fc_query_shoot_num_discrete": {"name": "fc_query_shoot_num_discrete", "slot": 1124, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_show_num_discrete": {"name": "fc_query_show_num_discrete", "slot": 1123, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_strict_video_num_discrete": {"name": "fc_query_strict_video_num_discrete", "slot": 1121,
                                           "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_video_num_discrete": {"name": "fc_query_video_num_discrete", "slot": 1119, "dim": default_dim, "share_feature":None,"type": 0},

    "fc_query_all_click_ctr": {"name": "fc_query_all_click_ctr", "slot": 1131, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_click_ctr": {"name": "fc_query_click_ctr", "slot": 1129, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_collection_ctr": {"name": "fc_query_collection_ctr", "slot": 1127, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_shoot_ctr": {"name": "fc_query_shoot_ctr", "slot": 1126, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_strict_video_ctr": {"name": "fc_query_strict_video_ctr", "slot": 1122, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_query_video_ctr": {"name": "fc_query_video_ctr", "slot": 1120, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_query_videos_emb": {"name": "fc_ddc_query_videos_emb", "slot": 1142, "dim": 512, "share_feature":None,"type": 2},
    "fc_csi_quality_level_v2": {"name": "fc_csi_quality_level_v2", "slot": 1334, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_csi_difficulty_score": {"name": "fc_csi_difficulty_score", "slot": 1380, "dim": default_dim, "share_feature":None,"type": 0},

    #user
    "fc_uid": {"name": "fc_uid", "slot": 1028, "dim": uid_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_id": {"name": "fc_ddc_creator_id", "slot": 1099, "dim": uid_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_interests": {"name": "fc_ddc_creator_interests", "slot": 1091, "dim": default_dim, "topk": 10,"share_feature":None,"type": 1},
    "fc_ddc_creator_celebrity_level": {"name": "fc_ddc_creator_celebrity_level", "slot": 1090, "dim": default_dim,"share_feature":None,"type": 0},
    "fc_ddc_creator_last_active_country_code": {"name": "fc_ddc_creator_last_active_country_code", "slot": 1089,"dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_predicted_age": {"name": "fc_ddc_creator_predicted_age", "slot": 1088, "dim": default_dim,"share_feature":None,"type": 0},
    "fc_ddc_creator_predicted_gender": {"name": "fc_ddc_creator_predicted_gender", "slot": 1087, "dim": default_dim,"share_feature":None,"type": 0},
    "fc_ddc_creator_thousand_fans_diversity_tier2": {"name": "fc_ddc_creator_thousand_fans_diversity_tier2","slot": 1096, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_thousand_fans_diversity_tier3": {"name": "fc_ddc_creator_thousand_fans_diversity_tier3","slot": 1097, "dim": default_dim, "share_feature":None,"type": 0},

    "fc_ddc_cat1_14d_list": {"name": "fc_ddc_cat1_14d_list", "slot": 1103, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_cat1_60d_list": {"name": "fc_ddc_cat1_60d_list", "slot": 1104, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_cat2_14d_list": {"name": "fc_ddc_cat2_14d_list", "slot": 1105, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_cat2_60d_list": {"name": "fc_ddc_cat2_60d_list", "slot": 1106, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_cat3_14d_list": {"name": "fc_ddc_cat3_14d_list", "slot": 1107, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_cat3_60d_list": {"name": "fc_ddc_cat3_60d_list", "slot": 1108, "dim": default_dim, "topk": 10, "share_feature":None,"type": 1},
    "fc_ddc_challenge_14d_list": {"name": "fc_ddc_challenge_14d_list", "slot": 1109, "dim": default_dim, "topk": 20, "share_feature":None,"type": 1},
    "fc_ddc_challenge_60d_list": {"name": "fc_ddc_challenge_60d_list", "slot": 1110, "dim": default_dim, "topk": 20, "share_feature":None,"type": 1},
    "fc_ddc_creator_item_cnt_14d": {"name": "fc_ddc_creator_item_cnt_14d", "slot": 1111, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_item_cnt_60d": {"name": "fc_ddc_creator_item_cnt_60d", "slot": 1102, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_ddc_creator_titles_emb": {"name": "fc_ddc_creator_titles_emb", "slot": 1112, "dim": 768, "share_feature":None,"type": 2},
    'fc_ddc_creator_multimodal_kws_emb': {'name': 'fc_ddc_creator_multimodal_kws_emb', 'slot': 1168, 'dim': 768, 'share_feature':None,'type': 2, 'share_feature': None},

    "fc_creator_click_query_ids": {"name": "fc_creator_click_query_ids", "slot": 1027, "dim": id_dim, "topk": 20, "head_num": 4, "share_feature":"fc_gid","type": 1},

    "fc_ddc_creator_videos_emb": {"name": "fc_ddc_creator_videos_emb", "slot": 1143, "dim": 512, "share_feature":None,"type": 2},

    "fc_v2_fine_cluster_name": {"name": "fc_v2_fine_cluster_name", "slot": 1181, "dim": default_dim,"type": 0,'share_feature': None},
    "fc_v2_coarse_cluster_name": {"name": "fc_v2_coarse_cluster_name", "slot": 1181, "dim": default_dim, "type": 0, 'share_feature': "fc_v2_fine_cluster_name"},

    'fc_v2_user_fine_interests': {'name': 'fc_v2_user_fine_interests', 'slot': 1181, 'dim': default_dim, 'topk': 30, 'type': 1, 'head_num': 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_v2_user_coarse_interests": {"name": "fc_v2_user_coarse_interests", "slot": 1181, "dim": default_dim, "topk": 30,"type": 1, "head_num": 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_v2_author_fine_interests": {"name": "fc_v2_author_fine_interests", "slot": 1181, "dim": default_dim, "topk": 30,"type": 1, "head_num": 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_v2_author_coarse_interests": {"name": "fc_v2_author_coarse_interests", "slot": 1181, "dim": default_dim,"topk": 30,"type": 1, "head_num": 1, 'share_feature': "fc_v2_fine_cluster_name"},

    "fc_session_channel_id": {"name": "fc_session_channel_id", "slot": 1139, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_creator_source": {"name": "fc_session_creator_source", "slot": 1140, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_is_new_creator": {"name": "fc_session_is_new_creator", "slot": 1141, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_language": {"name": "fc_session_language", "slot": 1138, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_region": {"name": "fc_session_region", "slot": 1137, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_store_region": {"name": "fc_session_store_region", "slot": 1135, "dim": default_dim, "share_feature":None,"type": 0},
    "fc_session_rtime_click_qids": {"name": "fc_session_rtime_click_qids", "slot": 1027, "dim": id_dim, "topk": 10,"head_num": 4, "share_feature":"fc_gid","type": 1},
    ####user statist
    'fc_ddc_ls_creator_self_profile_vv_td': {'name': 'fc_ddc_ls_creator_self_profile_vv_td', 'slot': 1278, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_self_profile_vv_1w': {'name': 'fc_ddc_ls_creator_self_profile_vv_1w', 'slot': 1279,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_self_profile_vv_1d': {'name': 'fc_ddc_ls_creator_self_profile_vv_1d', 'slot': 1280,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_active_days_last_4w': {'name': 'fc_ddc_ls_creator_active_days_last_4w', 'slot': 1274,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_active_days_last_2w': {'name': 'fc_ddc_ls_creator_active_days_last_2w', 'slot': 1275, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_active_days_last_1w': {'name': 'fc_ddc_ls_creator_active_days_last_1w', 'slot': 1276, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_active_days_2d': {'name': 'fc_ddc_ls_creator_active_days_2d', 'slot': 1277, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_publish_cnt_td': {'name': 'fc_ddc_ls_creator_publish_cnt_td', 'slot': 1270, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_publish_cnt_1w': {'name': 'fc_ddc_ls_creator_publish_cnt_1w', 'slot': 1271, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_publish_cnt_1d': {'name': 'fc_ddc_ls_creator_publish_cnt_1d', 'slot': 1272, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_last_publish': {'name': 'fc_ddc_ls_creator_author_last_publish', 'slot': 1273, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_shareed_cnt_td': {'name': 'fc_ddc_ls_creator_shareed_cnt_td', 'slot': 1262, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_shareed_cnt_4w': {'name': 'fc_ddc_ls_creator_shareed_cnt_4w', 'slot': 1263, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_shareed_cnt_1w': {'name': 'fc_ddc_ls_creator_shareed_cnt_1w', 'slot': 1264, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_shareed_cnt_1d': {'name': 'fc_ddc_ls_creator_shareed_cnt_1d', 'slot': 1265, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_share_cnt_td': {'name': 'fc_ddc_ls_creator_share_cnt_td', 'slot': 1266, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_share_cnt_4w': {'name': 'fc_ddc_ls_creator_share_cnt_4w', 'slot': 1267, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_share_cnt_1w': {'name': 'fc_ddc_ls_creator_share_cnt_1w', 'slot': 1268, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_share_cnt_1d': {'name': 'fc_ddc_ls_creator_share_cnt_1d', 'slot': 1269, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_commented_cnt_td': {'name': 'fc_ddc_ls_creator_commented_cnt_td', 'slot': 1254,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_commented_cnt_4w': {'name': 'fc_ddc_ls_creator_commented_cnt_4w', 'slot': 1255, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_commented_cnt_1w': {'name': 'fc_ddc_ls_creator_commented_cnt_1w', 'slot': 1256, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_commented_cnt_1d': {'name': 'fc_ddc_ls_creator_commented_cnt_1d', 'slot': 1257, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_comment_cnt_td': {'name': 'fc_ddc_ls_creator_comment_cnt_td', 'slot': 1258, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_comment_cnt_4w': {'name': 'fc_ddc_ls_creator_comment_cnt_4w', 'slot': 1259, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_comment_cnt_1w': {'name': 'fc_ddc_ls_creator_comment_cnt_1w', 'slot': 1260, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_comment_cnt_1d': {'name': 'fc_ddc_ls_creator_comment_cnt_1d', 'slot': 1261, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_followed_cnt_td': {'name': 'fc_ddc_ls_creator_followed_cnt_td', 'slot': 1253, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_followed_cnt_4w': {'name': 'fc_ddc_ls_creator_followed_cnt_4w', 'slot': 1252, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_followed_cnt_1w': {'name': 'fc_ddc_ls_creator_followed_cnt_1w', 'slot': 1251, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_followed_cnt_1d': {'name': 'fc_ddc_ls_creator_followed_cnt_1d', 'slot': 1250, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_follow_cnt_td': {'name': 'fc_ddc_ls_creator_follow_cnt_td', 'slot': 1249, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_follow_cnt_1w': {'name': 'fc_ddc_ls_creator_follow_cnt_1w', 'slot': 1248, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_follow_cnt_1d': {'name': 'fc_ddc_ls_creator_follow_cnt_1d', 'slot': 1247, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_liked_cnt_click_td': {'name': 'fc_ddc_ls_creator_author_liked_cnt_click_td', 'slot': 1239,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_liked_cnt_click_4w': {'name': 'fc_ddc_ls_creator_author_liked_cnt_click_4w', 'slot': 1240,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_liked_cnt_click_1w': {'name': 'fc_ddc_ls_creator_author_liked_cnt_click_1w', 'slot': 1241,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_liked_cnt_click_1d': {'name': 'fc_ddc_ls_creator_author_liked_cnt_click_1d', 'slot': 1242,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_like_cnt_click_td': {'name': 'fc_ddc_ls_creator_author_like_cnt_click_td', 'slot': 1243, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_like_cnt_click_4w': {'name': 'fc_ddc_ls_creator_author_like_cnt_click_4w', 'slot': 1244,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_like_cnt_click_1w': {'name': 'fc_ddc_ls_creator_author_like_cnt_click_1w', 'slot': 1245, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_like_cnt_click_1d': {'name': 'fc_ddc_ls_creator_author_like_cnt_click_1d', 'slot': 1246,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vved_td': {'name': 'fc_ddc_ls_creator_author_vved_td', 'slot': 1231, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vved_4w': {'name': 'fc_ddc_ls_creator_author_vved_4w', 'slot': 1232, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vved_1w': {'name': 'fc_ddc_ls_creator_author_vved_1w', 'slot': 1233, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vved_1d': {'name': 'fc_ddc_ls_creator_author_vved_1d', 'slot': 1234, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vv_td': {'name': 'fc_ddc_ls_creator_author_vv_td', 'slot': 1235, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vv_4w': {'name': 'fc_ddc_ls_creator_author_vv_4w', 'slot': 1236, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vv_1w': {'name': 'fc_ddc_ls_creator_author_vv_1w', 'slot': 1237, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_author_vv_1d': {'name': 'fc_ddc_ls_creator_author_vv_1d', 'slot': 1238, "dim": default_dim,'share_feature':None,'type': 0},
    'fc_ddc_user_age_level_range': {'name': 'fc_ddc_user_age_level_range', 'slot': 1329, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_predicted_age_group_classifier_latest': {'name': 'fc_ddc_user_predicted_age_group_classifier_latest','slot': 1326, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_predicted_gender_classifier': {'name': 'fc_ddc_user_predicted_gender_classifier', 'slot': 1316,"dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_ls_creator_followed_cnt_td': {'name': 'fc_ddc_ls_creator_followed_cnt_td', 'slot': 1253, "dim": default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_fans_layer': {'name': 'fc_ddc_user_fans_layer', 'slot': 1319, "dim": default_dim, 'share_feature':None,'type': 0},

    'fc_ddc_user_is_inspiration_pub': {'name': 'fc_ddc_user_is_inspiration_pub', 'slot': 1294, 'dim': default_dim,'share_feature':None,'type': 0},
    'fc_ddc_user_csi_wide_publish_day_cnt_7d': {'name': 'fc_ddc_user_csi_wide_publish_day_cnt_7d', 'slot': 1300,'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_wide_publish_day_cnt_30d': {'name': 'fc_ddc_user_csi_wide_publish_day_cnt_30d', 'slot': 1307,'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_wide_publish_cnt_7d': {'name': 'fc_ddc_user_csi_wide_publish_cnt_7d', 'slot': 1299, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_wide_publish_cnt_30d': {'name': 'fc_ddc_user_csi_wide_publish_cnt_30d', 'slot': 1306, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_strict_publish_day_cnt_7d': {'name': 'fc_ddc_user_csi_strict_publish_day_cnt_7d', 'slot': 1298,'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_strict_publish_day_cnt_30d': {'name': 'fc_ddc_user_csi_strict_publish_day_cnt_30d', 'slot': 1305, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_strict_publish_cnt_7d': {'name': 'fc_ddc_user_csi_strict_publish_cnt_7d', 'slot': 1297, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_strict_publish_cnt_30d': {'name': 'fc_ddc_user_csi_strict_publish_cnt_30d', 'slot': 1304, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_publish_day_cnt_7d': {'name': 'fc_ddc_user_csi_publish_day_cnt_7d', 'slot': 1302,'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_publish_day_cnt_30d': {'name': 'fc_ddc_user_csi_publish_day_cnt_30d', 'slot': 1309, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_publish_cnt_7d': {'name': 'fc_ddc_user_csi_publish_cnt_7d', 'slot': 1301, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_publish_cnt_30d': {'name': 'fc_ddc_user_csi_publish_cnt_30d', 'slot': 1308, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_csi_active_day_cnt_7d': {'name': 'fc_ddc_user_csi_active_day_cnt_7d', 'slot': 1296, 'dim': default_dim,'share_feature':None,'type': 0},
    'fc_ddc_user_csi_active_day_cnt_30d': {'name': 'fc_ddc_user_csi_active_day_cnt_30d', 'slot': 1303, 'dim': default_dim, 'share_feature':None,'type': 0},
    'fc_ddc_user_last_enter_method': {'name': 'fc_ddc_user_last_enter_method', 'slot': 1295, 'dim': default_dim,'share_feature':None,'type': 0},

    #new seq features
    "fc_csi_user_action_seq_7d": {"name": "fc_csi_user_action_seq_7d", "slot": 1488, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': None},
    "fc_csi_user_action_seq_60d": {"name": "fc_csi_user_action_seq_60d", "slot": 1488, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_csi_user_action_seq_7d"},
    "fc_csi_user_coarse_interest_seq_7d": {"name": "fc_csi_user_coarse_interest_seq_7d", "slot": 1181, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_v2_coarse_cluster_name"},
    "fc_csi_user_coarse_interest_seq_60d": {"name": "fc_csi_user_coarse_interest_seq_60d", "slot": 1181, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_v2_coarse_cluster_name"},
    "fc_csi_user_fine_interest_seq_60d": {"name": "fc_csi_user_fine_interest_seq_60d", "slot": 1181, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_csi_user_qid_laye1_seq_60d": {"name": "fc_csi_user_qid_laye1_seq_60d", "slot": 1114, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_ddc_query_layer1"},
    "fc_csi_user_qid_laye2_seq_60d": {"name": "fc_csi_user_qid_laye2_seq_60d", "slot": 1113, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_ddc_query_layer2"},
     "fc_csi_user_qid_laye3_seq_60d": {"name": "fc_csi_user_qid_laye3_seq_60d", "slot": 1399, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_ddc_query_layer3"},
    "fc_csi_user_qid_laye4_seq_60d": {"name": "fc_csi_user_qid_laye4_seq_60d", "slot": 1400, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_ddc_query_layer4"},
    "fc_csi_user_qid_seq_60d": {"name": "fc_csi_user_qid_seq_60d", "slot": 1027, "dim": default_dim, "topk": 30,"type": 1, 'share_feature': "fc_gid"},

    "fc_csi_user_fine_interest_seq_7d": {"name": "fc_csi_user_fine_interest_seq_7d", "slot": 1181, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_csi_user_qid_laye1_seq_7d": {"name": "fc_csi_user_qid_laye1_seq_7d", "slot": 1114, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer1"},
    "fc_csi_user_qid_laye2_seq_7d": {"name": "fc_csi_user_qid_laye2_seq_7d", "slot": 1113, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer2"},
    "fc_csi_user_qid_laye3_seq_7d": {"name": "fc_csi_user_qid_laye3_seq_7d", "slot": 1399, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer3"},
    "fc_csi_user_qid_laye4_seq_7d": {"name": "fc_csi_user_qid_laye4_seq_7d", "slot": 1400, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer4"},
    "fc_csi_user_qid_seq_7d": {"name": "fc_csi_user_qid_seq_7d", "slot": 1027, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_gid"},

    #new csi features
    "fc_csi_creator_inspiration_fine_cluster_v2_map_7d_list": {"name": "fc_csi_creator_inspiration_fine_cluster_v2_map_7d_list", "slot": 1181, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_v2_fine_cluster_name"},
    "fc_csi_creator_inspiration_fine_cluster_v2_map_30d_list": {"name": "fc_csi_creator_inspiration_fine_cluster_v2_map_30d_list", "slot": 1181, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_v2_fine_cluster_name"},

    "fc_csi_creator_inspiration_l1_map_30d_list": {"name": "fc_csi_creator_inspiration_l1_map_30d_list", "slot": 1114, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer1"},
    "fc_csi_creator_inspiration_l2_map_30d_list": {"name": "fc_csi_creator_inspiration_l2_map_30d_list", "slot": 1113, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer2"},
    "fc_csi_creator_inspiration_l3_map_30d_list": {"name": "fc_csi_creator_inspiration_l3_map_30d_list", "slot": 1399, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer3"},
    "fc_csi_creator_inspiration_l4_map_30d_list": {"name": "fc_csi_creator_inspiration_l4_map_30d_list", "slot": 1400, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer4"},
    "fc_csi_creator_inspiration_l1_map_7d_list": {"name": "fc_csi_creator_inspiration_l1_map_7d_list", "slot": 1114, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer1"},
    "fc_csi_creator_inspiration_l2_map_7d_list": {"name": "fc_csi_creator_inspiration_l2_map_7d_list", "slot": 1113, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer2"},
    "fc_csi_creator_inspiration_l3_map_7d_list": {"name": "fc_csi_creator_inspiration_l3_map_7d_list", "slot": 1399, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer3"},
    "fc_csi_creator_inspiration_l4_map_7d_list": {"name": "fc_csi_creator_inspiration_l4_map_7d_list", "slot": 1400, "dim": default_dim, "topk": 10,"type": 1, 'share_feature': "fc_ddc_query_layer4"},

    # realtime user counter features
    'fc_csi_user_action_click_counter_1d': {'name': 'fc_csi_user_action_click_counter_1d', 'slot': 1473, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_click_counter_30d': {'name': 'fc_csi_user_action_click_counter_30d', 'slot': 1472, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_click_counter_3d': {'name': 'fc_csi_user_action_click_counter_3d', 'slot': 1471, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_click_counter_7d': {'name': 'fc_csi_user_action_click_counter_7d', 'slot': 1470, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_collection_counter_1d': {'name': 'fc_csi_user_action_collection_counter_1d', 'slot': 1469, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_collection_counter_30d': {'name': 'fc_csi_user_action_collection_counter_30d', 'slot': 1468, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_collection_counter_3d': {'name': 'fc_csi_user_action_collection_counter_3d', 'slot': 1467, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_collection_counter_7d': {'name': 'fc_csi_user_action_collection_counter_7d', 'slot': 1466, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_publish_counter_1d': {'name': 'fc_csi_user_action_publish_counter_1d', 'slot': 1465, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_publish_counter_30d': {'name': 'fc_csi_user_action_publish_counter_30d', 'slot': 1464, "dim": value_dim,'share_feature':None,'type': 0},

    'fc_csi_user_action_publish_counter_3d': {'name': 'fc_csi_user_action_publish_counter_3d', 'slot': 1463, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_publish_counter_7d': {'name': 'fc_csi_user_action_publish_counter_7d', 'slot': 1462, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_save_draft_counter_1d': {'name': 'fc_csi_user_action_save_draft_counter_1d', 'slot': 1461, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_save_draft_counter_30d': {'name': 'fc_csi_user_action_save_draft_counter_30d', 'slot': 1460, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_save_draft_counter_3d': {'name': 'fc_csi_user_action_save_draft_counter_3d', 'slot': 1459, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_save_draft_counter_7d': {'name': 'fc_csi_user_action_save_draft_counter_7d', 'slot': 1458, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_shoot_counter_1d': {'name': 'fc_csi_user_action_shoot_counter_1d', 'slot': 1457, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_shoot_counter_30d': {'name': 'fc_csi_user_action_shoot_counter_30d', 'slot': 1456, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_shoot_counter_3d': {'name': 'fc_csi_user_action_shoot_counter_3d', 'slot': 1455, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_shoot_counter_7d': {'name': 'fc_csi_user_action_shoot_counter_7d', 'slot': 1454, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_show_counter_1d': {'name': 'fc_csi_user_action_show_counter_1d', 'slot': 1453, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_show_counter_30d': {'name': 'fc_csi_user_action_show_counter_30d', 'slot': 1452, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_show_counter_3d': {'name': 'fc_csi_user_action_show_counter_3d', 'slot': 1451, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_user_action_show_counter_7d': {'name': 'fc_csi_user_action_show_counter_7d', 'slot': 1450, "dim": value_dim,'share_feature':None,'type': 0},

    # realtime query counter features
    'fc_csi_query_click_counter_1d': {'name': 'fc_csi_query_click_counter_1d', 'slot': 11472, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_click_counter_30d': {'name': 'fc_csi_query_click_counter_30d', 'slot': 11471, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_click_counter_3d': {'name': 'fc_csi_query_click_counter_3d', 'slot': 11470, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_click_counter_7d': {'name': 'fc_csi_query_click_counter_7d', 'slot': 11469, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_collection_counter_1d': {'name': 'fc_csi_query_collection_counter_1d', 'slot': 11468, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_collection_counter_30d': {'name': 'fc_csi_query_collection_counter_30d', 'slot': 11467, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_collection_counter_3d': {'name': 'fc_csi_query_collection_counter_3d', 'slot': 11466, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_collection_counter_7d': {'name': 'fc_csi_query_collection_counter_7d', 'slot': 11465, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_publish_counter_1d': {'name': 'fc_csi_query_publish_counter_1d', 'slot': 11464, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_publish_counter_30d': {'name': 'fc_csi_query_publish_counter_30d', 'slot': 11463, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_publish_counter_3d': {'name': 'fc_csi_query_publish_counter_3d', 'slot': 11462, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_publish_counter_7d': {'name': 'fc_csi_query_publish_counter_7d', 'slot': 11461, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_save_draft_counter_1d': {'name': 'fc_csi_query_save_draft_counter_1d', 'slot': 11460, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_save_draft_counter_30d': {'name': 'fc_csi_query_save_draft_counter_30d', 'slot': 11459, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_save_draft_counter_3d': {'name': 'fc_csi_query_save_draft_counter_3d', 'slot': 11458, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_save_draft_counter_7d': {'name': 'fc_csi_query_save_draft_counter_7d', 'slot': 11457, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_shoot_counter_1d': {'name': 'fc_csi_query_shoot_counter_1d', 'slot': 14506, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_shoot_counter_30d': {'name': 'fc_csi_query_shoot_counter_30d', 'slot': 11455, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_shoot_counter_3d': {'name': 'fc_csi_query_shoot_counter_3d', 'slot': 11454, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_shoot_counter_7d': {'name': 'fc_csi_query_shoot_counter_7d', 'slot': 11453, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_show_counter_1d': {'name': 'fc_csi_query_show_counter_1d', 'slot': 14507, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_show_counter_30d': {'name': 'fc_csi_query_show_counter_30d', 'slot': 11451, "dim": value_dim,'share_feature':None,'type': 0},
    'fc_csi_query_show_counter_7d': {'name': 'fc_csi_query_show_counter_7d', 'slot': 11450, "dim": value_dim,'share_feature':None,'type': 0},
    
    'csi_query_click_counter_1d_ctr': {'name': 'csi_query_click_counter_1d_ctr', 'slot': 1490, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_click_counter_7d_ctr': {'name': 'csi_query_click_counter_7d_ctr', 'slot': 1491, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_click_counter_30d_ctr': {'name': 'csi_query_click_counter_30d_ctr', 'slot': 1492, "dim": value_dim,'share_feature':None,'type': 0},

   'csi_query_collection_counter_1d_ctr': {'name': 'csi_query_collection_counter_1d_ctr', 'slot': 1499, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_collection_counter_30d_ctr': {'name': 'csi_query_collection_counter_30d_ctr', 'slot': 1501, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_collection_counter_7d_ctr': {'name': 'csi_query_collection_counter_7d_ctr', 'slot': 1500, "dim": value_dim,'share_feature':None,'type': 0},

   'csi_query_publish_counter_1d_ctr': {'name': 'csi_query_publish_counter_1d_ctr', 'slot': 1496, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_publish_counter_30d_ctr': {'name': 'csi_query_publish_counter_30d_ctr', 'slot': 1498, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_publish_counter_7d_ctr': {'name': 'csi_query_publish_counter_7d_ctr', 'slot': 1497, "dim": value_dim,'share_feature':None,'type': 0},

   'csi_query_save_draft_counter_1d_ctr': {'name': 'csi_query_save_draft_counter_1d_ctr', 'slot': 1493, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_save_draft_counter_30d_ctr': {'name': 'csi_query_save_draft_counter_30d_ctr', 'slot': 1495, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_save_draft_counter_7d_ctr': {'name': 'csi_query_save_draft_counter_7d_ctr', 'slot': 1494, "dim": value_dim,'share_feature':None,'type': 0},
   'csi_query_shoot_counter_1d_ctr': {'name': 'csi_query_shoot_counter_1d_ctr', 'slot': 1502, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_shoot_counter_30d_ctr': {'name': 'csi_query_shoot_counter_30d_ctr', 'slot': 1504, "dim": value_dim,'share_feature':None,'type': 0},
    'csi_query_shoot_counter_7d_ctr': {'name': 'csi_query_shoot_counter_7d_ctr', 'slot': 1503, "dim": value_dim,'share_feature':None,'type': 0},


    #cross features

   "fc_match_author_coarse_interests_q_coarse_cluster_name": {"name": "fc_match_author_coarse_interests_q_coarse_cluster_name", "slot": 1187, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_match_author_fine_interests_q_fine_cluster_name": {"name": "fc_match_author_fine_interests_q_fine_cluster_name", "slot": 1186, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_match_user_coarse_interests_q_coarse_cluster_name": {"name": "fc_match_user_coarse_interests_q_coarse_cluster_name", "slot": 1185, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_match_user_fine_interests_q_fine_cluster_name": {"name": "fc_match_user_fine_interests_q_fine_cluster_name", "slot": 1184, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_cross_author_coarse_interests-fc_ddc_query_layer1": {"name": "fc_cross_author_coarse_interests-fc_ddc_query_layer1", "slot": 1190, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_cross_author_coarse_interests-fc_ddc_query_layer2": {"name": "fc_cross_author_coarse_interests-fc_ddc_query_layer2", "slot": 1191, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_cross_author_fine_interests-fc_ddc_query_layer1": {"name": "fc_cross_author_fine_interests-fc_ddc_query_layer1", "slot": 1188, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
  "fc_cross_author_fine_interests-fc_ddc_query_layer2": {"name": "fc_cross_author_fine_interests-fc_ddc_query_layer2", "slot": 1189, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
   "fc_cross_user_fine_interests_q_fine_cluster_name": {"name": "fc_cross_user_fine_interests_q_fine_cluster_name", "slot": 1183, "dim": default_dim, "topk": 5,"type": 1, 'share_feature': None},
 
  "fc_cross_author_country-gid": {"name": "fc_cross_author_country-gid", "slot": 1443, "dim": default_dim,"type": 0, 'share_feature': None},
  "fc_cross_author_app_language-gid": {"name": "fc_cross_author_app_language-gid", "slot": 1442, "dim": default_dim,"type": 0, 'share_feature': None},

}


creator_features=['fc_uid', 'fc_ddc_creator_last_active_country_code', 'fc_ddc_creator_interests', 'fc_ddc_creator_thousand_fans_diversity_tier2', 'fc_ddc_creator_thousand_fans_diversity_tier3', 'fc_ddc_cat1_14d_list', 'fc_ddc_cat1_60d_list', 'fc_ddc_cat2_14d_list', 'fc_ddc_cat2_60d_list', 'fc_ddc_cat3_14d_list', 'fc_ddc_cat3_60d_list', 'fc_ddc_challenge_14d_list', 'fc_ddc_challenge_60d_list', 'fc_ddc_creator_item_cnt_14d', 'fc_ddc_creator_item_cnt_60d', 'fc_ddc_creator_titles_emb',
 'fc_ddc_ls_creator_active_days_last_4w', 'fc_ddc_ls_creator_active_days_last_2w', 'fc_ddc_ls_creator_active_days_last_1w', 'fc_ddc_ls_creator_active_days_2d', 'fc_ddc_ls_creator_publish_cnt_td', 'fc_ddc_ls_creator_publish_cnt_1w', 'fc_ddc_ls_creator_publish_cnt_1d',  'fc_ddc_ls_creator_shareed_cnt_td', 'fc_ddc_ls_creator_shareed_cnt_4w', 'fc_ddc_ls_creator_shareed_cnt_1w', 'fc_ddc_ls_creator_shareed_cnt_1d', 'fc_ddc_ls_creator_commented_cnt_td', 'fc_ddc_ls_creator_commented_cnt_4w', 'fc_ddc_ls_creator_commented_cnt_1w', 'fc_ddc_ls_creator_commented_cnt_1d', 'fc_ddc_ls_creator_followed_cnt_td', 'fc_ddc_ls_creator_author_liked_cnt_click_td', 'fc_ddc_ls_creator_author_liked_cnt_click_4w', 'fc_ddc_ls_creator_author_liked_cnt_click_1w', 'fc_ddc_ls_creator_author_liked_cnt_click_1d', 'fc_ddc_ls_creator_author_vved_td', 'fc_ddc_ls_creator_author_vved_4w', 'fc_ddc_ls_creator_author_vved_1w', 'fc_ddc_ls_creator_author_vved_1d', 
'fc_ddc_user_is_inspiration_pub', 'fc_ddc_user_csi_wide_publish_day_cnt_7d', 'fc_ddc_user_csi_wide_publish_day_cnt_30d', 'fc_ddc_user_csi_wide_publish_cnt_7d', 'fc_ddc_user_csi_wide_publish_cnt_30d', 'fc_ddc_user_csi_strict_publish_day_cnt_7d', 'fc_ddc_user_csi_strict_publish_day_cnt_30d', 'fc_ddc_user_csi_strict_publish_cnt_7d', 'fc_ddc_user_csi_strict_publish_cnt_30d', 'fc_ddc_user_csi_publish_day_cnt_7d', 'fc_ddc_user_csi_publish_day_cnt_30d', 'fc_ddc_user_csi_publish_cnt_7d', 'fc_ddc_user_csi_publish_cnt_30d', 'fc_ddc_user_csi_active_day_cnt_7d', 'fc_ddc_user_csi_active_day_cnt_30d', 'fc_ddc_user_last_enter_method','fc_ddc_creator_multimodal_kws_emb','fc_v2_user_fine_interests','fc_v2_user_coarse_interests','fc_v2_author_fine_interests','fc_v2_author_coarse_interests',"fc_ddc_user_age_level_range",
"fc_ddc_user_predicted_age_group_classifier_latest",
"fc_ddc_user_predicted_gender_classifier","fc_ddc_user_fans_layer"
]+[
'fc_csi_creator_inspiration_fine_cluster_v2_map_7d_list', 'fc_csi_creator_inspiration_fine_cluster_v2_map_30d_list', 'fc_csi_creator_inspiration_l1_map_30d_list', 'fc_csi_creator_inspiration_l2_map_30d_list', 'fc_csi_creator_inspiration_l3_map_30d_list', 'fc_csi_creator_inspiration_l4_map_30d_list', 'fc_csi_creator_inspiration_l1_map_7d_list', 'fc_csi_creator_inspiration_l2_map_7d_list', 'fc_csi_creator_inspiration_l3_map_7d_list', 'fc_csi_creator_inspiration_l4_map_7d_list', 'fc_csi_user_action_click_counter_1d', 'fc_csi_user_action_click_counter_30d', 'fc_csi_user_action_click_counter_3d', 'fc_csi_user_action_click_counter_7d', 'fc_csi_user_action_collection_counter_1d', 'fc_csi_user_action_collection_counter_30d', 'fc_csi_user_action_collection_counter_3d', 'fc_csi_user_action_collection_counter_7d', 'fc_csi_user_action_publish_counter_1d', 'fc_csi_user_action_publish_counter_30d', 'fc_csi_user_action_publish_counter_3d', 'fc_csi_user_action_publish_counter_7d', 'fc_csi_user_action_save_draft_counter_1d', 'fc_csi_user_action_save_draft_counter_30d', 'fc_csi_user_action_save_draft_counter_3d', 'fc_csi_user_action_save_draft_counter_7d', 'fc_csi_user_action_shoot_counter_1d', 'fc_csi_user_action_shoot_counter_30d', 'fc_csi_user_action_shoot_counter_3d', 'fc_csi_user_action_shoot_counter_7d', 'fc_csi_user_action_show_counter_1d', 'fc_csi_user_action_show_counter_30d', 'fc_csi_user_action_show_counter_3d', 'fc_csi_user_action_show_counter_7d'
]
inspiration_features=['fc_gid', 'fc_g_basic_query_emb', 'fc_ddc_search_cnt_discrete', 'fc_ddc_query_language', 'fc_ddc_query_country_code', 'fc_ddc_query_layer2', 'fc_ddc_query_layer1','fc_ddc_query_layer3', 'fc_ddc_query_layer4','fc_v2_fine_cluster_name','fc_v2_coarse_cluster_name','fc_csi_quality_level_v2','fc_csi_difficulty_score'
]+[
    'fc_csi_query_click_counter_1d', 'fc_csi_query_click_counter_30d', 'fc_csi_query_click_counter_3d', 'fc_csi_query_click_counter_7d', 'fc_csi_query_collection_counter_1d', 'fc_csi_query_collection_counter_30d', 'fc_csi_query_collection_counter_3d', 'fc_csi_query_collection_counter_7d', 'fc_csi_query_publish_counter_1d', 'fc_csi_query_publish_counter_30d', 'fc_csi_query_publish_counter_3d', 'fc_csi_query_publish_counter_7d', 'fc_csi_query_save_draft_counter_1d', 'fc_csi_query_save_draft_counter_30d', 'fc_csi_query_save_draft_counter_3d', 'fc_csi_query_save_draft_counter_7d', 'fc_csi_query_shoot_counter_1d', 'fc_csi_query_shoot_counter_30d', 'fc_csi_query_shoot_counter_3d', 'fc_csi_query_shoot_counter_7d', 'fc_csi_query_show_counter_1d', 'fc_csi_query_show_counter_30d', 'fc_csi_query_show_counter_7d'
]+['csi_query_click_counter_1d_ctr', 'csi_query_click_counter_7d_ctr', 'csi_query_click_counter_30d_ctr', 'csi_query_collection_counter_1d_ctr', 'csi_query_collection_counter_30d_ctr', 'csi_query_collection_counter_7d_ctr', 'csi_query_publish_counter_1d_ctr', 'csi_query_publish_counter_30d_ctr', 'csi_query_publish_counter_7d_ctr', 'csi_query_save_draft_counter_1d_ctr', 'csi_query_save_draft_counter_30d_ctr', 'csi_query_save_draft_counter_7d_ctr', 'csi_query_shoot_counter_1d_ctr', 'csi_query_shoot_counter_30d_ctr', 'csi_query_shoot_counter_7d_ctr']


cross_match_features=['fc_match_author_coarse_interests_q_coarse_cluster_name',  'fc_match_author_fine_interests_q_fine_cluster_name', 'fc_match_user_coarse_interests_q_coarse_cluster_name', 'fc_match_user_fine_interests_q_fine_cluster_name', 'fc_cross_author_coarse_interests-fc_ddc_query_layer1', 'fc_cross_author_coarse_interests-fc_ddc_query_layer2', 'fc_cross_author_fine_interests-fc_ddc_query_layer1', 'fc_cross_author_fine_interests-fc_ddc_query_layer2', 'fc_cross_user_fine_interests_q_fine_cluster_name', 'fc_cross_author_country-gid', 'fc_cross_author_app_language-gid']

session_features=[
'fc_session_channel_id','fc_session_creator_source','fc_session_language','fc_session_region','fc_session_store_region','fc_session_is_new_creator'
]


seq_features=[
    ["fc_csi_user_qid_seq_7d","fc_csi_user_action_seq_7d","fc_csi_user_coarse_interest_seq_7d","fc_csi_user_fine_interest_seq_7d","fc_csi_user_qid_laye1_seq_7d","fc_csi_user_qid_laye2_seq_7d","fc_csi_user_qid_laye3_seq_7d","fc_csi_user_qid_laye4_seq_7d"],
    ["fc_csi_user_qid_seq_60d","fc_csi_user_action_seq_60d","fc_csi_user_coarse_interest_seq_60d","fc_csi_user_fine_interest_seq_60d","fc_csi_user_qid_laye1_seq_60d","fc_csi_user_qid_laye2_seq_60d","fc_csi_user_qid_laye3_seq_60d","fc_csi_user_qid_laye4_seq_60d"],
]

match_features =[
['fc_v2_coarse_cluster_name','fc_v2_user_coarse_interests',"multiply"],
['fc_v2_coarse_cluster_name','fc_v2_author_coarse_interests',"multiply"],
['fc_v2_fine_cluster_name','fc_v2_user_fine_interests',"multiply"],
['fc_v2_fine_cluster_name','fc_v2_author_fine_interests',"multiply"],
['fc_g_basic_query_emb','fc_ddc_creator_titles_emb',"dence_multiply"],
['fc_g_basic_query_emb','fc_ddc_creator_multimodal_kws_emb',"dence_multiply"],
]

all_names=creator_features+inspiration_features+session_features+cross_match_features+seq_features[0]+seq_features[1]

SLOTNET_SLOTS=['fc_gid','fc_ddc_query_language','fc_ddc_creator_last_active_country_code'
    ,'fc_session_channel_id','fc_session_creator_source'
    ,'fc_session_is_new_creator','fc_session_language','fc_session_region','fc_session_store_region'
    ,'fc_g_basic_query_emb','fc_ddc_creator_titles_emb'
    ,'fc_v2_coarse_cluster_name','fc_v2_fine_cluster_name','fc_v2_author_coarse_interests','fc_v2_author_fine_interests'
    ,'fc_ddc_cat1_14d_list', 'fc_ddc_cat1_60d_list', 'fc_ddc_cat2_14d_list', 'fc_ddc_cat2_60d_list', 'fc_ddc_cat3_14d_list', 'fc_ddc_cat3_60d_list', 'fc_ddc_challenge_14d_list', 'fc_ddc_challenge_60d_list'
    , "fc_ddc_user_age_level_range"
    ,"fc_ddc_user_predicted_age_group_classifier_latest"
    ,"fc_ddc_user_predicted_gender_classifier"
    ,"fc_ddc_ls_creator_followed_cnt_td","fc_ddc_user_fans_layer"
    ]
    
SLOTS_2D =[(name_feature_map[name]["name"],name_feature_map[name]["slot"]) for name in all_names if name_feature_map[name]["type"]==0]
SLOTS_3D = [
(name_feature_map[name]["name"],name_feature_map[name]["slot"],name_feature_map[name]["topk"], "mix") for name in all_names if name_feature_map[name]["type"]==1
]
SLOTS_DENCE=[(name_feature_map[name]["name"],name_feature_map[name]["slot"],name_feature_map[name]["dim"]) for name in all_names if name_feature_map[name]["type"]==2]


# ===== POSO (Personalized Cold Start Modules) Configuration =====
# POSO is used to distinguish between low-active users and high-active users
# to improve cold-start recommendation performance for creators

# POSO features for user group classification
# These features capture the user's publishing behavior and activity level
POSO_FEATURES = [
    # === 核心: 发布行为 (短期+长期) ===
    'fc_ddc_user_csi_publish_cnt_7d',           # 短期总发布次数
    'fc_ddc_user_csi_publish_cnt_30d',          # 长期总发布次数
    'fc_ddc_user_csi_strict_publish_cnt_7d',    # 短期高质量发布次数
    'fc_ddc_user_csi_strict_publish_cnt_30d',   # 长期高质量发布次数
    'fc_ddc_user_csi_wide_publish_cnt_7d',      # 短期宽松标准发布次数
    'fc_ddc_user_csi_wide_publish_cnt_30d',     # 长期宽松标准发布次数
    
    # === 核心: 活跃度 (短期+长期) ===
    'fc_ddc_user_csi_active_day_cnt_7d',        # 短期活跃天数
    'fc_ddc_user_csi_active_day_cnt_30d',       # 长期活跃天数
    'fc_ddc_ls_creator_active_days_last_4w',    # 近4周活跃天数
    'fc_ddc_ls_creator_active_days_last_1w',    # 近1周活跃天数
    
    # === 辅助: 创作成熟度 ===
    'fc_ddc_creator_item_cnt_14d',              # 中期创作数量
    'fc_ddc_creator_item_cnt_60d',              # 超长期创作数量
    'fc_ddc_user_is_inspiration_pub',           # 是否为灵感发布者
    
    # === 辅助: 实时行为计数 ===
    'fc_csi_user_action_click_counter_7d',      # 点击行为计数
    'fc_csi_user_action_publish_counter_7d',    # 发布行为计数
    'fc_csi_user_action_shoot_counter_7d',      # 拍摄行为计数
]

# User group definitions for POSO
# Group 0: Low-active users (cold-start, low publish count, low activity)
# Group 1: High-active users (mature creators, regular publishers, high engagement)
POSO_USER_GROUPS = 2

