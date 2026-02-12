#!/usr/bin/env python
# coding=utf8
from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

from sail.feature import FeatureSlot
from model import SailModel
FeatureSlot.set_default_occurrence_threshold(8)
FeatureSlot.set_default_expire_time(0)

# Create model
# Set use_poso=True to enable POSO (Personalized Cold Start Modules) for better cold-start user modeling
# POSO distinguishes low-active (cold-start) vs high-active (mature) users to improve recommendation
# Set use_poso=False to use original PLE architecture
model = SailModel(None, use_poso=True)
model.run()


