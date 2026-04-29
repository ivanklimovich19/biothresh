#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, segmentation, measure


# In[ ]:


def clean_mask(mask,min_size=50,fill_holes=True,close_radius=3):
    if fill_holes:
        mask=ndi.binary_fill_holes(mask)
    mask=morphology.remove_small_objects(mask,min_size=min_size)
    if close_radius>0:
        selem=morphology.disk(close_radius)
        mask=morphology.closing(mask, selem)
    return mask


# In[1]:


def split_touching_objects(mask,distance_threshold=0.5):
    distance=ndi.distance_transform_edt(mask)
    coords=morphology.local_maxima(distance)
    markers=measure.label(coords)
    labels=segmentation.watershed(-distance, markers, mask=mask)
    return labels

