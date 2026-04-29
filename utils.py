#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from skimage import io, color, img_as_float, img_as_ubyte


# In[2]:


def load_image(path,as_gray=True):
    img=io.imread(path)
    if as_gray and img.ndim==3:
        img=color.rgb2gray(img)
    return img_as_float(img) 


# In[ ]:


def to_binary_mask(image,thresh=0.5):
    return (image>thresh).astype(np.uint8)

