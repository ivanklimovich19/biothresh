#!/usr/bin/env python
# coding: utf-8

# In[9]:


import numpy as np
from scipy import ndimage as ndi
from skimage  import restoration, exposure, morphology


# In[26]:


def subtract_background(image, method='tophat', radius=50):
    if method == 'tophat':
        selem = morphology.disk(radius)
        return morphology.white_tophat(image, selem)
    elif method == 'rolling':
        return restoration.rolling_ball(image, radius=radius)[1]
    else:
        raise ValueError("method must be 'tophat' or 'rolling'")

def clahe(image, clip_limit=2.0, kernel_size=None):
    return exposure.equalize_adapthist(image, clip_limit=clip_limit, kernel_size=kernel_size)


# In[30]:


def homomorphic_filter(image,cutoff=30,order=2,boost=1.5):
    rows,cols=image.shape
    img_log=np.log1p(np.float32(image))
    fft=np.fft.fft2(img_log)
    fft_shift=np.fft.fftshift(fft)
    crow,ccol=rows//2,cols//2
    y,x=np.ogrid[:rows,:cols]
    mask=1-np.exp(-((x-ccol)**2+(y-crow)**2)/(2*(cutoff**2)))
    mask=(boost-1)*mask+1
    fft_shift=fft_shift*mask
    f_ishift=np.fft.ifftshift(fft_shift)
    img_back=np.fft.ifft2(f_ishift)
    return np.real(img_back)
