#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu
from skimage.util import view_as_windows

def _apply_window_threshold(image, window_size, method_func, **kwargs):
    mean = uniform_filter(image, size=window_size)
    sq_mean = uniform_filter(image**2, size=window_size)
    std = np.sqrt(np.maximum(sq_mean - mean**2, 0))
    return method_func(image, mean, std, **kwargs)

def niblack(image, window_size=15, k=-0.2):
    def _niblack(img, mean, std):
        return mean + k * std
    return image > _apply_window_threshold(image, window_size, _niblack)

def sauvola(image, window_size=15, k=0.2, R=128):
    def _sauvola(img, mean, std):
        return mean * (1 + k * (std / R - 1))
    return image > _apply_window_threshold(image, window_size, _sauvola)

def phansalkar(image, window_size=15, k=0.25, r=0.5, p=2, q=10):
    def _phansalkar(img, mean, std):
        return mean * (1 + p * np.exp(-q * mean) + k * ((std / r) - 1))
    return image > _apply_window_threshold(image, window_size, _phansalkar)

def feng(image, window_size1=7, window_size2=31, k1=0.1, k2=0.05, gamma=2):
    mean_small = uniform_filter(image, size=window_size1)
    mean_big = uniform_filter(image, size=window_size2)
    std_small = np.sqrt(uniform_filter(image**2, size=window_size1) - mean_small**2)
    M_min = uniform_filter(image, size=window_size2, mode='constant')
    M_max = uniform_filter(image, size=window_size2, mode='constant', cval=255)
    denom = M_max - M_min
    denom[denom == 0] = 1
    alpha = k1 * (std_small / denom) ** gamma
    threshold = (1 - alpha) * mean_small + alpha * mean_big + k2 * std_small
    return image > threshold

def local_otsu(image, window_size=15):
    pad = window_size // 2
    padded = np.pad(image, pad, mode='reflect')
    windows = view_as_windows(padded, (window_size, window_size))
    threshold = np.zeros_like(image, dtype=float)
    for i in range(windows.shape[0]):
        for j in range(windows.shape[1]):
            patch = windows[i, j]
            thresh_val = threshold_otsu(patch)
            threshold[i, j] = thresh_val
    return image > threshold

def local_entropy(image, window_size=15, k=0.5):
    from skimage.filters.rank import entropy
    from skimage.morphology import disk
    selem = disk(window_size // 2)
    entr = entropy((image * 255).astype(np.uint8), selem) / 255.0  # entropy ожидает uint8
    mean = uniform_filter(image, size=window_size)
    threshold = mean - k * entr
    return image > threshold

