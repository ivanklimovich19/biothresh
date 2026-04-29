#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import matplotlib.pyplot as plt


# In[3]:


def iou_score(true_mask,pred_mask):
    intersection=np.logical_and(true_mask,pred_mask).sum()
    union=np.logical_or(true_mask,pred_mask).sum()
    return intersection/union if union > 0 else 0


# In[6]:


def dice_score(true_mask,pred_mask):
    intersection=np.logical_and(true_mask, pred_mask).sum()
    return 2*intersection/(true_mask.sum()+pred_mask.sum())


# In[8]:


def show_overlay(image,mask,alpha=0.4,title=''):
    plt.figure(figsize=(8,6))
    plt.imshow(image,cmap='gray')
    plt.imshow(np.ma.masked_where(~mask,mask),cmap='jet',alpha=alpha)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

