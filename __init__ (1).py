#!/usr/bin/env python
# coding: utf-8

# In[19]:


from .preprocessing import subtract_background, clahe, homomorphic_filter
from .thresholding import niblack, sauvola, phansalkar, feng, local_otsu, local_entropy
from .postprocessing import clean_mask, split_touching_objects
from .deep_models import segment_with_cellpose
import numpy as np


# In[21]:


class BioThreshold:
    
    def __init__(self,method='sauvola',window_size=25,**kwargs):
        self.method=method.lower()
        self.window_size=window_size
        self.kwargs=kwargs   
        self.preprocess_steps=[]
        self.postprocess_params={}

    def add_preprocess(self,step_name,**params):
        self.preprocess_steps.append((step_name,params))

    def set_postprocess(self,**params):
        self.postprocess_params=params

    def _preprocess(self,image):
        for step,params in self.preprocess_steps:
            if step=='clahe':
                image=clahe(image,**params)
            elif step=='tophat':
                image=subtract_background(image,method='tophat',**params)
            elif step=='homomorphic':
                image=homomorphic_filter(image,**params)
            else:
                raise ValueError(f"None step: {step}")
        return image

    def _threshold(self,image):
        method_map = {
            'niblack':niblack,
            'sauvola':sauvola,
            'phansalkar':phansalkar,
            'feng':feng,
            'local_otsu':local_otsu,
            'local_entropy':local_entropy,
        }
        if self.method in method_map:
            func=method_map[self.method]
            return func(image,self.window_size,**self.kwargs)
        elif self.method=='cellpose':
            mask=segment_with_cellpose(image,**self.kwargs)
            return mask > 0
        else:
            raise ValueError(f"Method '{self.method}' is not supported")

    def apply(self, image, return_labels=False):
        if image.ndim==3:
            from skimage import color
            image=color.rgb2gray(image)
        if image.max()>1.0:
            image=image/255.0
        processed=self._preprocess(image)
        binary=self._threshold(processed)
        binary=clean_mask(binary,**self.postprocess_params)
        if return_labels:
            return split_touching_objects(binary)
        return binary.astype(np.uint8)

    def tune(self,image,true_mask=None):
        print("Iteractive settings are axased with opencv-python")

