#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np


# In[ ]:


def try_import_cellpose():
    try:
        from cellpose import models
        return models
    except ImportError:
        return None


# In[2]:


def segment_with_cellpose(image,model_type='cyto2',diameter=None,channels=[0,0]):
    models=try_import_cellpose()
    if models is None:
        raise ImportError("Cellpose is not installed. Use: pip install cellpose")
    model=models.Cellpose(model_type=model_type)
    masks,flows,styles,diams=model.eval(image,diameter=diameter,channels=channels)
    return masks

