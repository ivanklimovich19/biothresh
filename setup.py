#!/usr/bin/env python
# coding: utf-8

# In[9]:


from setuptools import setup, find_packages

setup(
    name="biothresh",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "scikit-image",
        "matplotlib",
    ],
    extras_require={
        "cellpose": ["cellpose"],
        "opencv": ["opencv-python"],
    },
    author="Ivan Klimovich",
    description="Adaptive thresholding toolkit for bioimages",
    license="MIT",
)

