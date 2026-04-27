# 🌿 BioThreshold

**Adaptive Segmentation Toolkit for Complex Biological Images**

[![PyPI version](https://badge.fury.io/py/biothresh.svg)](https://badge.fury.io/py/biothresh)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

BioThreshold is a Python library for adaptive thresholding and segmentation of biomedical images. It provides implementations of classical local thresholding methods (Niblack, Sauvola, Phansalkar, Feng, local Otsu, local entropy) along with preprocessing (CLAHE, background subtraction, homomorphic filtering) and postprocessing (object cleaning, splitting touching objects) tools. The package is designed to handle challenging biological images such as algae, plant callus, and tumor histology.

---

## 📌 Features

- **Local thresholding methods**: Niblack, Sauvola, Phansalkar, Feng, local Otsu, local entropy.
- **Preprocessing**: CLAHE, tophat/rolling ball background subtraction, homomorphic filter.
- **Postprocessing**: Remove small objects, fill holes, morphological closing, watershed‑based splitting of touching objects.
- **Optional deep learning**: Integration with Cellpose (if installed).
- **Easy‑to‑use API**: Single `BioThreshold` class with configurable pipeline.
- **Scientific validation**: Tested on algae, callus, and tumor datasets (see benchmark below).

---

## 🚀 Installation

Install the latest release from PyPI:

```bash
pip install biothresh
