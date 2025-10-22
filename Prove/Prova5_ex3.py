# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 16:21:51 2025

@author: alega
"""

import numpy as np # importa Numpy
import matplotlib.pyplot as plt # importa Matplotlib
import scipy.ndimage as ndi # importa Scipy per le immagini
import skimage.io as io # importa il modulo Input/Output di SK-Imageà
from skimage.exposure import equalize_hist
from skimage.transform import warp
from skimage.util import random_noise
from skimage.color import rgb2gray
plt.close('all')

x = io.imread("immagini/auto.jpg")

plt.figure(1)
plt.imshow(x)

io.imsave("auto1.jpg", x, quality = 1)
io.imsave("auto10.jpg", x, quality = 10)
io.imsave("auto100.jpg", x, quality = 50)

x = np.float64(x)

x1 = np.float64(io.imread("auto1.jpg"))
x10 = np.float64(io.imread("auto10.jpg"))
x100 = np.float64(io.imread("auto100.jpg"))

Dmq_1 = (x - x1)**2
Dmq_10 = (x - x10)**2
Dmq_100 = (x - x100)**2

Mean1 = np.mean(Dmq_1, -1)
Mean10 = np.mean(Dmq_10, -1)
Mean100 = np.mean(Dmq_100, -1)

final1 = ndi.uniform_filter(Mean1, size=16)
final10 = ndi.uniform_filter(Mean10, size=16) 
final100 = ndi.uniform_filter(Mean100, size=16)

plt.figure("Q1")
plt.imshow(final1/255, clim = None, cmap = "gray")
plt.figure("Q10")
plt.imshow(final10/255, clim = None, cmap = "gray")
plt.figure("Q100")
plt.imshow(final100/255, clim = None, cmap = "gray")



