# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 15:55:09 2025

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
from sklearn.cluster import k_means
import skimage.morphology as morph
plt.close('all')



x = io.imread("immagini/cells.png")
x = x[:,:,0]
x = np.float64(x)

plt.figure(1)
plt.imshow(x, clim= [0,255], cmap = "gray")

M,N = x.shape
d = np.reshape(x, ((M*N),1))
C,y, sum_var = k_means(d, 2)
y = np.reshape(y, (M,N))

plt.figure(2)
plt.imshow(y, clim= [0,1], cmap = "gray")


C1,y1, sum_var1 = k_means(d, 3,random_state=1 )
y1 = np.reshape(y1, (M,N))

plt.figure(3)
plt.imshow(y1, clim= [0,2], cmap = "gray")


map1 = (y1 == 2) 
map2 = (y1 == 1)

plt.figure(4)
plt.imshow(map1, clim= [0,1], cmap = "gray")


plt.figure(5)
plt.imshow(map2, clim= [0,1], cmap = "gray")


figura = morph.disk(5)

map1 = morph.opening(map1, figura)
map2 = morph.dilation(map2, figura)

plt.figure(6)
plt.imshow(map1, clim= [0,1], cmap = "gray")


plt.figure(7)
plt.imshow(map2, clim= [0,1], cmap = "gray")



