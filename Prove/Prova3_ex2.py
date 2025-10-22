# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 18:32:34 2025

@author: alega
"""

import numpy as np # importa Numpy
import matplotlib.pyplot as plt # importa Matplotlib
import scipy.ndimage as ndi # importa Scipy per le immagini
import skimage.io as io # importa il modulo Input/Output di SK-Imageà
from skimage.exposure import equalize_hist
from skimage.transform import warp
from sklearn.cluster import k_means
import skimage.morphology as morph
plt.close('all')

x = io.imread("immagini/ala_ape.jpg")
plt.figure(1)
plt.imshow(x)

M,N,L = x.shape
d = np.reshape(x, (M*N,L))
C,indx,sum_var= k_means(d, 2)
indx = np.reshape(indx, (M,N))

plt.figure(2)
plt.imshow(indx,clim = [0,1], cmap = "gray")

disk = morph.disk(1)
disk1 = morph.disk(1)
final= morph.closing(indx, disk)

plt.figure(3)
plt.imshow(final,clim = [0,1], cmap = "gray")


final1= morph.opening(final, disk1)

plt.figure(4)
plt.imshow(final1,clim = [0,1], cmap = "gray")











