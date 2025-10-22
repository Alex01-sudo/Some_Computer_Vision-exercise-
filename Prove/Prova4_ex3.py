# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 12:50:34 2025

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
from skimage.color import rgb2gray, gray2rgb 
plt.close("all")

x = np.float64(io.imread("immagini/img1.png"))

plt.figure(1)
plt.imshow(x, clim = None, cmap ="gray")

y = np.float64(io.imread("immagini/img2.png"))


plt.figure(2)
plt.imshow(y, clim = None, cmap ="gray")

"""
Hv = np.array([[-1,0,1],
               [-2,0,2],
               [-1,0,1]])

Hh = np.array([[1,2,1],
               [0,0,0],
               [-1,-2,-1]])

dxv = ndi.correlate(x, Hv)
dxh = ndi.correlate(x, Hh)
dyv = ndi.correlate(y, Hv)
dyh = ndi.correlate(y, Hh)

Gx = np.sqrt((dxv**2) + (dxh**2))
Gy = np.sqrt((dyv**2) + (dyh**2))

soglia1 = 1.2*np.mean(Gx)
soglia2 = 1.2*np.mean(Gy)

mask1 = Gx > soglia1
mask2 = Gy > soglia2


plt.figure(3)
plt.imshow(mask1, clim = None, cmap ="gray")


plt.figure(4)
plt.imshow(mask2, clim = None, cmap ="gray")
"""

#un = ndi.maximum_filter(x, size=10)

M,N = x.shape
d = np.reshape(x, (M*N,1))
C,ind,sum_var = k_means(d, 2)
ind = np.reshape(ind,(M,N))

plt.figure(3)
plt.imshow(ind, clim = [0,1], cmap ="gray")

C_ot = (C[0]+C[1])/2

Mask = x > C_ot
plt.figure(4)
plt.imshow(Mask, clim = [0,1], cmap ="gray")







