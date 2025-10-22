# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 18:04:20 2025

@author: alega
"""

import numpy as np # importa Numpy
import matplotlib.pyplot as plt # importa Matplotlib
import scipy.ndimage as ndi # importa Scipy per le immagini
import skimage.io as io # importa il modulo Input/Output di SK-Imageà
from skimage.exposure import equalize_hist
from skimage.transform import warp
plt.close('all')


x = io.imread("immagini/disk1.jpg")
x = np.float64(x[:,:,0])

plt.figure(1)
plt.imshow(x,clim= [0,255], cmap="gray")

y = io.imread("immagini/disk2.jpg")
y = np.float64(y[:,:,0])

plt.figure(2)
plt.imshow(y,clim= [0,255], cmap="gray")

lap1 = ndi.laplace(x)**2
lap2 = ndi.laplace(y)**2

plt.figure(3)
plt.imshow(lap1,clim= [0,255], cmap="gray")

plt.figure(4)
plt.imshow(lap2,clim= [0,255], cmap="gray")

med1 = ndi.uniform_filter(lap1,size=5)
med2 = ndi.uniform_filter(lap2,size=5)
var1 = ndi.generic_filter(lap1, np.var, size=5)
var2 = ndi.generic_filter(lap2, np.var, size=5)

a1 = med1*var1
a2 = med2*var2

Norm1 = a1/(a1+a2+1e-15)
Norm2 = a2/(a1+a2+1e-15)


final = (Norm1*x) + (Norm2*y)


plt.figure(5)
plt.imshow(final,clim= None, cmap="gray")






