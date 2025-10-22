# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 16:35:46 2025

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
from seg_utils import zero_crossing
import skimage.morphology as morph
plt.close('all')


def funz(img):
    img = np.reshape(img, (3,3))
    
    Med_ar = np.mean(img**2)
    Med_geo = np.prod(img**2)**(1/9)
    
    return Med_ar/Med_geo
    


x = np.fromfile("immagini/target_rumorosa.raw", np.float32)
x = np.reshape(x, (256,256))

plt.figure(1)
plt.imshow(x, clim = [0,255], cmap = "gray")

H = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]])

y = ndi.gaussian_laplace(x, 4.0)
plt.figure(2)
plt.imshow(y, clim = None, cmap = "gray")

z = zero_crossing(y)

plt.figure(3)
plt.imshow(z, clim = None, cmap = "gray")


filtro = ndi.generic_filter(x, funz, size = 3)

plt.figure(4)
plt.imshow(filtro, clim = None, cmap = "gray")

T = 1.2

Mask = filtro > T

plt.figure(5)
plt.imshow(Mask, clim =[0,1], cmap = "gray")

quad = morph.square(4)
quad2 = morph.square(2)



morfolo = morph.binary_opening(Mask,quad)

plt.figure(7)
plt.imshow(morfolo, clim =[0,1], cmap = "gray")

morfolo = morph.binary_dilation(Mask,quad2)

plt.figure(8)
plt.imshow(morfolo, clim =[0,1], cmap = "gray")