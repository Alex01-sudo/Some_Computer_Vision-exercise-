# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 14:23:10 2025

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
#plt.close('all')


def med_acc(img):
    img = np.reshape(img, (7,7))
    
    H1 = img < img[3,3]+40
    H2 = img > img[3,3]-40
    H = H1 & H2
    Hf = np.float64(H)
    count = np.count_nonzero(Hf)
    
    if count > 4:
        return np.mean(img[H])
    else:
        return np.mean(img)
    
    
    

x = np.float64(io.imread("immagini/barbara.jpg"))
x = rgb2gray(x)
plt.figure(1)
plt.imshow(x,clim=[0,255], cmap = "gray")

M,N = x.shape
d = 20
gauss = d*np.random.randn(M,N)

noise = x + gauss

plt.figure(2)
plt.imshow(noise,clim= None, cmap = "gray")

ris = ndi.generic_filter(noise, med_acc, size = 7)

plt.figure(3)
plt.imshow(ris,clim= None, cmap = "gray")














