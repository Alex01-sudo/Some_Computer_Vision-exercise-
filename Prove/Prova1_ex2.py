# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 11:02:03 2025

@author: alega
"""

import numpy as np # importa Numpy
import matplotlib.pyplot as plt # importa Matplotlib
import scipy.ndimage as ndi # importa Scipy per le immagini
import skimage.io as io # importa il modulo Input/Output di SK-Imageà
from skimage.exposure import equalize_hist
from skimage.transform import warp
from skimage.util import random_noise
from skimage.metrics import mean_squared_error as mse
from skimage.color import rgb2hsv, hsv2rgb
from skimage.color import rgb2yuv, yuv2rgb



x = np.float64(io.imread("immagini/pears_noise.png"))/255


plt.figure(1)
plt.imshow(x)

X = rgb2yuv(x)

y = X[:,:,0]

plt.figure("Valore")
plt.imshow(y, clim = None,cmap = "gray")

Y = np.fft.fftshift(np.fft.fft2(y))

plt.figure(2)
plt.imshow(np.log(1+np.abs(Y)), clim = None, cmap = "gray", extent= (-0.5,0.5,-0.5,0.5))

M,N = Y.shape
m = np.fft.fftshift(np.fft.fftfreq(M))
n = np.fft.fftshift(np.fft.fftfreq(N))
l,k = np.meshgrid(m,n , indexing= "ij")
D = 0.005
D1 = 0.05
C1 = np.sqrt(((l+ 0.1)**2) + ((k - 0.1)**2)) > D1
C2 = np.sqrt(((l- 0.1)**2) + ((k + 0.1)**2)) > D1
R1 = (np.abs(k +0.1) > D)  & (np.abs(l + 0.1) > D)
R2 = (np.abs(l -0.1) > D) & (np.abs(k - 0.1) > D)


H = R1 & R2 & C1 & C2


plt.figure(3)
plt.imshow(H, clim = [0,1], cmap = "gray", extent=(-0.5,0.5,-0.5,0.5))

Z = Y * H 

z = np.real(np.fft.ifft2(np.fft.ifftshift(Z)))

X[:,:,0] =  z

x = yuv2rgb(X)

plt.figure(4)
plt.imshow(x)

X = rgb2hsv(x)

S = X[:,:,1]*2

"""
plt.figure("hist")
flats = S.flatten

plt.hist(flats, bins= 256)
plt.xlim([0,1])
"""
X[:,:,1] = S




x = hsv2rgb(X)

plt.figure(5)
plt.imshow(x)












