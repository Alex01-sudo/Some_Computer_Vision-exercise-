# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 14:49:23 2025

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
from skimage.metrics import mean_squared_error as mse
plt.close("all")




img = io.imread("immagini/barbara.jpg")

x = img[:,:,0]
x = np.float64(x)
plt.figure(1)
plt.imshow(x,clim=[0,255], cmap = "gray")

M,N = x.shape
Lp = np.array([[1,0,1],[0,-4,0],[1,0,1]])






LP = np.fft.fftshift(np.fft.fft2(Lp, (M,N)))
m = np.fft.fftshift(np.fft.fftfreq(M)) 
n = np.fft.fftshift(np.fft.fftfreq(N))
k,l = np.meshgrid(m,n, indexing="ij")
plt.figure(2)
plt.imshow(np.log(1+np.abs(LP)), clim= None, cmap = "gray", extent=(-0.5,0.5,-0.5,0.5)) 



ax = plt.figure(3).add_subplot(111, projection = "3d")
ax.plot_surface(k, l,np.log(1+np.abs(LP)), linewidth = 0, cmap = "gray")


X = np.fft.fftshift(np.fft.fft2(x))

Y = LP*X

y = np.real(np.fft.ifft2(np.fft.ifftshift(Y)))

plt.figure(4)
plt.imshow(y, clim= None, cmap = "gray")


y_sp = ndi.correlate(x, Lp)

plt.figure(5)
plt.imshow(y_sp, clim= None, cmap = "gray")


MSE = mse(y,y_sp)



