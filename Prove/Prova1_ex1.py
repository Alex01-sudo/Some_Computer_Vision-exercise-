# -*- coding: utf-8 -*-
"""
Created on Thu Apr 17 22:40:21 2025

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
from skimage.metrics import peak_signal_noise_ratio as psn



def median_better(noise, k, T):
    median_img = ndi.median_filter(noise, size = k)
    H = (np.abs(noise - median_img) > T) 
    noise[H] = median_img[H]

    
    return noise


x = io.imread("immagini/lena.jpg")



plt.figure(1)
plt.imshow(x, clim= [0,255], cmap= "gray")

noise = random_noise(x, mode = "s&p", amount= 0.2)*255

noise = np.uint(noise)
io.imsave("lena_s&p.png", noise)



plt.figure(2)
plt.imshow(noise, clim= [0,255], cmap= "gray")


filt1 = median_better(noise, 3, 50)

Mse1 = psn(filt1,x)

plt.figure(3)
plt.imshow(filt1, clim= None, cmap= "gray")

filt2 = median_better(noise, 5, 50)

Mse2 = psn(filt2,x)

plt.figure(4)
plt.imshow(filt2, clim= None, cmap= "gray")


filt3 = median_better(noise, 7, 50)

Mse3 = psn(filt3,x)

plt.figure(5)
plt.imshow(filt3, clim= None, cmap= "gray")


filt4 = median_better(noise, 9, 50)


Mse4 = psn(filt4,x)
plt.figure(6)
plt.imshow(filt4, clim= None, cmap= "gray")


K = [3,5,7,9]

Y = [Mse1,Mse2,Mse3,Mse4]

plt.figure(7)
plt.plot(K,Y, "-ro",label = "Funzione1")
plt.xlabel("dim K")
plt.ylabel("Psn")
plt.legend()

