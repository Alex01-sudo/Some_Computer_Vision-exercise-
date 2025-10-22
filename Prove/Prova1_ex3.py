# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 12:43:48 2025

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
from sklearn.cluster import k_means 



def find_oct(x):
    M,N = x.shape
    y = np.reshape(x, (-1,1))

    C, index, sum_var = k_means(y, 2)

    y = np.reshape(index, (M,N))
    plt.figure("clustering")
    plt.imshow(y, clim = [0,1], cmap = "jet")

    C_ott = (C[0] + C[1])/2 

    return C_ott    




x = np.fromfile("immagini/rice.y", np.uint8)
x = np.reshape(x, (256,256))
x = np.float64(x)

plt.figure("riso")
plt.imshow(x, clim = [0,255], cmap = "gray")

ott = find_oct(x)

H = x > ott


plt.figure("clustering globale ott")
plt.imshow(H, clim = [0,1], cmap = "gray")

lista = []
lista_ott = []
lista_cluster = []
for i in range(8):
    L = x[(2**i)-1:2**(i+1)-1,:]
    ott_loc = find_oct(L)
    lista.append(L)
    lista_ott.append(ott_loc)


for i,j in zip(lista,lista_ott):
    lista_cluster.append(i>j)


final = np.vstack(lista_cluster)


plt.figure("clustering local ott")
plt.imshow(final, clim = [0,1], cmap = "gray")




