# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 11:56:03 2025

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
import bitop



def filtra(final,D0):
    
    F_tr = np.fft.fftshift(np.fft.fft2(final))
    """
    plt.figure()
    plt.imshow(np.log(1+np.abs(F_tr)), clim = None, cmap="gray", extent=(-0.5,0.5,-0.5,0,5))
    """
  
    M,N = F_tr.shape
    m = np.fft.fftshift(np.fft.fftfreq(M))
    n = np.fft.fftshift(np.fft.fftfreq(N))
    k,l = np.meshgrid(m,n, indexing="ij")
    H = np.sqrt((k**2) + (l**2)) < D0


    Y = H*F_tr

    y_fin = np.real(np.fft.ifft2(np.fft.ifftshift(Y)))


    plt.figure()
    plt.imshow(y_fin, clim=[0,255], cmap="gray")

    y_fin = np.uint8(y_fin)
    y_mark = bitop.bitget(y_fin, 0) 

    plt.figure()
    plt.imshow(y_mark, clim=[0,1], cmap="gray")

    return y_mark    


plt.close("all")

x = np.fromfile("immagini/upupa.y", np.uint8)
x = np.reshape(x,(256,512))

plt.figure(1)
plt.imshow(x, clim=[0,255], cmap="gray")

y = np.fromfile("immagini/firma.y", np.uint8)
y = np.reshape(y,(256,512))

plt.figure(2)
plt.imshow(y, clim=[0,1], cmap="gray")

final = bitop.bitset(x, 0, y)

"""
io.imsave("finale100.jpg", final, quality=100)

Imm_comp = io.imread("finale100.jpg")

firma_compr = bitop.bitget(Imm_comp, 0)

plt.figure(3)
plt.imshow(firma_compr, clim=[0,1], cmap="gray")
"""

"""
F_tr = np.fft.fftshift(np.fft.fft2(final))

plt.figure(3)
plt.imshow(np.log(1+np.abs(F_tr)), clim = None, cmap="gray", extent=(-0.5,0.5,-0.5,0,5))

M,N = F_tr.shape
m = np.fft.fftshift(np.fft.fftfreq(M))
n = np.fft.fftshift(np.fft.fftfreq(N))
k,l = np.meshgrid(m,n, indexing="ij")
D0 = 0.2
H = np.sqrt((k**2) + (l**2)) < D0

plt.figure(4)
plt.imshow(H, clim = [0,1], cmap="gray", extent=(-0.5,0.5,-0.5,0.5))

Y = H*F_tr

y_fin = np.real(np.fft.ifft2(np.fft.ifftshift(Y)))


plt.figure(5)
plt.imshow(y_fin, clim=[0,255], cmap="gray")

y_fin = np.uint8(y_fin)
y_mark = bitop.bitget(y_fin, 0) 

plt.figure(6)
plt.imshow(y_mark, clim=[0,1], cmap="gray")

"""


y_mark0 = filtra(final, 0.2)
y_mark1 = filtra(final, 0.3)
y_mark2 = filtra(final, 0.4)

MSE0 = mse(y,y_mark0)
MSE1 = mse(y,y_mark1)
MSE2 = mse(y,y_mark2)

plt.figure("grafico")
plt.plot([0.2,0.3,0.4],[MSE0,MSE1,MSE2], "-ro")

