# -*- coding: utf-8 -*-
"""
Created on Fri Apr 18 15:26:33 2025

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
plt.close('all')


def elabora(img,H):
    X = np.fft.fftshift(np.fft.fft2(img))
    plt.figure()
    plt.imshow(np.log(1+np.abs(X)), clim = None, cmap ="gray")
    Y = X*H
    y = np.real(np.fft.ifft2(np.fft.ifftshift(Y)))
    
    return y




x = io.imread("immagini/fiori.jpg")

plt.figure(1)
plt.imshow(x)

R = x[:,:,0]
G = x[:,:,1]
Bl = x[:,:,2]

M,N = R.shape
m = np.fft.fftshift(np.fft.fftfreq(M))
n = np.fft.fftshift(np.fft.fftfreq(N))
k,l = np.meshgrid(m,n, indexing="ij")

B = 0.15
C1 = np.sqrt((k+0.25)**2 + (l-0.25)**2) < B
C2 = np.sqrt((k-0.25)**2 + (l+0.25)**2) < B
C3 = np.sqrt((k-0.25)**2 + (l-0.25)**2) < B
C4 = np.sqrt((k+0.25)**2 + (l+0.25)**2) < B

H = C1 | C2 | C3 | C4

plt.figure(2)
plt.imshow(H,clim = [0,1], cmap = "gray", extent=(-0.5,0.5,-0.5,0.5))

H = np.float64(H)

fig = plt.figure(3)
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(k, l, H, cmap="gray")
ax.set_xlabel("frequenza k")
ax.set_ylabel("frequenza l")
ax.set_zlabel("ampiezza filtro")

Re = elabora(R, H)
Ge = elabora(G, H)
Ble = elabora(Bl, H)

final = np.stack([Re,Ge,Ble], axis = -1)

plt.figure()
plt.imshow(np.clip(final / 255, 0, 1))





