# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 10:17:43 2025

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



def elab(img):
    img = np.reshape(img,(3,3))
    sum = 0
    if img[0,0]>= img[1,1]:
        sum += (2**0)
    if img[0,1]>= img[1,1]:
        sum += (2**1)
    if img[0,2]>= img[1,1]:
        sum += (2**2)
    if img[1,2]>= img[1,1]:
        sum += (2**3)
    if img[2,2]>= img[1,1]:
        sum += (2**4)
    if img[2,1]>= img[1,1]:
        sum += (2**5)
    if img[2,0]>= img[1,1]:
        sum += (2**6)
    if img[1,0]>= img[1,1]:
        sum += (2**7)
        
    return sum
    



x = io.imread(("immagini/I1.png"))
y = io.imread(("immagini/I2.png"))

x =rgb2gray(x)*255
y =rgb2gray(y)*255

plt.figure(1)
plt.subplot(1, 2,1)
plt.imshow(x,clim = [0,255], cmap ="gray")
plt.subplot(1, 2,2)
plt.imshow(y,clim = [0,255], cmap ="gray")


H = np.array([[-1,2,-1],
              [2,-4,2],
              [-1,2,-1]])


x_corr = ndi.correlate(x, H)
y_corr = ndi.correlate(y, H)

plt.figure(2)
plt.subplot(1, 2,1)
plt.imshow(x_corr,clim = None, cmap ="gray")
plt.subplot(1, 2,2)
plt.imshow(y_corr,clim = None, cmap ="gray")

x_final = ndi.generic_filter(x_corr, elab, size=3)
y_final = ndi.generic_filter(y_corr, elab, size=3)




plt.figure(3)
plt.subplot(1,2,1)
flatx = x_final.flatten()
plt.hist(flatx, bins= 256)
plt.xlim(0,255)
plt.title("x")

plt.subplot(1,2,2)
flaty = y_final.flatten()
plt.hist(flaty, bins= 256)
plt.xlim(0,255)
plt.title("y")

histx, indy = np.histogram(flatx, bins=256)
histy, indy = np.histogram(flaty, bins=256)
std_x = np.std(histx)
std_y = np.std(histy)

if std_x > 495:
    print("immagine 1 è vera")
else:
    print("immagine 1 è falsa")

if std_y > 495:
    print("immagine 2 è vera")
else:
    print("immagine 2 è falsa")

