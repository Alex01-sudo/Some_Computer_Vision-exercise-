# -*- coding: utf-8 -*-
"""
Created on Tue Apr 22 10:11:01 2025

@author: alega
"""

import numpy as np 
import scipy.ndimage as ndi
import skimage.io as io 
import matplotlib.pyplot as plt 
plt.close("all")

    
    
    
def Den(x):
    
    media = np.mean(x)
    C1 = np.sqrt(np.sum((x - media)**2))
    return C1





x = np.load("immagini/data_P1.npy")
y = np.load("immagini/data_P2.npy")
z = np.load("immagini/data_img.npy")

plt.figure()
plt.imshow(x, clim = None, cmap ="gray")

plt.figure()
plt.imshow(y, clim = None, cmap ="gray")

plt.figure()
plt.imshow(z, clim = None, cmap ="gray")


mean1 = ndi.uniform_filter(x, size=127)
mean2 = ndi.uniform_filter(y, size=127)
corr = ndi.uniform_filter(x*y, size=127)
num = corr - (mean1*mean2)

D1 = ndi.generic_filter(x, Den, size= 127) 
D2 = ndi.generic_filter(y, Den, size= 127)

Final = (num*127*127)/(D1*D2)

plt.figure()
plt.imshow(Final, clim = None, cmap = "jet")




