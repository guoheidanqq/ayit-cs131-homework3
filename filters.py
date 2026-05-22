"""
CS131 - Computer Vision: Foundations and Applications
Assignment 3
Author: Donsuk Lee (donlee90@stanford.edu)
Date created: 07/2017
Last modified: 10/18/2022
Python Version: 3.5+
"""

import numpy as np


def conv_nested(image, kernel):
    """A naive implementation of convolution filter.

    This is a naive implementation of convolution using 4 nested for-loops.
    This function computes convolution of an image with a kernel and outputs
    the result that has the same shape as the input image.

    Args:
        image: numpy array of shape (Hi, Wi).
        kernel: numpy array of shape (Hk, Wk). Dimensions will be odd.

    Returns:
        out: numpy array of shape (Hi, Wi).
    """
    Hi, Wi = image.shape
    Hk, Wk = kernel.shape
    out = np.zeros((Hi, Wi))

    ### YOUR CODE HERE
    image = image.copy().astype(np.float64)
    k_rows,k_cols = kernel.shape
    image_rows,image_cols = image.shape
    assert k_rows == k_cols
    assert k_rows%2 == 1
    k_size = k_rows
    d = k_size - 1
    k_size_half = int((k_size-1)/2)    
    image_padded = np.zeros((image_rows + d,image_cols + d),dtype = np.float64) 
    image_padded[k_size_half:k_size_half+image_rows,k_size_half:k_size_half+image_cols] =image[:,:] 
    conv_image = np.zeros((image_rows,image_cols),dtype = np.float64)
    for s in range(0,k_size):
        for t in range(0,k_size):
            for m in range(0,image_rows):
                for n in range(0,image_cols):
                    conv_image[m,n] = conv_image[m,n] + kernel[s,t]*image_padded[m + d - s, n + d -t]
    ### END YOUR CODE
    #out = conv_image.astype(np.uint8)    
    out = conv_image
    return out

def zero_pad(image, pad_height, pad_width):
    """ Zero-pad an image.

    Ex: a 1x1 image [[1]] with pad_height = 1, pad_width = 2 becomes:

        [[0, 0, 0, 0, 0],
         [0, 0, 1, 0, 0],
         [0, 0, 0, 0, 0]]         of shape (3, 5)

    Args:
        image: numpy array of shape (H, W).
        pad_width: width of the zero padding (left and right padding).
        pad_height: height of the zero padding (bottom and top padding).

    Returns:
        out: numpy array of shape (H+2*pad_height, W+2*pad_width).
    """

    H, W = image.shape
    out = None

    ### YOUR CODE HERE   
    out = np.zeros((H + 2*pad_height,W + 2*pad_width),dtype = image.dtype)
    out[pad_height:pad_height+H,pad_width:pad_width+W]=image[:,:]
    ### END YOUR CODE
    return out


def conv_fast(image, kernel):
    """ An efficient implementation of convolution filter.

    This function uses element-wise multiplication and np.sum()
    to efficiently compute weighted sum of neighborhood at each
    pixel.

    Hints:
        - Use the zero_pad function you implemented above
        - There should be two nested for-loops
        - You may find np.flip() and np.sum() useful

    Args:
        image: numpy array of shape (Hi, Wi).
        kernel: numpy array of shape (Hk, Wk). Dimensions will be odd.

    Returns:
        out: numpy array of shape (Hi, Wi).
    """
    Hi, Wi = image.shape
    Hk, Wk = kernel.shape
    out = np.zeros((Hi, Wi))
    ### YOUR CODE HERE    
    assert Hk == Wk
    assert Hk%2 == 1
    k_size = Hk
    d = k_size - 1
    h = int((k_size-1)/2)
    image_padded = zero_pad(image, h, h)
    image_padded[h:h + Hi,h:h + Wi] = image[:,:] 
    conv_image = np.zeros((Hi,Wi),dtype = np.float64)
    for m in range(0,Hi):
        for n in range(0,Wi):
            row_start = m+d- 0
            row_end = m+d-d
            col_start = n + d - 0
            col_end = n + d - d
            inv_image_padded = image_padded[row_end:row_start + 1,          col_end:col_start+1]
            roi = np.flip(np.flip(inv_image_padded,axis = 0),axis=1)
            conv_image[m,n] = np.sum(roi*kernel)
    ### END YOUR CODE

    return out
def conv_fast_ver2(image, kernel):
    """ An efficient implementation of convolution filter.

    This function uses element-wise multiplication and np.sum()
    to efficiently compute weighted sum of neighborhood at each
    pixel.

    Hints:
        - Use the zero_pad function you implemented above
        - There should be two nested for-loops
        - You may find np.flip() and np.sum() useful

    Args:
        image: numpy array of shape (Hi, Wi).
        kernel: numpy array of shape (Hk, Wk). Dimensions will be odd.

    Returns:
        out: numpy array of shape (Hi, Wi).
    """
    Hi, Wi = image.shape
    Hk, Wk = kernel.shape
    out = np.zeros((Hi, Wi))
    ### YOUR CODE HERE    
    assert Hk == Wk
    assert Hk%2 == 1
    k_size = Hk
    d = k_size - 1
    h = int((k_size-1)/2)
    image_padded = zero_pad(image, h, h)
    image_padded[h:h + Hi,h:h + Wi] = image[:,:] 
    conv_image = np.zeros((Hi,Wi),dtype = np.float64)
    kernel_flipped= np.flip(np.flip(kernel,axis = 0),axis=1)
    for m in range(0,Hi):
        for n in range(0,Wi):
            roi = image_padded[m+0:m+d+1,n+0:n+d+1]
            conv_image[m,n] = np.sum(roi*kernel_flipped)
    
    out = conv_image
    ### END YOUR CODE
    
    return out


def conv_fast_rec_kernel(image, kernel):
    """ An efficient implementation of convolution filter.

    This function uses element-wise multiplication and np.sum()
    to efficiently compute weighted sum of neighborhood at each
    pixel.

    Hints:
        - Use the zero_pad function you implemented above
        - There should be two nested for-loops
        - You may find np.flip() and np.sum() useful

    Args:
        image: numpy array of shape (Hi, Wi).
        kernel: numpy array of shape (Hk, Wk). Dimensions will be odd.

    Returns:
        out: numpy array of shape (Hi, Wi).
    """
    Hi, Wi = image.shape
    Hk, Wk = kernel.shape
    out = np.zeros((Hi, Wi))
    ### YOUR CODE HERE    
    #assert Hk == Wk
    assert Hk%2 == 1
    assert Wk%2 == 1
    k_size_H = Hk
    k_size_W = Wk
    d_H = k_size_H - 1
    d_W = k_size_W - 1 
    h_H = int((k_size_H-1)/2)
    h_W = int((k_size_W-1)/2)
    image_padded = zero_pad(image, h_H, h_W)
    image_padded[h_H:h_H + Hi,h_W:h_W + Wi] = image[:,:] 
    conv_image = np.zeros((Hi,Wi),dtype = np.float64)
    kernel_flipped= np.flip(np.flip(kernel,axis = 0),axis=1)
    for m in range(0,Hi):
        for n in range(0,Wi):
            roi = image_padded[m+0:m+d_H+1,n+0:n+d_W+1]
            conv_image[m,n] = np.sum(roi*kernel_flipped)
    
    out = conv_image
    ### END YOUR CODE
    return out
def cross_correlation(f, g):
    """ Cross-correlation of image f and template g.

    Hint: use the conv_fast function defined above.

    Args:
        f: numpy array of shape (Hf, Wf).
        g: numpy array of shape (Hg, Wg).

    Returns:
        out: numpy array of shape (Hf, Wf).
    """

    out = None
    ### YOUR CODE HERE
    Hk,Wk = g.shape
    assert Hk %2 == 1
    assert Wk %2 == 1
    g = np.flip(np.flip(g,axis =0),axis = 1)
    out = conv_fast_rec_kernel(f,g)
    ### END YOUR CODE

    return out

def zero_mean_cross_correlation(f, g):
    """ Zero-mean cross-correlation of image f and template g.

    Subtract the mean of g from g so that its mean becomes zero.

    Hint: you should look up useful numpy functions online for calculating the mean.

    Args:
        f: numpy array of shape (Hf, Wf).
        g: numpy array of shape (Hg, Wg).

    Returns:
        out: numpy array of shape (Hf, Wf).
    """

    out = None
    ### YOUR CODE HERE
    Hk,Wk = g.shape
    Hi,Wi = f.shape
    assert Hk%2 == 1
    assert Wk%2 == 1
    f_mean = np.mean(f)
    g_mean  = np.mean(g)
    f_std = np.std(f)
    g_std = np.std(g)
    f_normal = (f-f_mean)/f_std
    g_normal = (g-g_mean)/g_std
    g_normal = np.flip(np.flip(g_normal,axis =0),axis = 1)
    out = conv_fast_rec_kernel(f_normal,g_normal)
    ### END YOUR CODE

    return out

def normalized_cross_correlation(f, g):
    """ Normalized cross-correlation of image f and template g.

    Normalize the subimage of f and the template g at each step
    before computing the weighted sum of the two.

    Hint: you should look up useful numpy functions online for calculating 
          the mean and standard deviation.

    Args:
        f: numpy array of shape (Hf, Wf).
        g: numpy array of shape (Hg, Wg).

    Returns:
        out: numpy array of shape (Hf, Wf).
    """

    out = None
    ### YOUR CODE HERE
    Hk,Wk = g.shape
    Hi,Wi = f.shape  
    assert Hk%2 == 1
    assert Wk%2 == 1
    g_mean  = np.mean(g)    
    g_std = np.std(g)  
    g_normal = (g-g_mean)/g_std       
    k_size_H = Hk
    k_size_W = Wk
    d_H = k_size_H - 1
    d_W = k_size_W - 1 
    h_H = int((k_size_H-1)/2)
    h_W = int((k_size_W-1)/2)
    f_padded = zero_pad(f, h_H, h_W)
    f_padded[h_H:h_H + Hi,h_W:h_W + Wi] = f[:,:] 
    conv_image = np.zeros((Hi,Wi),dtype = np.float64)    
    for m in range(0,Hi):
        for n in range(0,Wi):
            roi = f_padded[m+0:m+d_H+1,n+0:n+d_W+1]
            roi_mean= np.mean(roi) 
            roi_std = np.std(roi)
            roi_normal = (roi-roi_mean)/roi_std
            conv_image[m,n] = np.sum(roi_normal*g_normal)
    out = conv_image
    ### END YOUR CODE

    return out
