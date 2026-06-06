import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.integrate as integrate
import scipy.interpolate as spi
from scipy.optimize import curve_fit


def correlation(a,b=None,subtract_mean=False):
    meana = int(subtract_mean)*np.mean(a) #center data around zero if subtract_mean = True
    a2 = np.append(a-meana, #zero padding: make the length of 'a' a power of 2
np.zeros(2**int(np.ceil((np.log(len(a))/np.log(2))))-len(a)))
    data_a = np.append(a2, np.zeros(len(a2))) #zero padding: double length for fft
    fra = np.fft.fft(data_a) #fast fourier transform
    if b is None: 
        sf = np.conj(fra)*fra #conjugate number times original fourier transform: abs value squared
    else: #if there is a second array, data is centered and zero padding is applied before doing fft
        meanb = int(subtract_mean)*np.mean(b)
        b2 = np.append(b-meanb,
np.zeros(2**int(np.ceil((np.log(len(b))/np.log(2))))-len(b)))
        data_b = np.append(b2, np.zeros(len(b2)))
        frb = np.fft.fft(data_b)
        sf = np.conj(fra)*frb
    res = np.fft.ifft(sf) #inverse fft to get correlation in time domain
    cor = np.real(res[:len(a)])/np.array(range(len(a),0,-1)) #normalizing the result
    return cor


def compute_kernel(t, v_acf, xU_cf, mass, trunc, first_kind=True, corrector=False):
    """
    compute memory kernel using volterra integral equations.
    
    parameters:
    --------
    t : array-like
        time array
    v_acf : array-like
        velocity autocorrelation function
    xU_cf : array-like
        position-force correlation function
    mass : float
        particle mass
        
    trunc : int
        truncation length for kernel calculation
    first_kind : bool
        if true, use volterra 1st kind equation; else 2nd kind
    corrector : bool
        if true, apply smoothing corrector
        
    returns:
    --------
    tuple
        (time_indices, kernel_values, integrated_kernel)
    """
    # calculate time step
    dt = t[1] - t[0]
    
    # initialize kernel array with truncation limit
    kernel_i = np.zeros(min(len(v_acf), trunc))
    
    # normalization prefactor from init. velocity correlation
    prefac = 1 / v_acf[0]
    
    # iterative sol.  of  volterra equation
    for i in range(1, len(kernel_i)):
        if first_kind:
            # volterra equation of the first kind
            kernel_i[i] -= np.sum(kernel_i[:i] * (v_acf[1:i+1])[::-1])  # convolution term
            kernel_i[i] -= mass * (v_acf[i] - v_acf[0]) / dt           # mass term
            kernel_i[i] -= xU_cf[0] / dt                               # initial force term
            kernel_i[i] += xU_cf[i] / dt                               # current force term
            kernel_i[i] = kernel_i[i] * prefac * 2                     # apply normalization
        else:
            # volterra equation of the second kind (standard)
            kernel_i[i] -= np.sum(kernel_i[:i] * (v_acf[1:i+1])[::-1])  # convolution term
            kernel_i[i] -= xU_cf[0] / v_acf[0] * v_acf[i] / dt          # normalized force term
            kernel_i[i] += xU_cf[i] / dt                                # current force term
            kernel_i[i] = kernel_i[i] * prefac * 2                      # apply normalization
    
    # corrector for smoothing
    if corrector:
        ikernel_corrected = kernel_i.copy()  # create copy 
        for i in range(5):  # apply corrector 5 times
            for n in range(1, len(kernel_i) - 1):
                # weighted average smoothing: (prev + 3*current + next) / 5                       
                ikernel_corrected[n] = (ikernel_corrected[n-1] + 3*kernel_i[n] + kernel_i[n+1]) / 5
            
        kernel_i = ikernel_corrected
    
    # derivative to get kernel
    kernel = np.gradient(kernel_i, dt)
    
    # create time index array
    kernel_index = np.arange(0, len(kernel) * dt, dt)
    
    return kernel_index, kernel, kernel_i

def xframe(x, time, fix_time=True, round_time=1.e-5, dt=-1):
    """
    creates a pandas dataframe (['t', 'x']) from a trajectory. Currently the time
    is saved twice, as an index and as a separate field.

    parameters
    -------
    x : numpy array
        trajectory
    time : numpy array
        time
        
    fix_time : bool, default=False
        round first timestep to round_time precision and replace times
        
    round_time : float, default=1.e-4
        when fix_time is set times are rounded to this value.
        
    dt : float, default=-1
        when positive, this value is used for fixing the time instead of
        the first timestep.
    """
    x=np.asarray(x)
    time=np.asarray(time)
    if fix_time:
        if dt<0:
            dt=np.round((time[1]-time[0])/round_time)*round_time
        time=np.linspace(0.,dt*(x.size-1),x.size)
        time[1]=dt
    df = pd.DataFrame({"t":time.ravel(),"x":x.ravel()}, index=time.ravel())
    df.index.name='#t'
    return df


def compute_va(xf):
    """
    computes velocity and acceleration from a data frame with ['t', 'x'] as
    returned by xframe

    parameters
    ------
    xf : pandas frame (['t', 'x'])

    """
    diffs=xf-xf.shift(1)
    dt=xf.iloc[1]["t"]-xf.iloc[0]["t"]

    ddiffs=diffs.shift(-1)-diffs
    sdiffs=diffs.shift(-1)+diffs

    xva=pd.DataFrame({"t":xf["t"],"x":xf["x"],"v":sdiffs["x"]/(2.*dt),"a":ddiffs["x"]/dt**2},index=xf.index)
    xva = xva[['t', 'x', 'v', 'a']]
    xva.index.name='#t'

    return xva.dropna()
