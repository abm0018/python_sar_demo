import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pdb import set_trace

from targetgenerator import targetgenerator

c = 3e8

# SAR Parameters
y0 = 200                # meters
x0 = 20e3               # meters
r0 = np.sqrt( x0**2 + y0**2) # meters

center_freq = 10e9      # Hz
lamb = c / center_freq  # wavelength of carrier

w = 50                  # meters, width of region to be imaged
l = 50                  # meters, length of redion to be imaged
V = 50                  # Velocity of platform

BW = 300e6              # LFM bandwidth
tau_p = 50e-6           # uncompressed pulse width
tau_res = 1/BW          # down range resolution in time
r_res = tau_res * c / 2 # down range resolution, meters
alpha_lfm = BW / tau_p  # LFM sweep rate

del_y = 1               # meters, desired cross range resolution
theta_B = del_y / r0    # beam width of SAR array
L = lamb / theta_B      # Required length of SAR array

PRI = 50e-3               # PRI, need T < (lambda * r0) / (2 * V * w) to prevent aliasing
# From the parameters above, need T < 120 ms

T_L = L / V             # seconds, How long the SAR radar collects data
K_L = T_L / (2 * PRI)     #

# We need a minimum of 2*K_L + 1 samples, also want this to be a power of 2
K_L = 2**( np.ceil( np.log2(2 * K_L + 1) ) )

w_actual = (lamb * r0) / (2 * V * PRI) # Actual width of imaged area, need to trim output
    # and get rid of anything outside of +-(w/2) or +-25 meters in this case

L_actual = (K_L - 1) * V * PRI # actual length of imaged area
del_y_actual = (r0 * lamb) / (2 * L_actual) # actual cross range resolution of SAR image

a0 = (2 * V**2) / (lamb * r0)
k = np.arange(-K_L/2, K_L/2 - 1)

Ns = 50                  # 9 hardcoded scatters in scene
Ps = [10, 0.5, 0.25] #np.random.randint(0,Ns, Ns)/Ns        # Power of scatterers
x = [0, 5, -12.5] #np.random.randint(-10,10,Ns)
y = [0, 10, 10] #np.random.randint(-10,10,Ns)

Ps = np.random.randint(0,Ns, Ns)/Ns        # Power of scatterers
x = np.random.randint(-w//2, w//2,Ns)
y = np.random.randint(-l//2,l//2,Ns)

fdg = (2*V*y0) / (lamb * r0) # gross doppler

rmax = np.sqrt( (x0+l/2)**2 + (abs(y0) + w/2 + L_actual/2)**2)
tau_min = 2*(x0 - l/2) / c
tau_max = 2*rmax/c
tau_r0 = 2*r0/c

m_min = (tau_min - tau_r0) / tau_res
m_max = (tau_max - tau_r0) / tau_res
m = np.arange(m_min, m_max)

V_BB = np.zeros( shape=(len(m), len(k)), dtype=np.complex128 )
tau = np.transpose( np.tile(tau_r0 + m * tau_res, (len(k), 1)) )
#tau = np.tile((tau_r0 + m * tau_res)[:, np.newaxis], (1, len(k)))
t = PRI * k[:, np.newaxis] + tau_r0 + m * tau_res
t = np.transpose(t)

# Simulate the voltage out of the matched filter
for i in range(Ns):
    ri = np.sqrt( (x0 + x[i])**2 + (y0+y[i] - V*t)**2 )
    baseband_signal = targetgenerator(Ps[i], fdg, t, ri, lamb, tau_p, tau, alpha_lfm)
    V_BB += baseband_signal

#V_BB = V_BB / np.max(V_BB)

# DEBUG ONLY
'''
V_BB = np.abs( V_BB / np.max(V_BB) )
V_BB *= 255.0
range_doppler_map = V_BB.astype(np.uint8)
img = Image.fromarray(range_doppler_map)
img.show()
'''

ENABLE_RCMC = True

# Perform Range Cell Migration Correction (RCMC)
tau_p_cell = 1/BW
f = k * (1 / (K_L * tau_p_cell))
f = f[: ,None].T
delta_tau = 2 * (np.sqrt(x0**2 + (y0 - V*k*PRI)**2) - x0) / c
delta_tau = delta_tau[: ,None]
V_BB_fft = np.fft.fftshift( np.fft.fft(V_BB, int(K_L)-1, axis=0), axes=0) 
RCMC = np.exp(1j * 2 * np.pi * np.matmul(delta_tau, f))
RCMC = np.transpose(RCMC)

if (not ENABLE_RCMC):
    RCMC = np.ones(shape=RCMC.shape)
V_BB_corrected = np.fft.ifft(np.fft.fftshift((V_BB_fft * RCMC), axes=0), axis=0)

# Create the SAR image
sar_image = np.zeros(shape=(len(m), len(k)), dtype=np.complex128)
quadratic_phase_correction = np.exp(1j * np.pi * a0 * PRI**2 * k**2)
for i in range(len(m)):
#    V_o = np.fft.fftshift( np.fft.fft(V_BB[i] * quadratic_phase_correction, axis=0), axes=0 )
    V_o = np.fft.fftshift( np.fft.fft(V_BB_corrected[i] * quadratic_phase_correction, axis=0), axes=0 )
    sar_image[i] = V_o

sar_image /= np.max(sar_image)
sar_image = abs(sar_image)
sar_image *= 255
sar_image = sar_image.astype(np.uint8)
img = Image.fromarray(sar_image)
img.show()





