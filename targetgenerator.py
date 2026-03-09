import numpy as np

def targetgenerator(scatterer_amplitude, gross_doppler, t, scatterer_range, lamb, uncompressed_pulse_width, tau, lfm_alpha):
    '''
        function calculates the matched filter output for an LFM pulse
    
    '''
    c = 3e8
    ti = 2*scatterer_range / c

    L1 = np.sqrt(scatterer_amplitude) * np.exp(-1j * 2 * np.pi * gross_doppler * t) * np.exp(-1j * 4 * np.pi * scatterer_range/lamb)
    L2 = uncompressed_pulse_width - np.abs(tau - ti)
    L3 = np.sinc(lfm_alpha * (tau - ti) * (uncompressed_pulse_width - np.abs(tau - ti)))
    L4 = rectpuls( (tau-ti) / (2*uncompressed_pulse_width))
    
    voltage = L1 * L2 * L3 * L4
    
    '''
    print(f'DEBUG: scatterer amplitude: {scatterer_amplitude}')
    print(f'DEBUG: scatterer location: {scatterer_range}')
    print(f'DEBUG: max(L1): {np.max(L1)}')
    print(f'DEBUG: max(L2): {np.max(L2)}')
    print(f'DEBUG: max(L3): {np.max(L3)}')
    print(f'DEBUG: max(L4): {np.max(L4)}')
    '''

    return voltage

def rectpuls(t):
    return np.where(np.abs(t) <= 0.5, 1, 0)
    return 1 # TBD
