import numpy as np
from ketos.utils import morlet_func


def gaussian_noise(num_samples: int, sigma: float = 1) -> np.ndarray:
    """Generate a Gaussian noise signal.

    :param num_samples: Length of the signal.
    :param sigma: Signal standard deviation.
    :returns: The signal.
    """
    assert sigma > 0, "sigma must be strictly positive"

    return np.random.normal(loc=0, scale=sigma, size=num_samples)


def morlet_wavelet(
    frequency: float,
    width: float,
    samplerate: int,
    num_samples: int = None,
    height: float = 1,
    displacement: float = 0,
    dfdt: float = 0,
) -> np.ndarray:
    """Acoustic signal with the shape of the Morlet wavelet.

    :param frequency: Frequency of the Morlet wavelet in Hz.
    :param width: Characteristic width of the Morlet wavelet in seconds (`sigma` of the Gaussian envelope).
    :param samplerate: Sampling rate in Hz.
    :param num_samples: Length of the generated signal (if no value provided, `num_samples = 6 * width * samplerate`).
    :param height: Peak amplitude of the signal.
    :param displacement: Peak temporal offset from center in seconds.
    :param dfdt: Rate of change in frequency as a function of time in Hz per second.
        If dfdt is non-zero, the frequency is computed as `frequency` + (`time` - `displacement`) * `dfdt`.
    :returns: The acoustic signal.
    """
    if num_samples is None:
        num_samples = int(6 * width * samplerate)

    # compute Morlet function at N equally spaced points
    stop = (num_samples - 1.0) / 2.0 / samplerate
    start = -stop
    time = np.linspace(start, stop, num_samples)
    x = morlet_func(
        time=time,
        frequency=frequency,
        width=width,
        displacement=displacement,
        norm=False,
        dfdt=dfdt,
    )
    x *= height

    return x


def cosine_wave(
    frequency: float,
    samplerate: int,
    duration: float = 1,
    height: float = 1,
    phase: float = 0,
) -> np.ndarray:
    """Acoustic signal with the shape of a cosine function.

    :param frequency: Frequency of the harmonic function in Hz.
    :param samplerate: Sampling rate in Hz.
    :param duration: Duration of the signal in seconds.
    :param height: Peak amplitude of the signal.
    :param phase: Phase offset in fractions of 2*pi.
    :returns: The acoustic signal.
    """
    num_samples = int(duration * samplerate)
    stop = (num_samples - 1.0) / 2.0 / samplerate
    start = -stop
    time = np.linspace(start, stop, num_samples)
    x = (time * frequency + phase) * 2 * np.pi
    x = height * np.cos(x)
    return x
