from .spectrogram import MagSpectrogram
from .spectrogram import MelSpectrogram
from .spectrogram import CQTSpectrogram


SPECTROGRAM_CLASSES = {
    "tensor.magnitude_spectrogram": MagSpectrogram,
    "ndarray.cqt_spectrogram": CQTSpectrogram,
    "tensor.mel_spectrogram": MelSpectrogram,
}
"""Dictionary of Spectrogram classes implemented in Ketos and their corresponding transformations.
"""
