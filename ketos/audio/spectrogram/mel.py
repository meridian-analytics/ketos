import numpy as np
from ketos.audio.axis import Axis
from .base import Spectrogram


class MelSpectrogram(Spectrogram):
    """Class for handling Mel spectrogram representations of single-channel (mono) acoustic data.

    :param x: A 2D array with the spectrogram data.
    :param time_axis: Time axis.
    :param freq_axis: Frequency axis.
    :param metadata: Metadata used to trace the data source. Typically includes the fields `filename`, `start`, `channel`.
    :param annotations: Annotations associated with the acoustic data.
    :param label: Integer label assigned to the acoustic data.
    :param recipe: Ketos transforms that have been applied to the raw acoustic data to
        obtain the spectrogram. Each item in the list is a (str,dict) tuple
        specifying the name and the keyword arguments of the transformation.
    """

    def __init__(
        self,
        x: np.ndarray,
        time_axis: Axis,
        freq_axis: Axis,
        metadata: dict = None,
        annotations: list[dict] = None,
        label: int = None,
        recipe: list = None,
    ):
        super().__init__(
            x,
            time_axis=time_axis,
            freq_axis=freq_axis,
            metadata=metadata,
            annotations=annotations,
            label=label,
            recipe=recipe,
        )

    @classmethod
    def from_waveform(cls, wf, **kwargs):
        raise NotImplementedError("Mel spectrogram not yet implemented")

    def plot(self, num_labels, *args, **kwargs):
        fig, ax = super().plot(*args, **kwargs)
        num = min(self.get_data().shape[1] + 1, num_labels)
        ticks, labels = self.freq_axis.ticks_and_labels(num_labels=num)
        ax.set_yticks(ticks, labels)
        return fig, ax
