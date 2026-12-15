from typing import Tuple, Iterable, Union
import numpy as np
import soundfile as sf
from ..recipe import Recipe
import ketos.audio.waveform as kw
import ketos.audio.spectrogram.base as ks
import ketos.audio.audio as ka
from ketos.audio.signal.ndarray import ensure_ndarray


def _split_recipe(recipe: Recipe):
    """Helper function for splitting a recipe into waveform and spectrogram
    transformations and picking out the spectrogram class and arguments.

    TODO: check that all transformations are valid Ketos transformations

    :param recipe: Recipe for creating the Waveform or Spectrogram object. If a `str` is
        is provided it is interpreted as a file path and the function will attempt to load the
        recipe from the file, expecting it to be either in JSON or YAML format.
    :returns: The waveform recipe and (if included in the recipe) the spectrogram class, the
        arguments for initializing the class, and the spectrogram recipe.
    """
    spec_class = None
    spec_kwargs = None

    wf_recipe = Recipe()
    spec_recipe = Recipe()

    for name, _, kwargs in iter(recipe):
        if name in ka.SPECTROGRAM_CLASSES:
            spec_class = ka.SPECTROGRAM_CLASSES[name]
            spec_kwargs = kwargs
            continue

        if spec_class is None:
            wf_recipe.add(name, kwargs=kwargs)
        else:
            spec_recipe.add(name, kwargs=kwargs)

    return wf_recipe, spec_class, spec_kwargs, spec_recipe


def from_recipe(
    recipe: Recipe | str,
    filepath: str | list,
    start: float = 0,
    end: float = None,
    channel: int = 0,
    annotations: list[dict] = None,
    label: int = None,
    metadata: dict = None,
    as_numpy: bool = False,
) -> Union[kw.Waveform, ks.Spectrogram, np.ndarray]:
    """Create a Waveform or Spectrogram object from a recipe.

    With `as_numpy=True` the function returns the underlying NumPy array
    instead of the Waveform or Spectrogram object.

    .. important::

        If the recipe contains transformations *not* implemented in Ketos, the
        function must be called with `as_numpy=True`. Otherwise a `RuntimeError`
        will be raised.

    :param recipe: Recipe for creating the Waveform or Spectrogram object. If a `str` is
         is provided it is interpreted as a file path and the function will attempt to load the
         recipe from the file, expecting it to be either in JSON or YAML format.
    :param filepath: Path to one or several audio files, containing the acoustic data.
    :param start: Where to start reading in seconds from the start of the file.
        When multiple file paths are provided, the `start` time only applies to the
        first file; for all other files reading starts at the beginning of the file.
    :param end: Where to end reading in seconds from the start of the file.
        When multiple file paths are provided, the `end` time only applies to the last
        file; for all other files reading ends at the end of the file.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :param annotations: Annotations associated with the audio data. Only used if `as_numpy=False`.
    :param label: Integer label assigned to the acoustic data. Only used if `as_numpy=False`.
    :param metadata: May be used for providing custom metadata. Avoid using the keys `filename`,
        `start`, `channel` *cannot* as these are automatically set by the method. Only used if `as_numpy=False`.
    :param as_numpy: Return the underlying NumPy array instead of the Waveform or Spectrogram object.
        Must be set to `True` if the recipe contains transformations not implemented in Ketos.
    :returns: The Waveform or Spectrogram object, or the NumPy array if `as_numpy=True`.

    TODO: finish the example

    Examples:

        >>> recipe = [
        ...     ("tensor.resample", {"new_samplerate": 1000}),
        ...     ("tensor.magnitude_spectrogram", {"window_size": 0.12, "step_size": 0.04, "window": "hamming"}),
        ...     ("tensor.to_decibel", {}),
        ...     ("tensor.normalize", {}),
        ... ]
    """
    # if path, load recipe from JSON/YAML
    if isinstance(recipe, str):
        recipe = Recipe.load(recipe)

    if as_numpy:
        return _from_recipe_as_numpy(
            recipe=recipe,
            filepath=filepath,
            start=start,
            end=end,
            channel=channel,
        )

    return _from_recipe_as_ketos(
        recipe=recipe,
        filepath=filepath,
        start=start,
        end=end,
        channel=channel,
        annotations=annotations,
        label=label,
        metadata=metadata,
    )

def _from_recipe_as_numpy(
    recipe: Recipe,
    filepath: str | list,
    start: float = 0,
    end: float = None,
    channel: int = 0,
) -> np.ndarray:
    """Create a representation of the acoustic data from a recipe.

    :param recipe: Recipe for creating the acoustic representation.
    :param filepath: Path to one or several audio files, containing the acoustic data.
    :param start: Where to start reading in seconds from the start of the file.
        When multiple file paths are provided, the `start` time only applies to the
        first file; for all other files reading starts at the beginning of the file.
    :param end: Where to end reading in seconds from the start of the file.
        When multiple file paths are provided, the `end` time only applies to the last
        file; for all other files reading ends at the end of the file.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :returns: The acoustic representation.
    """
    # load the acoustic data
    x, sr = load(filepath, start, end, channel)

    # apply the transformations
    attrs = {"samplerate": sr}
    x = recipe.apply(x, attrs)

    # return as NumPy array
    return ensure_ndarray(x)


def _from_recipe_as_ketos(
    recipe: Recipe,
    filepath: str | list,
    start: float = 0,
    end: float = None,
    channel: int = 0,
    annotations: list[dict] = None,
    label: int = None,
    metadata: dict = None,
) -> Union[kw.Waveform, ks.Spectrogram]:
    """Create a Waveform or Spectrogram object from a recipe.

    :param recipe: Recipe for creating the acoustic representation.
    :param filepath: Path to one or several audio files, containing the acoustic data.
    :param start: Where to start reading in seconds from the start of the file.
        When multiple file paths are provided, the `start` time only applies to the
        first file; for all other files reading starts at the beginning of the file.
    :param end: Where to end reading in seconds from the start of the file.
        When multiple file paths are provided, the `end` time only applies to the last
        file; for all other files reading ends at the end of the file.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :param annotations: Annotations associated with the audio data.
    :param label: Integer label assigned to the acoustic data.
    :param metadata: May be used for providing custom metadata. Avoid using the keys `filename`,
        `start`, `channel` *cannot* as these are automatically set by the method.
    :returns: The Waveform or Spectrogram object.
    """
    # detect spectrogram type and class methods
    wf_recipe, spec_class, spec_kwargs, spec_recipe = _split_recipe(recipe)

    # load waveform
    wf = kw.Waveform.from_audiofile(
        filepath, start, end, channel, annotations, label, metadata
    )

    # apply transforms to waveform
    for name, _, kwargs in iter(wf_recipe):
        method_name = name.split(".")[-1]
        try:
            wf.__getattribute__(method_name)(**kwargs)

        except Exception as e:
            msg = (
                f"Failed to apply the waveform transformation `{method_name}`. "
                + str(e)
            )
            raise RuntimeError(msg)

    # if recipe only contains waveform transforms, end here
    if spec_class is None:
        return wf

    # initialize spectrogram instance
    spec = spec_class.from_waveform(wf, **spec_kwargs)

    # apply transforms to spectrogram
    for name, _, kwargs in iter(spec_recipe):
        method_name = name.split(".")[-1]
        try:
            spec.__getattribute__(method_name)(**kwargs)

        except Exception as e:
            msg = (
                f"Failed to apply the spectrogram transformation `{method_name}`: "
                + str(e)
            )
            raise RuntimeError(msg)

    return spec


class AudioLoader:
    """Class for loading segments of acoustic data from audio files.

    Several representations of the acoustic data are possible, including
    waveform, magnitude spectrogram, Mel spectrogram, and CQT spectrogram.

    The selection generator (`selections`) must implement the methods `__len__`, `__next__`, and `reset`,
    with `__next__` returning a tuple `(index, selection)` where,

      * **index** (int) - Unique index identifying the selection
      * **selection** (dict) - Selection parameters: `filepath`, `start`, `end`, `channel`, `label`, and `metadata`

    The annotation function (`annotator`), if provided, must accept the selection parameters as keyword arguments
    and return a list of dicts, with the following keys,

    .. csv-table::
        :header:  Name, Definition, Required

        label, Integer classification label, Yes
        start, Start time in seconds from the beginning of the audio segment, Yes
        end, End time in seconds from the beginning of the audio segment, Yes
        freq_min, Lower frequency bound in Hz, No
        freq_max, Upper frequency bound in Hz, No

    :param selections: Selection generator.
    :param recipe: Recipe for creating the Waveform or Spectrogram object. If a `str` is
        is provided it is interpreted as a file path and the function will attempt to load the
        recipe from the file, expecting it to be either in JSON or YAML format.
    :param annotator: Function for annotating the acoustic data segments.

    Examples:

        >>> # Specify the chain of audio transformations:
        >>> #  - downsample the signal to 1,000 Hz,
        >>> #  - compute the magnitude spectrogram, and
        >>> #  - finally, convert to decibels
        >>> from ketos.audio.recipe import Recipe
        >>> recipe = Recipe()
        >>> recipe.add("tensor.resample", kwargs={"new_samplerate": 1000})
        >>> recipe.add("tensor.magnitude_spectrogram", kwargs={"window_size": 0.12, "step_size": 0.04, "window": "hann", "add_color_axis": False})
        >>> recipe.add("tensor.to_decibel")
        >>>
        >>> # Create a selection table
        >>> import pandas as pd
        >>> sel = pd.DataFrame({'sel_id':[0, 1],'filepath':["2min.wav", "2min.wav"],'start':[0.10,0.12],'end':[0.46,0.42]})
        >>>
        >>> # Create a generator for iterating over all the selections
        >>> from ketos.audio import SelectionTableIterator
        >>> gen = SelectionTableIterator(selection_table=sel, data_dir="ketos/tests/assets/")
        >>>
        >>> # Create a data loader
        >>> from ketos.audio import AudioLoader
        >>> loader = AudioLoader(gen, recipe)
        >>>
        >>> # Print number of segments
        >>> print(len(loader))
        2
        >>> # Load and plot the first segment
        >>> idx, spec = next(loader)
        >>>
        >>> import matplotlib.pyplot as plt
        >>> fig, ax = spec.plot()
        >>> fig.savefig("ketos/tests/assets/tmp/spec_loader_2min_0.png")
        >>> plt.close(fig)

        .. image:: ../../../ketos/tests/assets/tmp/spec_loader_2min_0.png

    """

    def __init__(
        self,
        selections: Iterable,
        recipe: Recipe | str = Recipe(),
        annotator: callable = None,
    ):
        # if path, load recipe from JSON/YAML
        if isinstance(recipe, str):
            recipe = Recipe.load(recipe)

        if annotator is None:
            annotator = lambda **_: None

        self.selections = selections
        self.recipe = recipe
        self.annotator = annotator

    def __len__(self):
        return len(self.selections)

    def __iter__(self):
        self.reset()
        return self

    def __next__(self):
        """Get the next segment of acoustic data.

        :returns: The selection index and the acoustic data, transformed according to the specified recipe.
        """
        idx, s = next(self.selections)
        annotations = self.annotator(**s)
        x = from_recipe(self.recipe, **s, annotations=annotations)
        return idx, x

    def reset(self):
        """Reset the loader to the first selection."""
        self.selections.reset()


def get_duration(path: str, error: bool = False) -> float:
    """Get the duration of an audio file.

    :param path: Path to input audio file.
    :param error: Controls the behaviour of the function in cases where the file duration
        cannot be determined. If true, a RuntimeError is raised. If False (the default),
        the duration is set to zero.
    :returns: The duration in seconds.
    """
    try:
        info = sf.info(path)
        return info.frames / info.samplerate

    except sf.LibsndfileError as e:
        if error:
            raise RuntimeError(f"Unable to determine duration of {path}. {e}")
        return 0.0

def get_samplerate(filepath: str) -> int:
    """Get the sampling rate of an audio file.

    :param filepath: Path to the audio file.
    :returns: The sampling rate in Hz
    """
    with sf.SoundFile(filepath, "r") as f:
        return f.samplerate


def _load_file(
    filepath: str,
    start: float = 0,
    end: float = None,
    channel: int = 0,
) -> Tuple[np.ndarray, int]:
    """Helper function for loading data from a single audio file.

    Wrapper for `PySoundFile's read function <https://pysoundfile.readthedocs.io/en/latest/index.html#soundfile.read>`_.

    :param filepath: path to the audio file.
    :param start: Where to start reading in seconds from the start of the file. Defaults to 0.
    :param end: Where to end reading in seconds from the start of the file.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :returns: A 1D array containing the audio data and the sampling rate in Hz.
    """
    sr = get_samplerate(filepath)

    start = int(start * sr)
    stop = None if end is None else int(end * sr)

    x, sr = sf.read(file=filepath, start=start, stop=stop, always_2d=True)

    x = x[:, channel]

    x = np.asfortranarray(x)

    return x, sr


def load(
    filepath: str | list[str],
    start: float | list[float] = 0,
    end: float | list[float] = None,
    channel: int | list[int] = 0,
    smooth_size: int = 20,
) -> Tuple[np.ndarray, int]:
    """Read data from one audio file or several chained audio files.

    When loading from multiple files, the audio data is smoothly joined where the files meet.

    :param filepath: Path to the audio file(s). If multiple files are specified, they must all
        have the same sampling rate.
    :param start: Where to start reading in seconds from the start of the file. Defaults to 0.
        If multiple file paths are provided and only a single `start` time is specified, it is
        be applied only first file; for all other files reading starts at the beginning of the file.
    :param end: Where to end reading in seconds from the start of the file.
        If multiple file paths are provided and only a single `end` time is specified, it is
        applied only to the last file; for all other files reading ends at the end of the file.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :param smooth_size: Number of samples used for smoothly joining the signals when multiple
        file paths are specified. Default is 20.
    :returns: A 1D array containing the audio data and the sampling rate in Hz.
    :raises AssertionError: If multiple file paths are specified and the files do not share
        the same sampling rate.

    Examples:
        >>> from ketos.audio.load import load
        >>> x, sr = load("ketos/tests/assets/2min.wav")
        >>> # the function returns the sampling rate (in Hz) as an integer
        >>> type(sr)
        <class 'int'>
        >>> sr
        2000
        >>> # And the actual audio data is a numpy array
        >>> type(x)
        <class 'numpy.ndarray'>
        >>> len(x)
        241664
        >>> # Since each item in the vector is one sample,
        >>> # The duration of the audio in seconds can be obtained by
        >>> # dividing the the vector length by the sampling rate
        >>> len(x)/sr
        120.832
        >>> # It is also possible to load audio from multiple files.
        >>> # The data will be smoothly joined into a single array.
        >>> # Note that the files must have the same sampling rate.
        >>> # As a simple example, let us load two short audioclips and
        >>> # verify that the length of the combined signal equals the
        >>> # sum of the individual lengths,
        >>> x1, sr1 = load("ketos/tests/assets/super_short_1.wav")
        >>> len(x1)
        3
        >>> x2, sr2 = load("ketos/tests/assets/super_short_2.wav")
        >>> len(x2)
        3
        >>> x12, sr12 = load(
        ...     ["ketos/tests/assets/super_short_1.wav","ketos/tests/assets/super_short_2.wav"],
        ... )
        >>> len(x12)
        6
    """
    if isinstance(filepath, str):
        filepath = [filepath]

    assert len(filepath) > 0, "At least one audiofile path is required"

    num_files = len(filepath)

    if isinstance(start, (int, float)):
        start = [start] + [0 for _ in range(num_files - 1)]

    if end is None or isinstance(end, (int, float)):
        end = [None for _ in range(num_files - 1)] + [end]

    if isinstance(channel, int):
        channel = [channel for _ in filepath]

    msg = "`filepath`, `start`, `end`, `channel` have incompatible sizes:"
    msg += f" filepath={filepath}, start={start}, end={end}, channel={channel}"
    assert len(filepath) == len(start) == len(end) == len(channel), msg

    signals, samplerates = [], []

    for path_i, start_i, end_i, channel_i in zip(filepath, start, end, channel):
        x, sr = _load_file(path_i, start_i, end_i, channel_i)
        signals.append(x)
        samplerates.append(sr)

    for sr in samplerates[1:]:
        assert sr == samplerates[0], "Audio files must have the same samplerate"

    x = join(signals, smooth_size)

    return x, sr


def join(signals: list[np.ndarray], smooth_size: int = 20) -> np.ndarray:
    """Smoothly concatenate multiple mono audio signals to avoid abrupt transitions.

    This function joins a list of 1D audio signals by applying a short smooth
    crossfade at the junction between each pair of signals. This helps prevent
    audible artifacts such as clicks or pops that can occur when concatenating
    signals with differing amplitudes or phases.

    :param x: A list of 1D numpy arrays representing audio signals to be joined.
        Each signal is assumed to be mono (single-channel).
    :param smooth_size: The number of samples over which to apply a smooth
        transition between consecutive signals. Default is 20. If odd, it will
        be reduced by 1 to ensure even symmetry.
    :returns: The joined audio signal.

    Example
    -------
    Joining signals directly can cause harsh edges:

        [x x x x x X | Y y y y y y]   # abrupt cut creates a click

    Using `join()` applies a smooth crossfade between them:

        [x x x x x xXxXYyYy y y y y]   # smooth transition, no audible artifact

    >>> s1 = np.ones(1000)
    >>> s2 = -1 * np.ones(1000)
    >>> joined = join([s1, s2], smooth_size=40)
    """

    def smoothclamp(x, mi, mx):
        """Smoothing function"""
        return (
            lambda t: np.where(t < 0, 0, np.where(t <= 1, 3 * t**2 - 2 * t**3, 1))
        )((x - mi) / (mx - mi))

    # make sure smoothing length is even
    smooth_size -= smooth_size % 2

    x = signals[0]

    for y in signals[1:]:
        n = min(smooth_size, 2 * min(len(x), len(y)))

        if n == 0:
            x = np.concatenate([x, y], axis=0)

        else:
            # pad with own mirror
            x_padded = np.pad(x, (0, n // 2), mode="reflect", reflect_type="odd")
            y_padded = np.pad(y, (n // 2, 0), mode="reflect", reflect_type="odd")

            # split into non-overlapping and overlapping segments
            left = x_padded[:-n]
            left_overlap = x_padded[-n:]
            right_overlap = y_padded[:n]
            right = y_padded[n:]

            # compute values in overlap region
            w = smoothclamp(np.arange(n), 0, n - 1)
            mix = (1.0 - w) * left_overlap + w * right_overlap

            x = np.concatenate([left, mix, right], axis=0)

    return x
