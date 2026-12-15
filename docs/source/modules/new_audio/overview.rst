.. _audio_overview:

Audio Overview
==============


.. contents::


Introduction
-------------

The audio module provides high-level interfaces for loading and manipulating acoustic data 
and computing various acoustic data representations such as magnitude spectrograms and CQT 
spectrograms. 

For read/write operations on audio files we rely extensively on `SoundFile <https://pysoundfile.readthedocs.io/en/latest/index.html>`_. 
Where possible, we use `Tensorflow <https://www.tensorflow.org/>`_ to implement GPU-accelerated signal-processing functions, 
and otherwise we rely on `NumPy <https://numpy.org/>`_, `SciPy <https://scipy.org/>`_ and `LibROSA <https://librosa.github.io/librosa/>`_. 

The following acoustic representations are supported by Ketos,

- :class:`Waveform <ketos.audio.waveform.Waveform>`
- :class:`Magnitude spectrogram <ketos.audio.spectrogram.mag.MagSpectrogram>`
- :class:`Mel spectrogram <ketos.audio.spectrogram.mel.MelSpectrogram>`
- :class:`CQT spectrogram <ketos.audio.spectrogram.cqt.CQTSpectrogram>`

In addition, Ketos also supports custom audio repsentations defined by the user.


Waveforms
---------

The :class:`Waveform <ketos.audio.waveform.Waveform>` class provides a convenient 
interface for working with raw acoustic data. For example, the following command will 
load a segment of acoustic data from a FLAC file into memory:: 

   >>> # Load 6-s long segment of acoustic data, starting 3 s from the beginning of the audio file
   >>> from ketos.audio.waveform import Waveform
   >>> wf = Waveform.from_audiofile('sound.flac', start=3.0, end=9.0) 

The Waveform object thus created stores the acoustic data along with metadata about the data source.
These data can be retrieved as follows::

    >>> # Retrieve the acoutic data as a NumPy array
    >>> x = wf.data
    >>> type(x)
    <class 'numpy.ndarray'>
    >>> # Print the sampling rate
    >>> print(wf.samplerate)
    1000
    >>> # Print metadata about the data source
    >>> print(wf.metadata)
    {"filename": "sound.flac", "start": 3.0, "end": 9.0}

The Waveform class has a number of useful methods for manipulating acoustic data, e.g., 
changing the sampling rate (:meth:`resample <ketos.audio.waveform.Waveform.resample>`), 
and for generating synthetic acoustic data, e.g. a Morlet wavelet (:meth:`morlet <ketos.audio.waveform.Waveform.morlet>`).
Using simple, synthetic waveforms as inputs can be a good way to validate and benchmark your 
data processing pipeline.


Spectrograms
-------------

Three different types of spectrograms are implemented in Ketos,

- :class:`Magnitude spectrogram <ketos.audio.spectrogram.mag.MagSpectrogram>`
- :class:`Mel spectrogram <ketos.audio.spectrogram.mel.MelSpectrogram>`
- :class:`CQT spectrogram <ketos.audio.spectrogram.cqt.CQTSpectrogram>`

All are derived from the same :class:`Spectrogram <ketos.audio.spectrogram.base.Spectrogram>` 
parent class. 

The Spectrogram classes provide interfaces for computing and manipulating 
spectral frequency presentations of acoustic data. Like a Waveform object, 
a Spectrogram object can also be created directly from an audio file::

    >>> from ketos.audio.spectrogram import MagSpectrogram
    >>> audio_path = "ketos/tests/assets/grunt-2kHz.flac"
    >>> spec_kwargs = {"window_size": 0.10, "step_size": 0.04, "window": "hamming"}
    >>> spec = MagSpectrogram.from_audiofile('sound.flac', start=3.0, end=9.0)

The MagSpectrogram object thus created stores the spectrogram values and 
metadata about the data source,

    >>> # Retrieve the spectrogram values as a NumPy array
    >>> x = spec.data
    >>> type(x)
    <class 'numpy.ndarray'>
    >>> print(x.shape)
    (73, 101)
    >>> # Print metadata about the data source
    >>> print(spec.metadata)
    {"filename": "sound.flac", "start": 3.0, "end": 9.0}

The bin sizes and ranges of the time and frequency axes can be obtained as follows,

    >>> print(spec.time_axis.bin_width(), spec.time_axis.min(), spec.time_axis.max())
    0.0 2.92
    >>> print(spec.freq_axis.bin_width(), spec.freq_axis.min(), spec.freq_axis.max())
    0.0 1000.0

Moreover, the Spectrogram object also stores the specrogram parameters,

    >>> print(spec.recipe.transforms)
    [{'name': 'tensor.magnitude_spectrogram', 'args': (), 'kwargs': {'window_size': 0.1, 'step_size': 0.04, 'window': 'hamming'}}]

The Spectrogram classes have a number of useful data manipulation methods, e.g., 
for converting the to decibel scale (:meth:`to_decibel <ketos.audio.spectrogram.base.Spectrogram.to_decibel>`) 
or for cropping the frequency dimension (:meth:`crop <ketos.audio.spectrogram.mag.MagSpectrogram.crop>`). 


Labels
------

   The `label` attribute may be used to assign a single, integer label to a Waveform or Spectrogram instance.

   >>> wf.label = 3


Annotations
------------

    The `annotations` attribute allows you to associate one or several annotations with 
    a Waveform or Spectrogram instance. Annotations must be provided in the form of 
    dictionary with the following keys,

    .. csv-table::
        :header:  Name, Definition, Required

        label, Integer classification label, Yes
        start, Start time in seconds from the beginning of the waveform/spectrogram, No
        end, End time in seconds from the beginning of the waveform/spectrogram, No
        freq_min, Lower frequency bound in Hz, No
        freq_max, Upper frequency bound in Hz, No

    For example,

    >>> a = {"start":1.1, "end":1.6, "freq_min":70, "freq_max":400, "label":1}
    >>> spec.annotations.append(a)
    >>> fig, ax = spec.plot(draw_annotations=True)

    .. image:: ../../../../ketos/tests/assets/tmp/spec_w_annot_box.png


Transformations & Recipies
---------------------------

    Ketos implements a number of functions for manipulating and transforming acoustic data,
    e.g., downsampling a waveform or resizing a spectrogram, to name just a few. Consult 
    the :mod:`ketos.audio.signal.signal` module to view the full list of *transformations*.

    The :class:`ketos.audio.recipe.Recipe` class provides a convenient interface for 
    managing acoustic processing pipelines where multiple transformations are chained 
    together. One useful feature of the Recipe class is that it lets you save your 
    processing pipeline and load it again at a later time.

    Also, recipies are not limited to the transformations implemented in Ketos. They may 
    include any function available in your Python environment, provided the function interface 
    meets some basic requirements - see the :mod:`ketos.audio.signal.signal` module for 
    details. The function can be one implemented in a third-party package, e.g, SciPy or even 
    a custom function that you have implemented yourself.

    Recipies can be created explicitly, as in the example below, but are also constructed 
    implicitly when you work with an instance of the Waveform or Spectrogram classes and 
    stored in the `recipe` attribute.

    >>> # Create a new, empty recipe
    >>> from ketos.audio.recipe import Recipe
    >>> recipe = Recipe()
    >>>
    >>> # Add a few Ketos transformations to the recipe
    >>> recipe.add("tensor.resample", kwargs={"new_samplerate": 1000})
    >>> recipe.add("tensor.magnitude_spectrogram", kwargs={"window_size": 0.12, "step_size": 0.04, "window": "hann", "add_color_axis": False})
    >>> recipe.add("tensor.to_decibel")
    >>>
    >>> # Add a Scipy function to the recipe
    >>> recipe.add("scipy.ndimage.gaussian_filter", kwargs={"sigma": 3.2})
    >>>
    >>> # Save the recipe to a JSON file
    >>> recipe.save("myrecipe.json")
    >>>
    >>> # Load the recipe again, at a later time
    >>> saved_recipe = Recipe.load("myrecipe.json")
    >>>
    >>> # Load some acoustic data
    >>> from ketos.audio.load import load
    >>> x, sr = load("audio.flac")
    >>>
    >>> # Apply the transformations to the acoustic data
    >>> attrs = {"samplerate": sr}
    >>> x = saved_recipe(x, attrs)   

    We can also use the recipe to create a *Tensorflow Layer* to perform 
    the same sequence of transformation, allowing us to bake them into the
    neural network,

    >>> from ketos.neural_networks.layers import AudioTransformationLayer
    >>> transform_layer = AudioTransformationLayer(recipe_path, attrs)
    >>> x = transform_layer(x)


Selection & Annotation Tables
-----------------------------

    In Ketos, we distinguish between *selections* and *annotations* as follows,

      - A *selection* is a segment of acoustic data extracted from an audio file.
      - An *annotation* is time-frequency box with a label (or a set of labels) typically identifying or classifying a sound in terms of its source and type

    Accordingly, selection and annotation tables have similar - but not identical - structures, 

    **Selection Tables**

    .. csv-table::
        :header:  Name, Definition, Required

        sel_id, Unique selection identifier, Yes
        filepath, Path to the audio file (relative or absolute), Yes
        start, Selection start time in seconds from the beginning of the audio file, Yes
        end, Selection end time in seconds from the beginning of the audio file, Yes
        channel, Which channel should be used in case of stereo data, No
        label, Integer classification label, No

    **Annotation Tables**

    .. csv-table::
        :header:  Name, Definition, Required

        annot_id, Unique annotation identifier, Yes
        filename, Audio file name, Yes
        label, Integer classification label, Yes
        channel, The channel number in case of stereo data, No
        start, Annotation start time in seconds from the beginning of the audio file, Yes
        end, Annotation end time in seconds from the beginning of the audio file, Yes
        freq_min, Lower frequency bound in Hz, No
        freq_max, Upper frequency bound in Hz, No

    In both cases, additional columns may be included if desired. Consult the :mod:`ketos.audio.annotation` 
    and :mod:`ketos.audio.load.selection` modules for more details.


AudioLoader
------------

The :class:`AudioLoader <ketos.audio.load.load.AudioLoader>` provides 
a convenient interface for loading segments of acoustic data into memory. 

The example below illustrates two different use cases, one in which the 
segments are specified in a *Selection Table* and another in which the 
segments are created by sliding a fixed-size window across the acoustic 
dataset with a some finite step size.

    >>> # Use case I: Given a seletection table, create an iterator 
    >>> from ketos.audio import SelectionTableIterator
    >>> gen = SelectionTableIterator(selection_table, data_dir="/home/user/data")
    >>>
    >>> # Pass the iterator and a recipe to the AudioLoader
    >>> from ketos.audio import AudioLoader
    >>> loader = AudioLoader(gen, recipe)
    >>>
    >>> # Load the first segment of acoustic data
    >>> idx, spec = next(loader) 

    >>> # Use case II: Create a window slider with window size of 1.0s and step size of 0.2s
    >>> from ketos.audio.load.selection import WindowSlider
    >>> slider = WindowSlider(1.0, 0.2, data_dir="/home/user/data")
    >>>
    >>> # Pass the window slider and a recipe to the AudioLoader
    >>> from ketos.audio import AudioLoader
    >>> loader = AudioLoader(slider, recipe)
    >>>
    >>> # Load the first segment of acoustic data
    >>> idx, spec = next(loader) 

See the documentation of the :ref:`load` module for more examples and details.

