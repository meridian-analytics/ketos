import keras
from ketos.audio.recipe import Recipe


@keras.saving.register_keras_serializable(package="ketos")
class AudioTransformationLayer(keras.layers.Layer):
    """Audio transformation layer.

    :param recipe: Transformations applied to the acoustic input data.
        A `str` input is interpreted as a path to a JSON/YAML recipe file.
        See the :mod:`ketos.audio.recipe` module for more details.
    :param attrs: Properties of the acoustic data. For example, several
        of the transformation implemented in Ketos require the sampling
        rate to be provided with the key `samplerate`. See the
        :mod:`ketos.audio.signal.signal` module for further details.

    Example:
        >>> # Define a sequence of transforms to compute a decibel-scale magnitude spectrum
        >>> # normalized to zero mean and unit standard deviation,
        >>> transforms = [
        ...     {'name': 'tensor.magnitude_spectrogram', 'kwargs': {'window_size': 0.12, 'step_size': 0.04, 'window': 'hann'}},
        ...     {'name': 'tensor.to_decibel'},
        ...     {'name': 'tensor.normalize'},
        ... ]
        >>>
        >>> # Load a short audioclip
        >>> from ketos.audio import load
        >>> path = "ketos/tests/assets/grunt-2kHz.flac"
        >>> x, sr = load(path)
        >>>
        >>> # Store the sampling rate in a dict
        >>> attrs = {"samplerate": sr}
        >>>
        >>> # Now create a Keras layer that performs the desired sequence of transformations
        >>> from ketos.neural_networks.layers import AudioTransformationLayer
        >>> spec_layer = AudioTransformationLayer(transforms, attrs)
        >>>
        >>> # Pass the audioclip as input to the layer
        >>> x = spec_layer(x)
        >>>
        >>> # The output is a decibel-scale, normalize magnitude spectrum with shape
        >>> print(x.shape)
        (73, 121, 1)
    """

    def __init__(self, recipe: Recipe | list[dict] | str, attrs: dict = None, **kwargs):
        super().__init__(**kwargs)

        # if path, load config from JSON/YAML
        if isinstance(recipe, str):
            recipe = Recipe.load(recipe)

        # if list of transforms
        elif isinstance(recipe, list):
            recipe = Recipe(recipe)

        self.recipe = recipe
        self.attrs = attrs or {}

    def call(self, inputs, training=None):
        attrs = self.attrs.copy()
        return self.recipe(inputs, attrs)

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def get_config(self):
        config = super().get_config()
        config.update({"recipe": self.recipe.transforms, "attrs": self.attrs})
        return config
