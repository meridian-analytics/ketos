from typing import Tuple, Dict
from typing_extensions import Self
import yaml
import json
import numpy as np
import tensorflow as tf
from ketos.audio.signal.signal import apply_transform


class Recipe:
    """Interface for applying transformations to waveforms and spectrograms in a
    reproducible manner. The supported transformations include,

    * any of the transformations in :const:`ketos.audio.signal.signal.KETOS_TRANSFORMATIONS`
    * any function in your Python environment with the signature `fcn(x, *args, **kwargs) -> y`
      where `x` is the input array and `y` is the transformed, output array.

    :param transforms: Transformations applied to the input.

    Examples:
        >>> # Create a new recipe
        >>> from ketos.audio.recipe import Recipe
        >>> recipe = Recipe()
        >>>
        >>> # Use Ketos transformations to downsample the signal to 1,000 Hz,
        >>> # compute the magnitude spectrogram and finally convert to decibels,
        >>> recipe.add("tensor.resample", kwargs={"new_samplerate": 1000})
        >>> recipe.add("tensor.magnitude_spectrogram", kwargs={"window_size": 0.12, "step_size": 0.04, "window": "hann", "add_color_axis": False})
        >>> recipe.add("tensor.to_decibel")
        >>>
        >>> # Finally, use Scipy's `gaussian_filter` function to blur the spectrogram,
        >>> recipe.add("scipy.ndimage.gaussian_filter", kwargs={"sigma": 3.2})
        >>>
        >>> # The transformations and their arguments are stored in the recipe's `transforms` attribute.
        >>> # We can iterate through the transformations, like so
        >>> for name,args,kwargs in iter(recipe):
        ...     print(name, args, kwargs)
        tensor.resample () {'new_samplerate': 1000}
        tensor.magnitude_spectrogram () {'window_size': 0.12, 'step_size': 0.04, 'window': 'hann', 'add_color_axis': False}
        tensor.to_decibel () {}
        scipy.ndimage.gaussian_filter () {'sigma': 3.2}
        >>>
        >>> # Save the recipe to a JSON file
        >>> recipe_path = "ketos/tests/assets/tmp/myrecipe.json"
        >>> recipe.save(recipe_path)
        >>>
        >>> # Load the recipe again, at a later time
        >>> saved_recipe = Recipe.load(recipe_path)
        >>>
        >>> # Load some acoustic data
        >>> from ketos.audio.load import load
        >>> path = "ketos/tests/assets/grunt1.flac"
        >>> x, sr = load(path)
        >>>
        >>> # Apply the transformations to the acoustic data
        >>> attrs = {"samplerate": sr}
        >>> x = saved_recipe.apply(x, attrs)
        >>>
        >>> # Verify that the transformations produce a 2D Numpy array
        >>> print(type(x))
        <class 'numpy.ndarray'>
        >>> print(x.shape)
        (73, 61)
        >>>
        >>> # Cleanup
        >>> import os
        >>> os.remove(recipe_path)
    """

    def __init__(self, transforms: list[dict] = None):
        self.transforms = []
        self._counter = 0

        if transforms is not None:
            for tr in transforms:
                self.add(**tr)

    @classmethod
    def load(cls, path: str) -> Self:
        """Load a recipe from a JSON or YAML file.

        :param path: The path to the JSON/YAML file.
        :returns: The recipe

        The JSON file should be structured as shown in the example below,
        with every transformation encoded as a dictionary with the keys
        `name`, `args`, and `kwargs`.

        .. code-block:: json

            [
                {
                    "name": "tensor.resample",
                    "args": [],
                    "kwargs": {
                        "new_samplerate": 1000
                    }
                },
                {
                    "name": "tensor.magnitude_spectrogram",
                    "args": [],
                    "kwargs": {
                        "window_size": 0.12,
                        "step_size": 0.04,
                        "window": "hann",
                        "add_color_axis": false
                    }
                },
                {
                    "name": "tensor.to_decibel",
                    "args": [],
                    "kwargs": {}
                },
                {
                    "name":
                    "scipy.ndimage.gaussian_filter",
                    "args": [],
                    "kwargs": {
                        "sigma": 3.2
                    }
                }
            ]
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        return cls(data)

    def copy(self) -> Self:
        """Make a copy of this recipe.

        :returns: The copied recipe
        """
        return Recipe(self.transforms.copy())

    def save(self, path: str):
        """Save the recipe to a JSON file.

        :param path: The path to the JSON file. If the file already exists, it is overwritten.
        """
        with open(path, "w") as f:
            json.dump(self.transforms, f)

    def add(self, name: str, args: tuple = None, kwargs: dict = None):
        """Add a transformation to the recipe.

        :param name: The name of the Ketos transformation or the full path of the function.
        :param args: Positional arguments for the transformation.
        :param kwargs: Keyword arguments for the transformation function.

        .. important:: To be able to save the recipe to a JSON file, the positional and
            keyword arguments must be JSON serializable.

        Examples
            >>> # Create an empty recipe
            >>> from ketos.audio.recipe import Recipe
            >>> recipe = Recipe()
            >>>
            >>> # Add a couple of Ketos transformations with keyword arguments
            >>> recipe.add("tensor.resample", kwargs={"new_samplerate": 1000})
            >>> recipe.add("tensor.magnitude_spectrogram", kwargs={"window_size": 0.12, "step_size": 0.04, "window": "hann"})
            >>>
            >>> # Add a Scipy function with a keyword argument
            >>> recipe.add("scipy.ndimage.gaussian_filter", kwargs={"sigma": 3.2})
            >>>
            >>> # Add a Numpy funciton with a positional argument
            >>> recipe.add("numpy.add", args=(2,))
        """
        self.transforms.append(
            {"name": name, "args": args or (), "kwargs": kwargs or {}}
        )

    def apply(
        self, input: np.ndarray | tf.Tensor, attrs: dict = None
    ) -> np.ndarray | tf.Tensor:
        """Apply the transformations to an acoustic signal. The transformations are
        applied sequentially, in the order that they were added.

        :param input: The input array.
        :param attrs: Used for storing attributes of the acoustic signal such as sampling rate
            and frequency resolution. Ketos transformations can read values from this dictionary
            and update them.
        :returns: The transformed array.
        """
        output = input
        for name, args, kwargs in iter(self):
            output = apply_transform(name, output, args, kwargs, attrs=attrs)

        return output

    def __next__(self) -> Tuple[str, Tuple, Dict]:
        if self._counter >= len(self.transforms):
            raise StopIteration

        tr = self.transforms[self._counter]
        self._counter += 1
        return tr["name"], tr["args"], tr["kwargs"]

    def __iter__(self):
        self._counter = 0
        return self

    def __call__(
        self, input: np.ndarray | tf.Tensor, attrs: dict = None
    ) -> np.ndarray | tf.Tensor:
        return self.apply(input, attrs)
