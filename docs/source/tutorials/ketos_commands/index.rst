Tutorial: Ketos Commands
=============================

This is a CLI ( command-line interface) tool that offers a set of convenient executables for streamlining the development of acoustic deep learning models for detecting marine mammals. 


Currently, there are three commands available: `ketos-run`, `ketos-metrics` and `ketos-train`.

1. `ketos-run` allows you to execute models on a directory filled with audio files, offering multiple options for running these models to match your specific needs.
2. `ketos-metrics` follows directly afterward and allows you to pass the detections outputted by the `ketos-run` command and a set of annotations and compute performance metrics.
3. `ketos-train` allows you to train a deep learning model, integrating user-defined custom transformations, audio representations, and neural networks.

However, we are actively expanding our toolset and plan to introduce the following commands to make Ketos even more robust:

1. Data Preparation: Create training and test datasets from raw acoustic data by converting the audio into different formats such as spectrograms, cepstrogram, etc.

.. toctree::
    :maxdepth: 1

    Ketos Run <ketos_run/index>
    Ketos Metrics <ketos_metrics/index>
    Ketos Metrics <ketos_metrics/index>
    Ketos Train <ketos_train/index>