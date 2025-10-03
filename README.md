# NAM train_vis_reg

A package containing code for training and visualizing Neural Additive Models (NAMs).

## Installation

Before using this package or running any of its examples, install the package using pip:

```bash
pip install -e .
```

This command should be run from the root directory of the project, where the `setup.py` file is located.

## Project Structure

One of the main purposes of this package is to provide a NAM implementation in PyTorch, as the original paper's implementation is in TensorFlow. This package extends upon an implementation found [here](https://github.com/kherud/neural-additive-models-pt).

The project is structured as follows:

- `mynam/`: Contains the main code for the NAM implementation.
  - `nam.py`: Contains the definition of the NAM model. Implementation may be a little confusing, as the original author made the decision to make the PyTorch code similar to TensorFlow's structure.
  - `nam_utils.py`: Utility functions for NAMs, includes functions for training and evaluating the models.
  - `nam_visualizer.py`: Functions for visualizing the learned functions of the NAM.
  - `ptnam/`: A different pre-existing ([from here](https://github.com/kherud/neural-additive-models-pt)) implementation of the NAM in PyTorch. Was brought here for comparison, but ultimately not used that much.
- `experiments/`: Contains Jupyter notebooks demonstrating the use of the NAM implementation on various datasets. Experiments were conducted during the development of the package, and may not be fully polished. NOTE: to download the datasets used in the experiments, run the `experiments/data/download_data.py` script.
- `examples/`: Contains simpler Jupyter notebooks that serve as basic examples of how to use the NAM implementation.

### A note for whoever is going to work on this next

A lot of time was spent trying to regularize the NAM feature functions. L2 regularization (weight decay in PyTorch) was found to be VERY important, as otherwise the model would fail to generalize (~3 weeks were spent just debugging this!).
Also, the use of the ExU activation function (from the original paper) was found to be not very useful, and in some cases harmful.

The original goal of this project was to somehow control the smoothness of the learned functions, and see how that affected performance. The initial idea was to use spectral normalization to control the Lipschitz constant of each feature network, as is shown by the last experiment notebooks.

The pickled experiments were generated before the project was packaged, so they most likely will not load, as their module/class name have changed. I am not sure if they are recoverable, but, in case they aren't, the code to generate them is still in the notebooks (this shouldn't take more than a day).
