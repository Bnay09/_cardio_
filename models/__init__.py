"""
Modular architecture implementations for the CARDIO ECG benchmark.

All models faithfully reproduce the two-lead (MLII, V1) experimental
configurations in `experiments/` and expose unified parameter-counting
and serialization helpers.
"""

from models.cnn2d_stft import CNN2D, STFTPreprocessor
from models.inceptiontime import InceptionModule1D, InceptionBlock1D, InceptionTime1D
from models.resnet1d import BasicBlock1D, ResNet18_1D
from models.bilstm import BiLSTM
from models.mlp import MLP1D, build_mlp
from models.random_forest import build_random_forest
from models.rbf_svm import build_rbf_svm

__all__ = [
    "CNN2D",
    "STFTPreprocessor",
    "InceptionModule1D",
    "InceptionBlock1D",
    "InceptionTime1D",
    "BasicBlock1D",
    "ResNet18_1D",
    "BiLSTM",
    "MLP1D",
    "build_mlp",
    "build_random_forest",
    "build_rbf_svm",
]
