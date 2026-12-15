from .ascad import load_ascad
from .aes_hd import load_aeshd
from .preprocess import *

DATA_TYPE = {
    "ascad": load_ascad,
    "aeshd": load_aeshd}

PREPROCESS_METHOD = {
    "no_preprocess": no_preprocessing, 
    "standardize": feature_standardization
}