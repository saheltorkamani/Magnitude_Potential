import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent

OUTPUTS_DIR = PROJECT_ROOT / 'outputs'

GAUSSIAN_DATA_DIR           = OUTPUTS_DIR / 'Distributions_Analysis'
MAGNITUDE_VS_N_DATA_DIR     = GAUSSIAN_DATA_DIR / 'magnitude_vs_n'
CONSTANT_T_DATA_DIR         = GAUSSIAN_DATA_DIR / 'constant_t'

MAGNITUDE_POTENTIAL_DATA_DIR   = OUTPUTS_DIR / 'Magnitude_Potential'
MAGNITUDE_POTENTIAL_MODELS_DIR = MAGNITUDE_POTENTIAL_DATA_DIR / 'models'

TORCHVISION_DATA_DIR = PROJECT_ROOT / 'data'

FIGURES_DIR = PROJECT_ROOT / 'images'

GAUSSIAN_FIG_DIR             = FIGURES_DIR / 'Distributions_Analysis'
MAGNITUDE_VS_N_FIG_DIR       = GAUSSIAN_FIG_DIR / 'magnitude_vs_n'
CONSTANT_T_FIG_DIR           = GAUSSIAN_FIG_DIR / 'constant_t'

MAGNITUDE_POTENTIAL_FIG_DIR  = FIGURES_DIR / 'Magnitude_Potential'

GROKKING_DATA_DIR = MAGNITUDE_POTENTIAL_DATA_DIR / 'grokking'
GROKKING_FIG_DIR  = MAGNITUDE_POTENTIAL_FIG_DIR  / 'grokking'
