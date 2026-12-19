"""Advanced image denoising with autoencoders (TensorFlow / Keras)."""
import os

# Keep TensorFlow's C++ startup chatter out of the console (override by exporting the variable).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "1.0.0"
