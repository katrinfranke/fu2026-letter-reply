"""Startup shim for training with dualneuron-blocks under numpy 2.4 (analysis/6_macaque/null_train.sh puts this folder on
PYTHONPATH). dualneuron.training.features.load_features calls two private numpy.lib.format helpers that numpy 2.4
removed; they are restored here as thin wrappers around the public functions that remain."""
import numpy.lib.format as _fmt

if not hasattr(_fmt, "_check_version"):
    def _check_version(version):
        if version not in ((1, 0), (2, 0), (3, 0), None):
            raise ValueError(f"we only support format version (1,0), (2,0), and (3,0), not {version}")
    _fmt._check_version = _check_version

if not hasattr(_fmt, "_read_array_header"):
    def _read_array_header(fp, version, max_header_size=10000):
        if version == (1, 0):
            return _fmt.read_array_header_1_0(fp, max_header_size=max_header_size)
        return _fmt.read_array_header_2_0(fp, max_header_size=max_header_size)
    _fmt._read_array_header = _read_array_header
