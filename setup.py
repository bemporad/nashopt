"""
Build script for nashopt's compiled extension. All project metadata lives in
pyproject.toml; this file only declares the C extension nashopt.lq._gpaq_lib
(the gPAQ solver, gnep_pqp.c), which nashopt.lq.gpaq loads via ctypes.

The extension is optional: if it cannot be compiled (e.g., no C compiler),
installation still succeeds, and nashopt.lq.gpaq compiles the bundled C
sources on first use instead (see nashopt/lq/gpaq.py, _load_library()).

(C) 2026 A. Bemporad
"""

import sys
from setuptools import setup, Extension

if sys.platform == "win32":
    extra_compile_args = []
    libraries = []
else:
    extra_compile_args = ["-O2", "-std=c99"]
    libraries = ["m"]

gpaq_ext = Extension(
    "nashopt.lq._gpaq_lib",
    sources=[
        "src/nashopt/lq/_gpaq/gnep_pqp.c",
        "src/nashopt/lq/_gpaq/_gpaq_module.c",
    ],
    include_dirs=["src/nashopt/lq/_gpaq"],
    extra_compile_args=extra_compile_args,
    libraries=libraries,
    optional=True,
)

setup(ext_modules=[gpaq_ext])
