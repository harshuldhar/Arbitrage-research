from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension("_statarb_cpp",
        ["src/cpp/signals.cpp"],
    ),
]

setup(
    name="statarb_cpp",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
