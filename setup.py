from setuptools import setup, find_packages

setup(
    name="firedrake_peds_1d",
    version="0.1.0",
    description="Firedrake implementation of PEDS for 1D diffusion",
    author="Caitlin O'Hara",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=["firedrake", "torch", "numpy"],
)