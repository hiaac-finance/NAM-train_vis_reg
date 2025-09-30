from setuptools import setup, find_packages

setup(
    name="mynam",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "torch",
        "matplotlib",
        "scikit-learn",
    ],
)