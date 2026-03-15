"""
Setup script for Quantitative Platform installation.

Usage:
    python setup.py install
    or
    pip install -e .
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="quant-platform",
    version="1.0.0",
    author="Quantitative Engineering Team",
    description="End-to-End Quantitative Investment Research & Portfolio Management Platform",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/quant-platform",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Natural Language :: English",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "quant-platform=main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
