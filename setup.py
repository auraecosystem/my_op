# Copyright 2018 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Package the legacy TensorFlow examples and Aura native operator runtime."""

from setuptools import find_packages, setup
from setuptools.command.install import install
from setuptools.dist import Distribution

__version__ = "0.1.0"
project_name = "tensorflow-custom-ops"


class InstallPlatlib(install):
    def finalize_options(self):
        install.finalize_options(self)
        self.install_lib = self.install_platlib


class BinaryDistribution(Distribution):
    """Mark the distribution as platform-specific for native shared libraries."""

    def has_ext_modules(self):
        return True

    def is_pure(self):
        return False


setup(
    name=project_name,
    version=__version__,
    description=(
        "TensorFlow custom-op examples and a backend-neutral native operator runtime"
    ),
    author="Seriki walter Yakub",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[],
    extras_require={
        "tensorflow": ["tensorflow>=2.1.0"],
        "pytorch": ["torch>=2.0.0"],
        "all": ["tensorflow>=2.1.0", "torch>=2.0.0"],
    },
    include_package_data=True,
    zip_safe=False,
    distclass=BinaryDistribution,
    cmdclass={"install": InstallPlatlib},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    license="Apache-2.0",
    keywords="native operators tensorflow pytorch lmlm machine learning",
)
