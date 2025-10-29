from setuptools import setup, find_packages

setup(
    name='gesture_recognition_pillar_core',
    version='0.1.0',
    packages=find_packages(),
    include_package_data=True,  # For including model .pt files via MANIFEST.in
    install_requires=[
        "mediapipe==0.10.5",
        'torch==2.2.1',
        'opencv-python',
        'numpy<2.0',
        'scipy'
    ],
    author='Panagiotis Filntisis',
    author_email='pfilntisis@athenarc.gr',
    maintainer='Panagiotis Filntisis',
    maintainer_email='pfilntisis@athenarc.gr',
    description='Core gesture recognition for the PILLAR project',
    license='Apache-2.0',
)
