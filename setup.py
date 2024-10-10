from setuptools import setup, find_packages

exec(open('spread/version.py').read())

setup(
    name='spread',
    packages=find_packages(),
    version=__version__,
    license='MIT',
    description='Smart Psf Reconstruction and Estimation with Aberration-guided Diffusion',
    author='Lucas Sauniere',
    author_email='sauniere@cppm.in2p3.fr',
    # url='https://github.com/lucas_sauniere/spread',
    long_description_content_type='text/markdown',
    keywords=[
        'point spread function',
        'generative models',
        'diffusion models',
        'deep learning',
    ],
    install_requires=[
        'accelerate',
        'einops',
        'numpy',
        'h5py',
        'pillow',
        'pytorch-fid',
        'scipy',
        'seaborn' # Is it really mandatory ?
        'matplotlib',
        'torch',
        # 'torch>=2.0',
        'torchvision',
        'tqdm'
    ],
    python_requires='>=3.6',  # Specify the required Python version here
)
