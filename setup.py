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
    'art',
    'einops',
    'numpy>=1.20.0', # VERSION 2.1.2 uncomptaible with PYSYNPHOT
    'h5py',
    'ipykernel',
    'ipywidgets',
    'pillow>=5.3.0,!=8.3.*',
    'pytorch-fid',
    'scipy',
    'seaborn',
    'kornia',
    'matplotlib',
    'poppy==1.1.1',
    'torch==2.3.1',
    'torchvision>=0.18.1',
    'tqdm',
    'filelock',
    'fsspec',
    'jinja2',
    'networkx',
    'sympy',
    'packaging>=17.1',
    'huggingface_hub',
    'pyyaml',
    'torchmetrics>=1.4.0',
    # 'lightning-utilities>=0.11.6',
],
    python_requires='>=3.6',  # Specify the required Python version here
)
