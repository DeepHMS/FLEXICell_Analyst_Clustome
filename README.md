# Clustome


ClustOme is a powerful visualization tool with various customizable user-friendly capabilities (e.g. user-defined clustering algorithms & respective parameters, custom visualization settings, feature selection) designed for researchers and data scientists to analyze high-dimensional biological data efficiently with ease, providing insight into complex underlying patterns through multiple analyses. With its GUI powered by the PyQt library and its clustering algorithms powered by python libraries (such as sklearn). 

# Features
- Interactive data visualization
- Multiple clustering algorithms (PCA, t-SNE, UMAP, PLS-DA)
- Covariate adjustment
- Feature selection
- Customizable plot options
- Support for various file formats (CSV, XLSX, AnnData)


## Installation

1. Ensure you have Python installed on your system. If not, download and install it from python.org.

2. Clone the Repository
```bash
git clone https://github.com/vivekdhara/ClustomeV1.0
cd clustome
```

3. Using Conda
```bash
conda create -n clustome_env python=3.8

conda activate clustome_env

conda install --file requirements.txt

```
OR
 

Using Pip
```bash

pip install -r requirements.txt

or

pip install PyQt5 plotly pandas numpy umap-learn scipy matplotlib scikit-learn anndata numba PyQtWebEngine

```

## Usage

1. Build Executable (.exe)
(Takes several minutes)
```bash

python setup.py build

```
2. Place the Images in the image folder in the Build Directory



3. Find the executable in the build folder.

## Support
If you encounter any issues or have questions, please open an issue on this GitHub repository.
