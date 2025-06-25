# Clustome


ClustOme is a powerful visualization tool with various customizable user-friendly capabilities (e.g. user-defined clustering algorithms & respective parameters, custom visualization settings, feature selection, various imput file formats) designed for researchers and data scientists to analyze high-dimensional biological data efficiently with ease, providing insight into complex underlying patterns through multiple analyses. With its GUI powered by the PyQt library and its clustering algorithms powered by python libraries (such as sklearn). 

# Features

**Data Analysis and Processing Customization**
- Support for various file formats (CSV, XLSX, AnnData), creating a versatile platform
- Multiple clustering algorithms (PCA, t-SNE, UMAP, PLS-DA) that reduce the dimensionality of the data while preserving data patterns
- Multiple customizable algorithm paramaters in order to find the optimal data visualization
- Data Preview Functionality to determine the validity of the data contents
- Consideration of metadata when analyzing dataset
- Covariate adjustment in order to determine data group-specific trends
- Custom feature selection to determine categories and criteria of comparison between data points (e.g. Selecting the genes to compare between cells)
  
**Interactive Data Visualization**
- Zooming functionalities to focus on specific regions of data for visualiation
- Clustering & Coloring of data points in order to visualize group-specific trends and to categorize data
- Custom plot modifications (e.g. axis labeling & sizing)
- Exportation and file saving functionalities (PNG, JPG, HTML)
  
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

## Workflow

## Usage

1. Build Executable (.exe)
(Takes several minutes)
```bash

python setup.py build

```
2. Place the Images in the image folder in the Build Directory



3. Find the executable in the build folder.

## Example Usage


## Support
If you encounter any issues or have questions, please open an issue on this GitHub repository.
