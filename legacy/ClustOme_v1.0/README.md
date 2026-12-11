> **Archived project — ClustOme v1.0 (2025)**
>
> This folder preserves **ClustOme**, the original standalone desktop application (Python/PyQt) for clustering and visualising high-dimensional single-cell data. It is kept here for reference and is **no longer maintained**.
>
> ClustOme's ideas continue as the **Clustome** module of [FLEXI-Cell Analyst v2](../../README.md), which runs in the web browser and adds side-by-side comparison of single-cell transcriptomes and proteomes: **https://deepbiswas-flexicell-analyst.hf.space/**
>
> Original repository: [vivekdhara/ClustomeV1.0](https://github.com/vivekdhara/ClustomeV1.0). The text below is the original ClustOme v1.0 documentation, unchanged.

---

# ClustOme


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

2. Ensure that you either have conda or pip installed on your system by using the `pip` or `conda` commands in the command line. For instructions on installing pip, refer to https://pip.pypa.io/en/stable/installation/, and for instructions on installing conda, refer to https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html. NOTE: You may have to use python3 and/or pip3 for the following commands below.

3. Clone this Repository in an appropriate directory either by using git, GitHub CLI or by using the clone functionality on the GitHub website.
  - Example of cloning repository using git
  ```bash
  git clone https://github.com/vivekdhara/ClustomeV1.0
  cd ClustomeV1.0
  ```

4. Install the neccesary dependencies needed to run the ClustOme tool by either using conda or pip. Refer to step 2 of Installation if there are any issues with the following commands:
  - Installation using conda
  ```bash
  conda create -n clustome_env python=3.8
  
  conda activate clustome_env
  
  conda install --file requirements.txt

  ```
  OR
  - Installation using pip
  ```bash
  
  pip install -r requirements.txt
  
  or
  
  pip install PyQt5 plotly pandas numpy umap-learn scipy matplotlib scikit-learn anndata numba PyQtWebEngine
  
  ```
5. In the same directory, build the executable file that will be used to access the application (with the file extension .exe) by running the following command with setup.py (NOTE: It may take several minutes to build): 
   ```bash
   
   python setup.py build

   ```
6. After running the command in step 4 of the Installation, a build directory / folder should appear. For this step, place the Images folder into an image folder in the build directory.
  
7. Run the executable (.exe) in the build directory

## Workflow

![alt text](https://github.com/vivekdhara/ClustomeV1.0/blob/4a29ce4c0d49419a16b98115c47ddc6385121759/ClustOme%20Workflow.png)

## Usage
1. Open the executable file (refer to step 7 of Installation)
2. As an alternative to this section of the GitHub, press the tutorial button on the upper right hand side of the welcome page of the tool.
3. On the next page, choose the appropriate file format (CSV, XLSX, AnnData) and upload the dataset and respective metadata file.
4. To ensure the validity of the data uploaded, drag your mouse from the upper left hand corner of the preview windows and ensure that the highlighed data matches the content of your files
5. On the next page, select the desired covariates on the upper left hand side of the screen, from the metadata file, that you want to analyze
6. On the upper right hand side of the screen, if desired, enable the feature selection by clicking on the check-box, and list the features you want to analyze among the data in the text box (seperated by FILL IN HERE AFTER FINDING OUT)
7. Choose the appropriate clustering algorithm (INSERT INFORMATION IN TOOL ABOUT WHEN TO APPLY WHICH), and fill in the algorithm parameters by either typing into the boxes under that section or by using the up and down arrows on the right side of the boxes.
8. By right clicking on the resulting graph, you can reload the plot. Furthermore, you can customize the plot axes by clicking on the settings tab on the right side of the page and filling in the appropriate information into the respective boxes. Note: You can also increase or decrease the number of ticks on each axis by using the sliders on the same settings tab.
9. Under the coloring tab on the right side of the page, you can choose custom color palettes by pressing the drop down, and you can define custom coloring schemes by pressing the appropriate check box.
10. Under the advanced tab on the right side of the page, you can choose to show confidence intervals by pressing on the check box, and you can customize the specific settings below.
11. Under the export tab on the right side of the page, you can choose the appropriate export file format, and you can download the file by pressing the download button.


## Support
If you encounter any issues or have questions, please open an issue on this GitHub repository.
