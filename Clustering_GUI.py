from PyQt5.QtWebEngineWidgets import QWebEngineView
import sys, os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from umap import UMAP
from scipy import interpolate
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.cross_decomposition import PLSRegression
from PyQt5.QtWidgets import (QGridLayout, QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QCheckBox, QStackedWidget,
                             QScrollArea, QTableWidget, QTableWidgetItem, QFrame, QTextEdit,
                             QComboBox, QSizePolicy, QProgressBar, QHeaderView, QMessageBox,
                             QProgressDialog, QSlider, QSpinBox, QDoubleSpinBox, QLineEdit,
                             QTabWidget)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QUrl, QSize
from PyQt5.QtGui import QPixmapCache, QFont, QFontDatabase, QMovie, QPixmap
from PyQt5.QtWidgets import QButtonGroup,QRadioButton,QMessageBox
from plotly.colors import sequential, qualitative, diverging
from numba import NumbaWarning
import warnings

class DataProcessor(QThread):
    """
    A QThread subclass that handles background processing of data for clustering analysis.
    
    This class processes data files, performs feature selection, covariate adjustment,
    scaling, and dimensionality reduction in a separate thread to prevent UI freezing.
    
    Signals:
        finished (object): Emitted when processing is complete, contains the processed data
        error (str): Emitted when an error occurs during processing
        progress (int, str): Emitted to update progress, contains percentage and message
    """
    
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, data_file, metadata_file, covariates, pasted_features=None, algorithm='PCA',algorithm_params=None):
        """
        Initialize the DataProcessor.

        Args:
            data_file (str): Path to the main data file (CSV, XLSX, or AnnData)
            metadata_file (str): Path to the metadata file
            covariates (list): List of covariate names to adjust for
            pasted_features (list, optional): List of specific features to analyze
            algorithm (str, optional): Dimensionality reduction algorithm to use. Defaults to 'PCA'
            algorithm_params (dict, optional): Parameters for the chosen algorithm
        """
        super().__init__()
        self.data_file = data_file
        self.metadata_file = metadata_file
        self.covariates = covariates
        self.pasted_features = pasted_features
        self.algorithm = algorithm
        self.algorithm_params = algorithm_params or {}

    def run(self):
        """
        Execute the data processing pipeline in a separate thread.
        
        This method:
        1. Loads and validates the data
        2. Performs feature selection if specified
        3. Adjusts for covariates if any are selected
        4. Scales the data
        5. Performs dimensionality reduction
        6. Emits progress updates throughout the process
        
        Raises:
            ValueError: If specified features don't exist in the dataset
            Exception: For any other processing errors
        """
        try:
            # Suppress warnings
            import warnings
            warnings.filterwarnings('ignore', category=FutureWarning)
            warnings.filterwarnings('ignore', category=UserWarning)
            
            total_rows = 0  # Will be set after loading data
            processed_rows = 0
            
            # Loading data
            self.progress.emit(0, "Loading data...")
            if self.data_file.endswith('.h5ad'):
                import anndata
                adata = anndata.read_h5ad(self.data_file)
                data = adata.to_df()
                metadata = adata.obs
            else:
                data = pd.read_csv(self.data_file)

                #CHANGE: Reset index so first column is read (Deal with case where user provides row names)
                # data.reset_index()
                # if data.shape[1] > 1:
                #     data = data.iloc[:, 1:]
                metadata = pd.read_csv(self.metadata_file)
            
            total_rows = len(data)
            self.progress.emit(5, f"Data loaded: {total_rows} samples")

            # Feature selection

            #CHANGE: Store list of features being used for dataprocessing

            #Default
            self.features_used = [f for f in data.columns]
            print("FEATURES: ", self.features_used)

            self.progress.emit(10, "Processing features...")
            if self.pasted_features:
                valid_features = [f for f in self.pasted_features if f in data.columns]
                if not valid_features:
                    raise ValueError(f"No specified features exist in the dataset")
                data = data[valid_features]

                #CHANGE: In case of selecting custom features

                self.features_used = valid_features
                self.progress.emit(15, f"Selected {len(valid_features)} features")

            X = data.values
            total_covariates = len(self.covariates)
            
            # Covariate adjustment with real-time progress
            if total_covariates > 0:
                self.progress.emit(20, f"Adjusting for {total_covariates} covariates...")
                rows_per_percent = total_rows / 30  # Allocate 30% for covariate adjustment
                
                for i, covariate in enumerate(self.covariates):
                    if covariate in metadata.columns:
                        start_msg = f"Processing covariate {i+1}/{total_covariates}: {covariate}"
                        self.progress.emit(20 + (i * 30 // total_covariates), start_msg)
                        
                        covariate_values = metadata[covariate].values
                        
                        # Process in chunks for large datasets
                        chunk_size = 1000
                        for chunk_start in range(0, total_rows, chunk_size):
                            chunk_end = min(chunk_start + chunk_size, total_rows)
                            chunk = X[chunk_start:chunk_end]
                            
                            try:
                                # Process numeric covariate
                                cov_chunk = covariate_values[chunk_start:chunk_end].astype(float)
                                cov_chunk = cov_chunk - np.mean(cov_chunk)
                            except (ValueError, TypeError):
                                # Process categorical covariate
                                from sklearn.preprocessing import LabelEncoder
                                le = LabelEncoder()
                                cov_chunk = le.fit_transform(covariate_values[chunk_start:chunk_end])
                                cov_chunk = cov_chunk - np.mean(cov_chunk)
                            
                            # Adjust the chunk
                            X[chunk_start:chunk_end] -= np.outer(cov_chunk, np.ones(X.shape[1]))
                            
                            # Update progress
                            processed_rows += (chunk_end - chunk_start)
                            progress = 20 + int((processed_rows / rows_per_percent))
                            self.progress.emit(min(50, progress), 
                                             f"Adjusted {processed_rows}/{total_rows} samples for {covariate}")

            # Scaling with progress tracking
            self.progress.emit(50, "Scaling data...")
            chunk_size = 1000
            scaled_chunks = []
            scaler = StandardScaler()
            
            # First pass: compute mean and std
            for chunk_start in range(0, total_rows, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_rows)
                chunk = X[chunk_start:chunk_end]
                scaler.partial_fit(chunk)
                progress = 50 + int((chunk_end / total_rows) * 10)
                self.progress.emit(progress, f"Computing statistics: {chunk_end}/{total_rows} samples")

            # Second pass: transform data
            for chunk_start in range(0, total_rows, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total_rows)
                chunk = X[chunk_start:chunk_end]
                scaled_chunks.append(scaler.transform(chunk))
                progress = 60 + int((chunk_end / total_rows) * 10)
                self.progress.emit(progress, f"Scaling: {chunk_end}/{total_rows} samples")

            X_scaled = np.vstack(scaled_chunks)

            print("X SHAPE ", X.shape)
            print("X_SCALED SHAPE: ", X_scaled.shape)
            print("X_SCALED: ", X_scaled)

            # Dimensionality reduction with progress tracking
            self.progress.emit(70, f"Performing {self.algorithm}...")
            
            if self.algorithm == 'PCA':
                pca = PCA(n_components=self.algorithm_params.get('n_components', 2))
                
                # Fit PCA in chunks for large datasets
                for chunk_start in range(0, total_rows, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, total_rows)
                    chunk = X_scaled[chunk_start:chunk_end]
                    if chunk_start == 0:
                        pca.fit(chunk)
                    else:
                        pca.partial_fit(chunk)
                    progress = 70 + int((chunk_end / total_rows) * 15)
                    self.progress.emit(progress, f"Computing PCA: {chunk_end}/{total_rows} samples")

                # Transform data
                X_reduced = np.zeros((total_rows, pca.n_components_))
                for chunk_start in range(0, total_rows, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, total_rows)
                    chunk = X_scaled[chunk_start:chunk_end]
                    X_reduced[chunk_start:chunk_end] = pca.transform(chunk)
                    progress = 85 + int((chunk_end / total_rows) * 15)
                    self.progress.emit(progress, f"Transforming data: {chunk_end}/{total_rows} samples")

                #CHANGE: Added weights for the linear combination that defines a principal component
                variance_info = {
                    'individual': pca.explained_variance_ratio_,
                    'cumulative': np.cumsum(pca.explained_variance_ratio_),
                    'eigenvalues': pca.explained_variance_,
                    'eigenvectors': pca.components_
                }
                
                self.progress.emit(100, "Analysis complete!")
                self.finished.emit((X_reduced, X_scaled, variance_info, self.algorithm, self.features_used))

            elif self.algorithm == 't-SNE':
                # For t-SNE, we'll use a smaller subset for large datasets
                if total_rows > 10000:
                    self.progress.emit(75, "Sampling data for t-SNE (large dataset)...")
                    indices = np.random.choice(total_rows, size=10000, replace=False)
                    X_subset = X_scaled[indices]
                else:
                    X_subset = X_scaled
                
                self.progress.emit(80, "Computing t-SNE...")
                tsne = TSNE(
                    n_components=2,
                    perplexity=self.algorithm_params.get('perplexity', 30),
                    learning_rate=self.algorithm_params.get('learning_rate', 200),
                    n_iter=self.algorithm_params.get('n_iter', 1000),
                    random_state=42
                )
                
                X_reduced = tsne.fit_transform(X_subset)
                
                # If we used a subset, we need to transform the rest
                if total_rows > 10000:
                    self.progress.emit(90, "Transforming remaining samples...")
                    # Use a simple nearest neighbor approach for the rest
                    from sklearn.neighbors import NearestNeighbors
                    nbrs = NearestNeighbors(n_neighbors=1).fit(X_reduced)
                    _, indices = nbrs.kneighbors(X_scaled)
                    X_reduced = X_reduced[indices.flatten()]
                
                self.progress.emit(100, "Analysis complete!")
                self.finished.emit((X_reduced, X_scaled, None, self.algorithm, self.features_used))
                


            elif self.algorithm == 'UMAP':
                # sample for large datasets
                if total_rows > 10000:
                    self.progress.emit(75, "Sampling data for UMAP (large dataset)...")
                    indices = np.random.choice(total_rows, size=10000, replace=False)
                    X_subset = X_scaled[indices]
                else:
                    X_subset = X_scaled
            
                self.progress.emit(80, "Computing UMAP...")
            
                # Defensive defaults + type‐casting
                n_components = self.algorithm_params.get('n_components', 2) or 2
                n_neighbors  = self.algorithm_params.get('n_neighbors', 15)  or 15
                min_dist     = self.algorithm_params.get('min_dist',    0.1) or 0.1
            
                try:
                    n_components = int(n_components)
                    n_neighbors  = int(n_neighbors)
                    min_dist     = float(min_dist)
                except ValueError:
                    raise ValueError("UMAP parameters must be numeric")
                print("UMAP params:", self.algorithm_params)

                try:
                    umap = UMAP(
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        # random_state=42,
                        n_jobs=-1
                    )
                    X_reduced = umap.fit_transform(X_subset)
                    print("hi")
                except Exception:
                    import traceback; traceback.print_exc()
                    raise


                # umap = UMAP(
                #     n_components=n_components,
                #     n_neighbors=n_neighbors,
                #     min_dist=min_dist,
                #     random_state=42,
                #     n_jobs=None
                # )


                
                X_reduced = umap.fit_transform(X_subset)
            
                # if we sampled, transform the rest
                if total_rows > 10000:
                    self.progress.emit(90, "Transforming remaining samples...")
                    from sklearn.neighbors import NearestNeighbors
                    nbrs = NearestNeighbors(n_neighbors=1).fit(X_reduced)
                    _, idx = nbrs.kneighbors(X_scaled)
                    X_reduced = X_reduced[idx.flatten()]
            
                self.progress.emit(100, "Analysis complete!")
                self.finished.emit((X_reduced, X_scaled, None, self.algorithm, self.features_used))

            elif self.algorithm == 'PLS-DA':
                plsregression = PLSRegression(n_components = self.algorithm_params.get('n_components', 2) or 2)
                metadata_column = metadata[self.algorithm_params.get('class_label')].values
                one_hot_encoding_matrix = pd.get_dummies(metadata_column).values

                plsregression.fit(X_scaled, one_hot_encoding_matrix)
                X_reduced = plsregression.x_scores_

                self.progress.emit(100, "Analysis complete!")
                self.finished.emit((X_reduced, X_scaled, None, self.algorithm, self.features_used))


                
                

            

        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    """
    Main application window for the clustering visualization tool.
    
    This class implements the main GUI of the application, including:
    - Header with navigation and branding
    - Multiple pages for data input and visualization
    - Footer with additional information
    - Theme and styling management
    """

    def __init__(self):
        """
        Initialize the main window.
        
        Sets up the window title, initializes the theme, and creates the UI.
        """
        super().__init__()
        self.setWindowTitle('Clustering App')
        self.feature_selection_enabled = False
        self.setup_theme()
        self.setup_ui()

    def setup_theme(self):
        """
        Configure the application's visual theme.
        
        Sets up:
        - Font sizes for different UI elements
        - Color scheme
        - CSS styles for various widgets
        - Application-wide font settings
        """
        # Define standard font sizes
        self.FONT_SIZES = {
            'title': 36,
            'subtitle': 24,
            'button': 16,
            'label': 14,
            'text': 12
        }
        
        # Define standard colors
        self.COLORS = {
            'primary': '#4a90e2',      # Blue
            'secondary': '#4CAF50',    # Green
            'accent': '#e74c3c',       # Red
            'background': '#f0f7ff',   # Light blue
            'text': '#000000',         # Dark gray
            'border': '#b3d4fc'        # Light blue border
        }
        
        # Define standard styles
        self.STYLES = {
            'frame': f"""
                QFrame {{
                    background-color: {self.COLORS['background']};
                    border: 2px solid {self.COLORS['border']};
                    border-radius: 10px;
                    padding: 15px;
                    margin: 10px;
                }}
            """,
            'button': f"""
                QPushButton {{
                    background-color: {self.COLORS['primary']};
                    color: white;
                    border: none;
                    border-radius: 5px;
                    padding: 10px 20px;
                    font-size: {self.FONT_SIZES['button']}px;
                    font-weight: bold;
                }}
                QPushButton:hover {{
                    background-color: {self.COLORS['secondary']};
                }}
            """,
            'label': f"""
                QLabel {{
                    color: {self.COLORS['text']};
                    font-size: {self.FONT_SIZES['label']}px;
                }}
            """,
            'combobox': f"""
                QComboBox {{
                    background-color: white;
                    border: 1px solid {self.COLORS['border']};
                    border-radius: 5px;
                    padding: 5px;
                    min-height: 25px;
                    font-size: {self.FONT_SIZES['text']}px;
                }}
            """
        }
        
        # Setup fonts
        font_id = QFontDatabase.addApplicationFont("path/to/Roboto-Regular.ttf")
        if font_id != -1:
            font_family = QFontDatabase.applicationFontFamilies(font_id)[0]
            self.app_font = QFont(font_family)
        else:
            self.app_font = QFont("Arial")
        
        self.app_font.setPointSize(self.FONT_SIZES['text'])
        QApplication.setFont(self.app_font)

    def setup_ui(self):
        """
        Create and configure the main user interface.
        
        Sets up:
        - Window size and maximization
        - Font configurations
        - Central widget and main layout
        - Header
        - Content widget for different pages
        - Initial page setup
        """
        # Set minimum window size
        self.setMinimumSize(1200, 800)
        
        # Allow window to be resized
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Set window flags to allow proper resizing
        self.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
        
        self.title_font = QFont()
        self.title_font.setPointSize(self.FONT_SIZES['title'])
        self.title_font.setBold(True)
        self.button_font = QFont()
        self.button_font.setPointSize(self.FONT_SIZES['button'])
        self.label_font = QFont()
        self.label_font.setPointSize(self.FONT_SIZES['label'])

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        self.create_header()

        self.content_widget = QStackedWidget()
        self.layout.addWidget(self.content_widget)


        #CHANGE: Initializing the list of download drop down widgets for export tab
        self.download_combo_list = []

        #CHANGE: Initializing the list of plots that are displayed on the left hand side
        self.plot_list = []

        #CHANGE: Convert from self.web_view1 and self.web_view2 to webview_list[0] and webview_list[1]
        self.webview_list = []

        self.setup_page1()
        QTimer.singleShot(0, self.deferred_init)

    def create_header(self):
        """
        Create the application header.
        
        The header includes:
        - Animated GIF logo
        - Navigation buttons (Home and Tutorial)
        - Styling and layout configuration
        
        Returns:
            QFrame: The configured header frame
        """
        header = QFrame(self)
        header.setFixedHeight(150)  # Set fixed height for header
        header.setStyleSheet("""
            QFrame {
                background-color: white;
                border-bottom: 2px solid #ddd;
            }
            QPushButton {
                background-color: #e0e0e0;
                border-radius: 15px;
                padding: 10px 20px;
                font-size: 16px;
                font-weight: bold;
                min-width: 120px;
                min-height: 45px;
                margin: 5px;
            }
            QPushButton:hover {
                background-color: #d0d0d0;
            }
        """)

        header_layout = QGridLayout(header)
        header_layout.setContentsMargins(20, 10, 20, 10)  # Reduced vertical margins

        # Left side - GIF
        gif_label = QLabel()
        
        gif_path = os.path.join(os.path.dirname(__file__), "ClustOmeGIF.gif")
        movie = QMovie(gif_path)
        if movie.isValid():
            # Get original size of the GIF
            movie.jumpToFrame(0)  # Jump to first frame to get size
            original_size = movie.currentImage().size()
            # Calculate new width while maintaining aspect ratio and fitting height
            new_height = 200  # Increased from 130 to 140 to use more header space
            new_width = int(original_size.width() * (new_height / original_size.height()))  # Increased from 200 to 400 for much wider GIF
            
            movie.setScaledSize(QSize(new_width, new_height))
            gif_label.setMovie(movie)
            movie.start()
            gif_label.setAlignment(Qt.AlignCenter)
        else:
            QMessageBox.warning(
                self,
                "Warning",
                f"Could not load GIF file at {gif_path}"
            )
        header_layout.addWidget(gif_label, 0, 1)

        # Right side - buttons

        #right_container_widget = QWidget()
        right_container = QHBoxLayout()
        home_btn = QPushButton("Home")
        home_btn.setFixedSize(120, 45)
        tutorial_btn = QPushButton("Tutorial")
        tutorial_btn.setFixedSize(120, 45)
        right_container.addWidget(home_btn)
        right_container.addWidget(tutorial_btn)

        # Add right container to header layout
        header_layout.addLayout(right_container, 0, 2)

        # Connect button clicks to their respective functions
        tutorial_btn.clicked.connect(self.open_tutorial)
        home_btn.clicked.connect(self.go_to_home)

        image_label = QLabel()
        pixmap_of_logo = QPixmap('head.jpg')

        scaled_max_size = QSize(130, image_label.height())

        pixmap_of_logo_scaled = pixmap_of_logo.scaled(scaled_max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        #scaled_pixmap_of_logo = pixmap_of_logo.scaled(image_label.width(), image_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        # image_label.setScaledContents(True)
        image_label.setPixmap(pixmap_of_logo_scaled)

        header_layout.addWidget(image_label, 0, 0)
        
        header_layout.setColumnStretch(0, 1)
        header_layout.setColumnStretch(1, 2)
        header_layout.setColumnStretch(2, 2)

        self.layout.addWidget(header)

    def go_to_home(self):
        self.content_widget.setCurrentIndex(0)

    def open_github(self):
        QDesktopServices.openUrl(QUrl("https://github.com/yourusername/your-repo"))

    def open_tutorial(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile("path/to/your/tutorial.pdf"))

    def go_back(self):
        current_index = self.content_widget.currentIndex()
        if current_index > 0:
            self.content_widget.setCurrentIndex(current_index - 1)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def setup_image_boxes(self):
        image_container = QHBoxLayout()
        
        # Style for all three boxes
        box_style = """
        QFrame {
            background-color: #4a90e2;
            border: 1px solid #357abd;
            border-radius: 1px;
            margin: 10px;
            min-height: 180px;
            min-width: 250px;
        }
        """
        
        # Create three boxes with logos
        for i in range(3):
            box = QFrame()
            box.setStyleSheet(box_style)
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            
            # Create a QLabel to hold the logo
            logo_label = QLabel(box)
            logo_label.setAlignment(Qt.AlignCenter)
            
            # Load and set the logo image
            logo_pixmap = QPixmap(f"logo{i+1}.png")
            logo_label.setPixmap(logo_pixmap.scaled(500, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            
            # Add the logo label to the box layout
            box_layout = QVBoxLayout(box)
            box_layout.addWidget(logo_label)
            
            image_container.addWidget(box)
            
            # Add spacing between boxes
            if i < 2:
                image_container.addSpacing(20)
        
        # Add margins to the container
        # image_container.setContentsMargins(50, 20, 50, 20)
        return image_container

    def create_footer(self):
        """
        Create the application footer.
        
        The footer includes:
        - Footer images/logos
        - Styling and layout configuration
        
        Returns:
            QFrame: The configured footer frame
        """
        footer = QFrame()
        footer.setStyleSheet("""
        QFrame {
            background-color: white;
            min-height: 180px;
            max-height: 180px;
        }
        QLabel {
            color: #2c3e50;
        }
        """)

        footer_layout = QHBoxLayout(footer)
        footer_layout.setSpacing(28)
        footer_layout.setContentsMargins(14, 7, 14, 7)

        # Footer images
        images_layout = QHBoxLayout()
        for i in range(3):
            logo_label = QLabel()
            pixmap = QPixmap(f"footer{i+1}.png")
            logo_label.setPixmap(pixmap.scaled(280, 112, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            logo_label.setAlignment(Qt.AlignCenter)
            images_layout.addWidget(logo_label)

        footer_layout.addLayout(images_layout, 1)

        return footer
    
    def setup_page1(self):
        """
        Create and configure the first page of the application.
        
        This page includes:
        - Welcome message
        - Feature overview
        - Navigation button
        - Placeholder image
        - Scrollable content area
        """
        # Create main page widget and scroll area
        page1 = QWidget()
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(page1)
        
        # Setup main layout with consistent spacing
        layout = QVBoxLayout(page1)
        self.setup_layout_spacing(layout)

        # Content frame with consistent styling and bold border
        content_frame = QFrame()
        content_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 3px solid #4a90e2;
                border-radius: 15px;
                padding: 10px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
                qproperty-alignment: AlignCenter;
            }
        """)
        content_layout = QVBoxLayout(content_frame)
        content_layout.setSpacing(20)
        
        # Welcome text with center alignment and bold
        welcome_text = QLabel(
            "Welcome to our clustering visualization tool!\n\n"
            "This application is designed to help researchers and data scientists "
            "visualize and analyze high-dimensional biological data through various "
            "clustering methods. Our tool supports multiple file formats including CSV, "
            "Excel, and AnnData, making it versatile for different data types.\n\n"
            "Key Features:\n"
            "• Interactive data visualization\n"
            "• Multiple clustering algorithms\n"
            "• Covariate adjustment\n"
            "• Feature selection\n"
            "• Customizable plot options\n\n"
            "Get started by clicking the 'NEXT' button below to begin your analysis journey."
        )
        welcome_text.setWordWrap(True)
        welcome_text.setFont(QFont(self.app_font.family(), self.FONT_SIZES['text'], QFont.Bold))
        content_layout.addWidget(welcome_text)
        
        layout.addWidget(content_frame)

        # Next button with consistent styling
        next_button = self.create_styled_button("NEXT", 'button')
        next_button.clicked.connect(self.go_to_page2)
        next_button.setFixedSize(500, 100)
        layout.addWidget(next_button, alignment=Qt.AlignCenter)

        # Add placeholder image at the bottom
        placeholder_frame = QFrame()
        placeholder_layout = QHBoxLayout(placeholder_frame)
        placeholder_label = QLabel()
        placeholder_pixmap = QPixmap("placeholder.png")  # Replace with your placeholder image
        placeholder_label.setPixmap(placeholder_pixmap.scaled(800, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        placeholder_label.setAlignment(Qt.AlignCenter)
        placeholder_layout.addWidget(placeholder_label)
        layout.addWidget(placeholder_frame)

        self.content_widget.addWidget(scroll_area)

    def deferred_init(self):
        self.setup_page2()
        self.setup_page3()
        self.setup_page4()

    def setup_page2(self):
        """
        Create and configure the second page of the application.
        
        This page includes:
        - File format selection
        - Data file upload
        - Metadata file upload
        - File preview tables
        - Navigation controls
        """
        page2 = QWidget()
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(page2)

        main_layout = QVBoxLayout(page2)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # File format selection section
        format_frame = QFrame()
        format_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;  /* Light blue background */
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QRadioButton {
                color: #2c3e50;
                padding: 5px;
            }
            QRadioButton::indicator {
                width: 18px;
                height: 18px;
            }
        """)
        format_layout = QVBoxLayout(format_frame)
        
        format_label = QLabel("Select file format:")
        format_label.setFont(self.label_font)
        format_layout.addWidget(format_label)

        radio_layout = QHBoxLayout()
        self.format_group = QButtonGroup()
        formats = ["CSV", "XLSX", "AnnData"]
        for i, fmt in enumerate(formats):
            radio = QRadioButton(fmt)
            radio.setFont(self.label_font)
            self.format_group.addButton(radio, i)
            radio_layout.addWidget(radio)
        
        self.format_group.buttonClicked.connect(self.update_file_selection)
        
        format_layout.addLayout(radio_layout)
        main_layout.addWidget(format_frame)

        # Horizontal layout for data and metadata sections
        file_selection_layout = QHBoxLayout()

        # Data File Section
        data_frame = QFrame()
        data_frame.setStyleSheet("""
            QFrame {
                background-color: #f0fff0;  /* Light green background */
                border: 2px solid #b3fcb3;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        data_layout = QVBoxLayout(data_frame)
        


        self.data_button = QPushButton("Data Upload")
        self.data_button.setFont(self.button_font)
        self.data_button.clicked.connect(lambda: self.select_file('data'))
        self.data_button.setFixedSize(300, 60)
        data_layout.addWidget(self.data_button, alignment=Qt.AlignCenter)
        
        self.data_file_label = QLabel("No file selected")
        self.data_file_label.setFont(self.label_font)
        self.data_file_label.setAlignment(Qt.AlignCenter)
        data_layout.addWidget(self.data_file_label)

        self.data_preview = QWidget()
        self.data_preview.setLayout(QVBoxLayout())
        self.data_preview.setMinimumHeight(400)
        data_layout.addWidget(self.data_preview)

        # Metadata File Section
        metadata_frame = QFrame()
        metadata_frame.setStyleSheet("""
            QFrame {
                background-color: #fff0f0;  /* Light red background */
                border: 2px solid #fcb3b3;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        metadata_layout = QVBoxLayout(metadata_frame)
        

        self.metadata_button = QPushButton("Metadata Upload")
        self.metadata_button.setFont(self.button_font)
        self.metadata_button.clicked.connect(lambda: self.select_file('metadata'))
        self.metadata_button.setFixedSize(300, 60)
        metadata_layout.addWidget(self.metadata_button, alignment=Qt.AlignCenter)
        
        self.metadata_file_label = QLabel("No file selected")
        self.metadata_file_label.setFont(self.label_font)
        self.metadata_file_label.setAlignment(Qt.AlignCenter)
        metadata_layout.addWidget(self.metadata_file_label)

        self.metadata_preview = QWidget()
        self.metadata_preview.setLayout(QVBoxLayout())
        self.metadata_preview.setMinimumHeight(400)
        metadata_layout.addWidget(self.metadata_preview)


        #CHANGE: Feature Metadata File Selection (e.g. Gene Sets)
        
        # Feature Metadata File Section
        feature_metadata_frame = QFrame()
        feature_metadata_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f6ff;  /* Light blue background */
                border: 2px solid #b3b5fc;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QPushButton {
                background-color: #3c86e7;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2a9cd1;
            }
        """)
        feature_metadata_layout = QVBoxLayout(feature_metadata_frame)
        


        self.feature_metadata_button = QPushButton("Feature Metadata Upload (Optional)")
        self.feature_metadata_button.setFont(self.button_font)
        self.feature_metadata_button.clicked.connect(lambda: self.select_file('feature_metadata'))
        self.feature_metadata_button.setFixedSize(300, 60)
        feature_metadata_layout.addWidget(self.feature_metadata_button, alignment=Qt.AlignCenter)
        
        self.feature_metadata_file_label = QLabel("No file selected")
        self.feature_metadata_file_label.setFont(self.label_font)
        self.feature_metadata_file_label.setAlignment(Qt.AlignCenter)
        feature_metadata_layout.addWidget(self.feature_metadata_file_label)

        self.feature_metadata_preview = QWidget()
        self.feature_metadata_preview.setLayout(QVBoxLayout())
        self.feature_metadata_preview.setMinimumHeight(400)
        feature_metadata_layout.addWidget(self.feature_metadata_preview)





        # Add the frames to the file selection layout
        file_selection_layout.addWidget(data_frame)
        file_selection_layout.addWidget(metadata_frame)
        file_selection_layout.addWidget(feature_metadata_frame)

        # Add file selection layout to main layout
        main_layout.addLayout(file_selection_layout)

        # Add Next button at the bottom
        next_button = QPushButton("Next")
        next_button.setFont(self.button_font)
        next_button.clicked.connect(self.go_to_page3)
        next_button.setFixedSize(200, 50)
        next_button.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        main_layout.addWidget(next_button, alignment=Qt.AlignCenter)

        # Add footer
        main_layout.addStretch()
        main_layout.addWidget(self.create_footer())

        # Set CSV as default selected format
        self.format_group.button(0).setChecked(True)
        self.update_file_selection()

        self.content_widget.addWidget(scroll_area)  # Add scroll_area instead of page2
    
    def update_algorithm_options(self, algorithm):
        for i in reversed(range(self.algorithm_options_layout.count())):
            self.algorithm_options_layout.itemAt(i).widget().setParent(None)

        if algorithm == "PCA":
            self.add_pca_options()
        elif algorithm == "t-SNE":
            self.add_tsne_options()
        elif algorithm == "UMAP":
            self.add_umap_options()

    def add_pca_options(self):
        self.n_components = QSpinBox()
        self.n_components.setRange(2, 50)
        self.n_components.setValue(2)
        self.add_option("Number of components:", self.n_components)

    def add_tsne_options(self):
        self.perplexity = QDoubleSpinBox()
        self.perplexity.setRange(5, 50)
        self.perplexity.setValue(30)
        self.add_option("Perplexity:", self.perplexity)

        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setRange(10, 1000)
        self.learning_rate.setValue(200)
        self.add_option("Learning rate:", self.learning_rate)

    def add_umap_options(self):
        self.umap_number_of_neighbors = QSpinBox()
        self.umap_number_of_neighbors.setRange(2, 100)
        self.umap_number_of_neighbors.setValue(15)
        self.add_option("Number of neighbors:", self.umap_number_of_neighbors)

        self.umap_minimum_distance = QDoubleSpinBox()
        self.umap_minimum_distance.setRange(0.0, 1.0)
        self.umap_minimum_distance.setSingleStep(0.01)
        self.umap_minimum_distance.setValue(0.1)
        self.add_option("Minimum distance:", self.umap_minimum_distance)

    def add_option(self, label_text, widget):
        option_layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setFont(QFont(self.label_font.family(), 10))
        option_layout.addWidget(label)
        option_layout.addWidget(widget)
        self.algorithm_options_layout.addLayout(option_layout)

    def setup_page3(self):
        """
        Create and configure the third page of the application.
        
        This page includes:
        - Covariate selection
        - Feature selection
        - Algorithm selection
        - Parameter configuration
        - Navigation controls
        """
        self.page3 = QWidget()
        layout = QVBoxLayout(self.page3)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # Add back button at the top
        back_button = QPushButton("← Back")
        back_button.setFont(QFont(self.label_font.family(), 10))
        back_button.clicked.connect(lambda: self.content_widget.setCurrentIndex(1))  # Go to page 2
        back_button.setFixedSize(120, 35)
        back_button.setStyleSheet("""
            QPushButton {
                background-color: #f0f0f0;
                color: #2c3e50;
                border: 2px solid #e0e0e0;
                border-radius: 5px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """)
        layout.addWidget(back_button, alignment=Qt.AlignLeft)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.page3)

        # Create two-column layout for top section
        top_section = QHBoxLayout()
        
        # Left half - Covariate Selection with shading
        covariate_frame = QFrame()
        covariate_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;  /* Light blue background */
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QCheckBox {
                color: #000000;
                padding: 5px;
            }
        """)
        covariate_layout = QVBoxLayout(covariate_frame)
        
        covariate_title = QLabel("Covariate Selection")
        smaller_title_font = QFont(self.title_font)
        smaller_title_font.setPointSize(20)  # Reduced from 36 to 20
        covariate_title.setFont(smaller_title_font)
        covariate_title.setAlignment(Qt.AlignCenter)
        covariate_layout.addWidget(covariate_title)
        
        self.checkbox_widget = QWidget()
        self.checkbox_layout = QVBoxLayout(self.checkbox_widget)
        checkbox_scroll = QScrollArea()
        checkbox_scroll.setWidgetResizable(True)
        checkbox_scroll.setWidget(self.checkbox_widget)
        covariate_layout.addWidget(checkbox_scroll)
        
        # Right half - Feature Selection with shading
        feature_frame = QFrame()
        feature_frame.setStyleSheet("""
            QFrame {
                background-color: #fff0f0;  /* Light red background */
                border: 2px solid #fcb3b3;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QCheckBox {
                color: #2c3e50;
                padding: 5px;
            }
            QTextEdit {
                background-color: white;
                color: #2c3e50;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 5px;
            }
        """)
        feature_layout = QVBoxLayout(feature_frame)
        
        feature_title = QLabel("Feature Selection")
        feature_title.setFont(smaller_title_font)  # Using same smaller font
        feature_title.setAlignment(Qt.AlignCenter)
        feature_layout.addWidget(feature_title)
        
        self.feature_checkbox = QCheckBox("Enable Feature Selection")
        self.feature_checkbox.setFont(self.label_font)
        self.feature_checkbox.stateChanged.connect(self.toggle_feature_selection)
        feature_layout.addWidget(self.feature_checkbox)
        
        self.feature_text_box = QTextEdit()
        self.feature_text_box.setPlaceholderText("Paste selected features here...")
        self.feature_text_box.setEnabled(False)
        feature_layout.addWidget(self.feature_text_box)
        
        # Add frames to top layout
        top_section.addWidget(covariate_frame)
        top_section.addWidget(feature_frame)
        layout.addLayout(top_section)
        
        # Clustering Algorithm Selection with shading
        algorithm_frame = QFrame()
        algorithm_frame.setStyleSheet("""
            QFrame {
                background-color: #f0fff0;  /* Light green background */
                border: 2px solid #b3fcb3;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: white;
                color: #2c3e50;
                border: 3px solid #ffffff;
                border-radius: 5px;
                padding: 5px;
                min-height: 30px;
            }
        """)
        algorithm_layout = QVBoxLayout(algorithm_frame)
        
        algorithm_title = QLabel("Clustering Algorithm Selection")
        algorithm_title.setFont(smaller_title_font)
        algorithm_title.setAlignment(Qt.AlignCenter)
        algorithm_layout.addWidget(algorithm_title)
        
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItem("Select Algorithm")  # Add a default "Select Algorithm" option
        self.algorithm_combo.addItems(["PCA", "PLS-DA", "t-SNE", "UMAP"])
        self.algorithm_combo.setCurrentText("Select Algorithm")  # Set it as the default selection
        self.algorithm_combo.setFont(self.label_font)
        algorithm_layout.addWidget(self.algorithm_combo)
        layout.addWidget(algorithm_frame)

        # Create a frame for algorithm parameters
        self.algorithm_params_frame = QFrame()
        self.algorithm_params_frame.setStyleSheet("""
            QFrame {
                background-color: #f0fff0;
                border: 2px solid #b3fcb3;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #000000;
            }
            QSpinBox, QDoubleSpinBox {
                background-color: white;
                color: #2c3e50;
                border: 1px solid #ffffff;
                border-radius: 5px;
                padding: 5px;
                min-width: 100px;
            }
        """)
        self.algorithm_params_layout = QVBoxLayout(self.algorithm_params_frame)
        
        # Add a title for the parameters section
        params_title = QLabel("Algorithm Parameters")
        params_title.setFont(QFont(self.label_font.family(), 14))
        params_title.setAlignment(Qt.AlignCenter)
        self.algorithm_params_layout.addWidget(params_title)
        
        layout.addWidget(self.algorithm_params_frame)
        
        # Connect the algorithm selection to parameter updates
        self.algorithm_combo.currentTextChanged.connect(self.update_algorithm_parameters)
        
        # Next Button
        next_button = QPushButton("Next")
        next_button.setFont(self.button_font)
        next_button.clicked.connect(self.go_to_page4)
        next_button.setFixedSize(500, 100)
        next_button.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        layout.addWidget(next_button, alignment=Qt.AlignCenter)
        
        layout.addStretch()
        layout.addWidget(self.create_footer())
        
        self.content_widget.addWidget(scroll_area) 
        # at end of setup_page3(), right after connecting the signal:
        self.algorithm_combo.currentTextChanged.connect(self.update_algorithm_parameters)
        self.update_algorithm_parameters(self.algorithm_combo.currentText())




    def toggle_feature_selection(self, state):
            self.feature_selection_enabled = state == Qt.Checked
            self.feature_text_box.setEnabled(self.feature_selection_enabled)
            if not self.feature_selection_enabled:
                self.feature_text_box.clear()

    def setup_page4(self):
        """
        Create and configure the fourth page of the application.
        
        This page includes:
        - Visualization plot
        - Plot customization controls
        - Coloring options
        - Confidence interval settings
        - Export options
        """
        page4 = QWidget()
        layout = QVBoxLayout(page4)
        layout.setContentsMargins(20, 20, 20, 0)
        layout.setSpacing(10)

        # Add back button at the top
        back_button = QPushButton("← Back")
        back_button.setFont(QFont(self.label_font.family(), 10))
        back_button.clicked.connect(lambda: self.content_widget.setCurrentIndex(2))
        back_button.setFixedSize(120, 35)
        back_button.setStyleSheet("""
            QPushButton {
                background-color: #f0f0f0;
                color: #2c3e50;
                border: 2px solid #e0e0e0;
                border-radius: 5px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """)
        layout.addWidget(back_button, alignment=Qt.AlignLeft)

        #Create tab widget on left side to choose between dataset, loading plot, and biplot
        tab_widget_left = QTabWidget()
        tab_widget_left.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                background-color: #f0f7ff;
                margin: 10px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #b3d4fc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 12px;
                min-width: 100px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #f0f7ff;
                border-bottom: none;
            }
            QTabBar::tab:hover {
                background-color: #d0d0d0;
            }
        """)


        # Create main horizontal layout to split plot and controls
        main_layout = QHBoxLayout()
        layout.addLayout(main_layout)

        # Left side - Plot frame with scroll area
        plot_container = QScrollArea()
        plot_container.setWidgetResizable(True)
        plot_container.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        plot_container.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        plot_frame = QFrame()
        plot_frame.setStyleSheet("""
            QFrame {
                background-color: rgba(255,255,255,0.97);
                border: 1px solid #b3d4fc;
                border-radius: 12px;
                padding:10px;
                margin: 10px;
            }
            QLabel {
                color: #1a1a1a;
                font-weight: bold;
                font-size: 16px;
                background-color: transparent;
            }
        """)
        plot_frame_layout = QVBoxLayout(plot_frame)
        plot_frame_layout.setContentsMargins(10, 10, 10, 10)
        
        self.web_view = QWebEngineView()
        self.web_view.setMinimumSize(800, 700)
        self.web_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


        #CHANGE: ADD WIDGETS FOR VISUALIZING OTHER PLOTS
        self.web_view2 = QWebEngineView()
        self.web_view2.setMinimumSize(800, 700)
        self.web_view2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.web_view3 = QWebEngineView()
        self.web_view3.setMinimumSize(800, 700)
        self.web_view3.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        #CHANGE: ADD fourth plot for subplot visualization (PC1 v.s. PC2, PC2 v.s. PC3, etc)

        self.web_view4 = QWebEngineView()
        self.web_view4.setMinimumSize(800, 700)
        self.web_view4.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        #CHANGE: ADD TABS TO SWITCH BETWEEN PLOTS
        #CHANGE2: Changed name from Data Plot, Loading Plot, Biplot to Plot 1, Plot 2, Plot 3
        tab_widget_left.addTab(self.web_view, "Plot 1")
        tab_widget_left.addTab(self.web_view2, "Plot 2")
        tab_widget_left.addTab(self.web_view3, "Plot 3")
        tab_widget_left.addTab(self.web_view4, "Plot 4")

        #tab_widget.addTab(scroll, "Settings")


        #CHANGE: Use the signal that identifies when tab is changed to change plot visualization settings
        tab_widget_left.currentChanged.connect(self.change_plot_customization_tab)


        #CHANGE: Make accessable to object so it can be accessed by right hand side customization
        self.tab_widget_left = tab_widget_left


        #plot_frame_layout.addWidget(self.web_view)
        plot_frame_layout.addWidget(tab_widget_left)

        
        plot_container.setWidget(plot_frame)
        main_layout.addWidget(plot_container, stretch=2)

        # Right side - Tabbed controls
        tab_widget = QTabWidget()
        tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                background-color: #f0f7ff;
                margin: 10px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #b3d4fc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 12px;
                min-width: 100px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #f0f7ff;
                border-bottom: none;
            }
            QTabBar::tab:hover {
                background-color: #d0d0d0;
            }
        """)

        # Create tabs for different control groups
        self.create_plot_customization_tab(tab_widget, 1)
        self.create_coloring_tab(tab_widget)
        self.create_confidence_interval_tab(tab_widget)
        self.create_export_tab(tab_widget, 0)


        tab_widget2 = QTabWidget()
        tab_widget2.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                background-color: #f0f7ff;
                margin: 10px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #b3d4fc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 12px;
                min-width: 100px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #f0f7ff;
                border-bottom: none;
            }
            QTabBar::tab:hover {
                background-color: #d0d0d0;
            }
        """)

        tab_widget3 = QTabWidget()
        tab_widget3.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                background-color: #f0f7ff;
                margin: 10px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #b3d4fc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 12px;
                min-width: 100px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #f0f7ff;
                border-bottom: none;
            }
            QTabBar::tab:hover {
                background-color: #d0d0d0;
            }
        """)
        
        tab_widget4 = QTabWidget()
        tab_widget4.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                background-color: #f0f7ff;
                margin: 10px;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                border: 1px solid #b3d4fc;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 12px;
                min-width: 100px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #f0f7ff;
                border-bottom: none;
            }
            QTabBar::tab:hover {
                background-color: #d0d0d0;
            }
        """)

        self.create_export_tab(tab_widget2, 1)
        self.create_plot_customization_tab(tab_widget2, 2)
        
        # self.create_loading_plot_customization_tab(tab_widget2)
        # self.create_loading_export_tab(tab_widget2)

        self.create_export_tab(tab_widget3, 2)
        self.create_plot_customization_tab(tab_widget3, 3)

        self.create_export_tab(tab_widget4, 3)
        self.create_plot_customization_tab(tab_widget4, 4)







        #CHANGE: Create a widget stack that can be switched everytime left plot tab is switched

        self.right_tabwidget_stack = QStackedWidget()
        self.right_tabwidget_stack.addWidget(tab_widget)
        self.right_tabwidget_stack.addWidget(tab_widget2)
        self.right_tabwidget_stack.addWidget(tab_widget3)
        self.right_tabwidget_stack.addWidget(tab_widget4)

        main_layout.addWidget(self.right_tabwidget_stack, stretch=1)

        # Add footer
        footer = self.create_footer()
        footer.setContentsMargins(0, 10, 0, 0)
        layout.addWidget(footer)

        self.content_widget.addWidget(page4)
    
    # def setup_page5(self):



    

    def create_plot_customization_tab(self, tab_widget, plotNumber):
        # build the raw content widget
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(10,10,10,10)
        content_layout.setSpacing(10)
        self.setup_plot_customization_controls(content_layout, plotNumber)
        self.setup_axis_controls(content_layout, plotNumber)
        content_layout.addStretch()

        # now wrap in a scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        tab_widget.addTab(scroll, "Settings")

    def create_loading_plot_customization_tab(self, tab_widget):
        # build the raw content widget
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(10,10,10,10)
        content_layout.setSpacing(10)
        self.setup_loading_plot_customization_controls(content_layout)
        self.setup_axis_controls(content_layout)
        content_layout.addStretch()

        # now wrap in a scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        tab_widget.addTab(scroll, "Settings")   

    #def setup_loading_plot_customization_controls(self, content_layout):



    def create_coloring_tab(self, tab_widget):
        coloring_tab = QWidget()
        layout = QVBoxLayout(coloring_tab)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Move coloring controls here
        self.setup_palette_selection(layout)
        self.setup_coloring_controls(layout)
        
        layout.addStretch()
        tab_widget.addTab(coloring_tab, "Coloring")

    def create_confidence_interval_tab(self, tab_widget):
        ci_tab = QWidget()
        layout = QVBoxLayout(ci_tab)
        layout.setContentsMargins(15, 15, 15, 15)

        # Move confidence interval controls here
        self.setup_confidence_interval_controls(layout)
        
        layout.addStretch()
        tab_widget.addTab(ci_tab, "Advanced")

    def create_export_tab(self, tab_widget, plotNumber):
        export_tab = QWidget()
        layout = QVBoxLayout(export_tab)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Move download controls here
        self.setup_download_button(layout, plotNumber)
        
        layout.addStretch()
        tab_widget.addTab(export_tab, "Export")
    
    def create_plot2_coloring_tab(self, tab_widget):
        coloring_tab = QWidget()
        layout = QVBoxLayout(coloring_tab)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Move coloring controls here
        #self.setup_palette_selection(layout)
        self.setup_coloring_controls(layout)
        
        layout.addStretch()
        tab_widget.addTab(coloring_tab, "Coloring")

    
    def create_loading_export_tab(self, tab_widget):
        export_tab = QWidget()
        layout = QVBoxLayout(export_tab)
        layout.setContentsMargins(15, 15, 15, 15)

        self.setup_download_button(layout)

        layout.addStretch()
        tab_widget.addTab(export_tab, "Export")


    def setup_palette_selection(self, parent_layout):
        palette_layout = QHBoxLayout()
        
        palette_label = QLabel("Color Palette:")
        palette_label.setFont(QFont(self.label_font.family(), 10))
        palette_layout.addWidget(palette_label)

        self.palette_combo = QComboBox()
        self.palette_combo.addItem("Select Palette")  # Default option
        self.palette_combo.addItems([
            "Default", "Set1", "Set2", "Set3",
            "Pastel1", "Pastel2", "Paired", "Dark2",
            "Viridis", "Plasma", "Rainbow", "Spectral"
        ])
        self.palette_combo.setCurrentText("Select Palette")  # Ensure it's selected
        self.palette_combo.setFont(QFont(self.label_font.family(), 10))
        self.palette_combo.currentTextChanged.connect(self.update_plot_colors)
        self.palette_combo.setFixedWidth(200)
        palette_layout.addWidget(self.palette_combo)
        palette_layout.addStretch()
        
        parent_layout.addLayout(palette_layout)

    def setup_axis_controls(self, parent_layout, plotNumber):
        # X-axis ticks control
        xticks_layout = QVBoxLayout()
        xlabel_container = QWidget()
        xlabel_layout = QHBoxLayout(xlabel_container)
        xlabel_layout.setContentsMargins(0, 0, 0, 0)
        xlabel_layout.setSpacing(10)
        
        xticks_label = QLabel("X-axis Ticks:")
        xticks_label.setFont(QFont(self.label_font.family(), 10))
        xlabel_layout.addWidget(xticks_label)
        

        setattr(self, f"xticks_value_label_{plotNumber}", QLabel("5"))
        getattr(self, f"xticks_value_label_{plotNumber}").setFont(QFont(self.label_font.family(), 10))
        #self.xticks_value_label = QLabel("5")
        #self.xticks_value_label.setFont(QFont(self.label_font.family(), 10))
        xlabel_layout.addWidget(getattr(self, f"xticks_value_label_{plotNumber}"))
        xlabel_layout.addStretch()
        
        xticks_layout.addWidget(xlabel_container)

        setattr(self, f"xticks_slider_{plotNumber}", QSlider(Qt.Horizontal))

        xticks_slider_obj = getattr(self, f"xticks_slider_{plotNumber}")

        xticks_slider_obj.setMinimum(2)
        xticks_slider_obj.setMaximum(20)
        xticks_slider_obj.setValue(5)
        xticks_slider_obj.setTickPosition(QSlider.TicksBelow)
        xticks_slider_obj.setTickInterval(1)
        xticks_slider_obj.valueChanged.connect(lambda: update_plot_ticks(plotNumber))

        xticks_layout.addWidget(xticks_slider_obj)


        
        # self.xticks_slider = QSlider(Qt.Horizontal)
        # self.xticks_slider.setMinimum(2)
        # self.xticks_slider.setMaximum(20)
        # self.xticks_slider.setValue(5)
        # self.xticks_slider.setTickPosition(QSlider.TicksBelow)
        # self.xticks_slider.setTickInterval(1)
        # self.xticks_slider.valueChanged.connect(self.update_plot_ticks)
        # xticks_layout.addWidget(self.xticks_slider)
        
        parent_layout.addLayout(xticks_layout)

        # Y-axis ticks control


        yticks_layout = QVBoxLayout()
        ylabel_container = QWidget()
        ylabel_layout = QHBoxLayout(ylabel_container)
        ylabel_layout.setContentsMargins(0, 0, 0, 0)
        ylabel_layout.setSpacing(10)
        
        yticks_label = QLabel("Y-axis Ticks:")
        yticks_label.setFont(QFont(self.label_font.family(), 10))
        ylabel_layout.addWidget(yticks_label)
        

        setattr(self, f"yticks_value_label_{plotNumber}", QLabel("5"))

        getattr(self, f"yticks_value_label_{plotNumber}").setFont(QFont(self.label_font.family(), 10))

        # self.yticks_value_label = QLabel("5")
        # self.yticks_value_label.setFont(QFont(self.label_font.family(), 10))
        
        #ylabel_layout.addWidget(self.yticks_value_label)

        ylabel_layout.addWidget(getattr(self, f"yticks_value_label_{plotNumber}"))
        ylabel_layout.addStretch()
        
        yticks_layout.addWidget(ylabel_container)


        setattr(self, f"yticks_slider_{plotNumber}", QSlider(Qt.Horizontal))

        yticks_slider_obj = getattr(self, f"yticks_slider_{plotNumber}")
        
        #self.yticks_slider = QSlider(Qt.Horizontal)

        yticks_slider_obj.setMinimum(2)
        yticks_slider_obj.setMaximum(20)
        yticks_slider_obj.setValue(5)
        yticks_slider_obj.setTickPosition(QSlider.TicksBelow)
        yticks_slider_obj.setTickInterval(1)
        yticks_slider_obj.valueChanged.connect(lambda: self.update_plot_ticks(plotNumber))

        yticks_layout.addWidget(getattr(self, f"yticks_slider_{plotNumber}"))

        # self.yticks_slider.setMinimum(2)
        # self.yticks_slider.setMaximum(20)
        # self.yticks_slider.setValue(5)
        # self.yticks_slider.setTickPosition(QSlider.TicksBelow)
        # self.yticks_slider.setTickInterval(1)
        # self.yticks_slider.valueChanged.connect(self.update_plot_ticks)
        # yticks_layout.addWidget(self.yticks_slider)
        
        parent_layout.addLayout(yticks_layout)

    def setup_coloring_controls(self, parent_layout):
        coloring_frame = QFrame()
        coloring_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
            QRadioButton {
                color: #2c3e50;
                padding: 5px;
            }
            QComboBox {
                background-color: white;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 5px;
                min-width: 150px;
            }
        """)
        coloring_layout = QVBoxLayout(coloring_frame)
        
        # Title
        coloring_label = QLabel("Coloring Mode:")
        coloring_label.setFont(QFont(self.label_font.family(), 10))
        coloring_layout.addWidget(coloring_label)

        # Radio buttons for coloring options
        self.coloring_group = QButtonGroup()
        
        # 1. No Color option (default black)
        no_color_radio = QRadioButton("No Color")
        no_color_radio.setFont(QFont(self.label_font.family(), 10))
        self.coloring_group.addButton(no_color_radio, 0)
        coloring_layout.addWidget(no_color_radio)

        # 2. K-means option
        kmeans_radio = QRadioButton("K-means Clustering")
        kmeans_radio.setFont(QFont(self.label_font.family(), 10))
        self.coloring_group.addButton(kmeans_radio, 1)
        coloring_layout.addWidget(kmeans_radio)

        # K-means parameters
        self.kmeans_params = QWidget()
        kmeans_params_layout = QHBoxLayout(self.kmeans_params)
        kmeans_params_layout.setContentsMargins(20, 0, 0, 0)
        
        k_label = QLabel("Number of clusters (k):")
        self.k_spinbox = QSpinBox()
        self.k_spinbox.setRange(2, 20)
        self.k_spinbox.setValue(3)
        kmeans_params_layout.addWidget(k_label)
        kmeans_params_layout.addWidget(self.k_spinbox)
        self.kmeans_params.hide()
        coloring_layout.addWidget(self.kmeans_params)

        # 3. Feature/Gene option
        feature_radio = QRadioButton("Feature/Gene-based")
        feature_radio.setFont(QFont(self.label_font.family(), 10))
        self.coloring_group.addButton(feature_radio, 2)
        coloring_layout.addWidget(feature_radio)

        # Feature selection dropdown
        self.feature_params = QWidget()
        feature_params_layout = QHBoxLayout(self.feature_params)
        feature_params_layout.setContentsMargins(20, 0, 0, 0)
        
        self.feature_combo = QComboBox()
        self.feature_combo.setPlaceholderText("Select feature/gene")
        feature_params_layout.addWidget(self.feature_combo)
        self.feature_params.hide()
        coloring_layout.addWidget(self.feature_params)

        # 4. Covariate option
        covariate_radio = QRadioButton("Covariate-based")
        covariate_radio.setFont(QFont(self.label_font.family(), 10))
        self.coloring_group.addButton(covariate_radio, 3)
        coloring_layout.addWidget(covariate_radio)

        # Covariate selection dropdown
        self.covariate_params = QWidget()
        covariate_params_layout = QHBoxLayout(self.covariate_params)
        covariate_params_layout.setContentsMargins(20, 0, 0, 0)
        
        self.covariate_combo = QComboBox()
        self.covariate_combo.setPlaceholderText("Select covariate")
        covariate_params_layout.addWidget(self.covariate_combo)
        self.covariate_params.hide()
        coloring_layout.addWidget(self.covariate_params)

        # Connect radio button changes
        self.coloring_group.buttonClicked.connect(self.update_coloring_options)
        
        # Set default
        no_color_radio.setChecked(True)
        
        # Add recolor button at the bottom of coloring controls
        self.recolor_button = QPushButton("Recolor")
        self.recolor_button.setFont(QFont(self.label_font.family(), 10))
        self.recolor_button.setFixedSize(120, 35)
        self.recolor_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border-radius: 5px;
                font-weight: bold;
                margin-top: 15px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.recolor_button.clicked.connect(self.apply_coloring)
        coloring_layout.addWidget(self.recolor_button, alignment=Qt.AlignCenter)
        
        parent_layout.addWidget(coloring_frame)

    def setup_download_button(self, parent_layout, plotNumber):

        print("TOP PlotNumber ", plotNumber)
        download_layout = QHBoxLayout()
        
        # Create download label
        download_label = QLabel("Download Format:")
        download_label.setFont(QFont(self.label_font.family(), 10))
        download_layout.addWidget(download_label)
        

        #CHANGE: Change self.download_combo to an array to account for all plots
        # Create download combo box

        
        download_combo = QComboBox()
        download_combo.addItems(["HTML", "PNG", "JPG"])
        download_combo.setFont(QFont(self.label_font.family(), 10))
        download_combo.setFixedWidth(100)
        download_layout.addWidget(download_combo)


        print("APPENDING: ", download_combo)
        self.download_combo_list.append(download_combo)

        print("AFTER: ", self.download_combo_list)

        # Download button
        download_button = QPushButton("Download")
        download_button.setFont(QFont(self.label_font.family(), 10))
        download_button.clicked.connect(lambda: self.download_selected_format(plotNumber))
        download_button.setFixedSize(100, 30)
        download_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        download_layout.addWidget(download_button)
        download_layout.addStretch()
        
        parent_layout.addLayout(download_layout)

    # def setup_download_button_loading_plot(self, parent_layout):
    #     download_layout = QHBoxLayout()
        
    #     # Create download label
    #     download_label = QLabel("Download Format:")
    #     download_label.setFont(QFont(self.label_font.family(), 10))
    #     download_layout.addWidget(download_label)

    #     # Create download combo box
    #     self.download_combo_loading_plot = QComboBox()
    #     self.download_combo_loading_plot.addItems(["HTML", "PNG", "JPG"])
    #     self.download_combo_loading_plot.setFont(QFont(self.label_font.family(), 10))
    #     self.download_combo_loading_plot.setFixedWidth(100)
    #     download_layout.addWidget(self.download_combo_loading_plot)

    #     # Download button
    #     download_button = QPushButton("Download")
    #     download_button.setFont(QFont(self.label_font.family(), 10))
    #     download_button.clicked.connect(lambda: self.download_selected_format)
    #     download_button.setFixedSize(100, 30)
    #     download_button.setStyleSheet("""
    #         QPushButton {
    #             background-color: #4CAF50;
    #             color: white;
    #             border-radius: 5px;
    #             font-weight: bold;
    #         }
    #         QPushButton:hover {
    #             background-color: #45a049;
    #         }
    #     """)
    #     download_layout.addWidget(download_button)
    #     download_layout.addStretch()
        
    #     parent_layout.addLayout(download_layout)


    def download_selected_format(self, plot_number):
        print("PlotNumber: ", plot_number)
        print(self.download_combo_list)
        selected_format = self.download_combo_list[plot_number].currentText()
        options = QFileDialog.Options()
        extension = f".{selected_format.lower()}"
        
        file_name, _ = QFileDialog.getSaveFileName(
            self,
            f"Save Graph as {selected_format}",
            "",
            f"{selected_format} Files (*{extension});;All Files (*)"
        )
        
        if file_name:
            if not file_name.lower().endswith(extension):
                file_name += extension
            
            try:

                #CHANGE: Have now made it so that each plot has its html stored in plots_html and the plot html is accessed with plot_number
                if selected_format == "HTML":
                    with open(file_name, 'w') as f:
                        f.write(self.plots_html[plot_number])
                else:  # PNG or JPG
                    #screen = QApplication.instance().primaryScreen()
                    #CHANGE: taking screenshot of only self.web_view has been now changed to taking screenshot of the left hand tab widget (self.tab_widget_left)
                    
                    # print("WINDOW ID: ", self.web_view.winId())
                    # screenshot = screen.grabWindow(self.tab_widget_left.winId())
                    # screenshot.save(file_name, format=selected_format)

                    print("FILE NAME: ", file_name)
                    self.plot_list[plot_number].write_image(file_name)
                
                QMessageBox.information(
                    self,
                    "Download Complete",
                    f"Graph saved as {file_name}"
                )
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error",
                    f"Failed to save file: {str(e)}"
                )

    def download_selected_format_loading_plot(self):
        selected_format = self.download_combo_loading_plot.currentText()
        options = QFileDialog.Options()
        extension = f".{selected_format.lower()}"
        
        file_name, _ = QFileDialog.getSaveFileName(
            self,
            f"Save Graph as {selected_format}",
            "",
            f"{selected_format} Files (*{extension});;All Files (*)"
        )
        
        if file_name:
            if not file_name.lower().endswith(extension):
                file_name += extension
            
            try:
                if selected_format == "HTML":
                    with open(file_name, 'w') as f:
                        f.write(self.plot_html)
                else:  # PNG or JPG
                    screen = QApplication.primaryScreen()
                    screenshot = screen.grabWindow(self.web_view2.winId())
                    screenshot.save(file_name, format=selected_format)
                
                QMessageBox.information(
                    self,
                    "Download Complete",
                    f"Graph saved as {file_name}"
                )
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error",
                    f"Failed to save file: {str(e)}"
                )


    def update_plot1(self, result, resetAllPlots):
        X_reduced, X_scaled, variance_info, algorithm, features_used = result
        # Create the figure
        fig = go.Figure()

        # Get coloring mode
        coloring_mode = self.coloring_group.checkedId()
        
        # Calculate confidence intervals if enabled
        ci_bounds = None
        if hasattr(self, 'ci_checkbox') and self.ci_checkbox.isChecked():
            ci_bounds = self.calculate_confidence_intervals(X_reduced)
            if ci_bounds is not None:
                lower_bound, upper_bound = ci_bounds
                # Add confidence interval traces
                fig.add_trace(go.Scatter(
                    x=[lower_bound[0], upper_bound[0], upper_bound[0], lower_bound[0], lower_bound[0]],
                    y=[lower_bound[1], lower_bound[1], upper_bound[1], upper_bound[1], lower_bound[1]],
                    fill='toself',
                    fillcolor='rgba(0,100,80,0.2)',
                    line=dict(color='rgba(0,100,80,0)'),
                    name=f'{self.ci_level.value()}% CI',
                    showlegend=True
                ))

        # Now add the data points based on coloring mode
        if coloring_mode == 0:  # No color
            fig.add_trace(go.Scatter(
                x=X_reduced[:, 0],
                y=X_reduced[:, 1],
                mode='markers',
                marker=dict(
                    color='black',
                    size=8,
                    opacity=0.7
                ),
                text=[f"Point {i}" for i in range(len(X_reduced))],
                hoverinfo='text',
                showlegend=False  # Add this line to hide the trace0 legend entry
            ))
        
        elif coloring_mode == 1:  # K-means
            n_clusters = self.k_spinbox.value()
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            clusters = kmeans.fit_predict(X_reduced)
            
            # Use selected color palette
            colors = px.colors.qualitative.Set1[:n_clusters]
            
            fig.add_trace(go.Scatter(
                x=X_reduced[:, 0],
                y=X_reduced[:, 1],
                mode='markers',
                marker=dict(
                    color=[colors[c] for c in clusters],
                    size=8
                ),
                text=[f"Cluster {c}" for c in clusters],
                hoverinfo='text'
            ))
        
        elif coloring_mode == 2:  # Feature/Gene
            feature = self.feature_combo.currentText()
            if feature:
                try:
                    # Get feature values
                    if self.data_file.endswith('.h5ad'):
                        import anndata
                        adata = anndata.read_h5ad(self.data_file)
                        values = adata[:, feature].X.flatten()
                    else:
                        data = pd.read_csv(self.data_file)
                        values = data[feature].values
                    
                    fig.add_trace(go.Scatter(
                        x=X_reduced[:, 0],
                        y=X_reduced[:, 1],
                        mode='markers',
                        marker=dict(
                            color=values,
                            colorscale='Viridis',
                            showscale=True,
                            colorbar=dict(title=feature)
                        ),
                        text=[f"{feature}: {v:.2f}" for v in values],
                        hoverinfo='text'
                    ))
                except Exception as e:
                    QMessageBox.warning(self, "Warning", f"Error coloring by feature: {str(e)}")
        
        elif coloring_mode == 3:  # Covariate
            covariate = self.covariate_combo.currentText()
            if covariate:
                try:
                    # Get covariate values
                    if isinstance(self.metadata_file, pd.DataFrame):
                        metadata = self.metadata_file
                    else:
                        metadata = pd.read_csv(self.metadata_file)
                    
                    values = metadata[covariate].values
                    
                    # Check if covariate is numeric
                    try:
                        values = values.astype(float)
                        # Continuous covariate
                        fig.add_trace(go.Scatter(
                            x=X_reduced[:, 0],
                            y=X_reduced[:, 1],
                            mode='markers',
                            marker=dict(
                                color=values,
                                colorscale='Viridis',
                                showscale=True,
                                colorbar=dict(title=covariate)
                            ),
                            text=[f"{covariate}: {v:.2f}" for v in values],
                            hoverinfo='text',
                            name=covariate,
                            legendgroup=covariate,
                            showlegend=True
                        ))
                    except:
                        # Categorical covariate
                        unique_values = sorted(np.unique(values))  # Sort for consistent order
                        colors = px.colors.qualitative.Set1[:len(unique_values)]
                        
                        # Create separate traces for each category
                        for i, val in enumerate(unique_values):
                            mask = values == val
                            fig.add_trace(go.Scatter(
                                x=X_reduced[mask, 0],
                                y=X_reduced[mask, 1],
                                mode='markers',
                                marker=dict(
                                    color=colors[i],
                                    size=8,
                                    symbol='circle'
                                ),
                                name=str(val),  # Convert to string to handle any type
                                legendgroup=covariate,
                                text=[f"{covariate}: {val}" for _ in range(sum(mask))],
                                hoverinfo='text',
                                showlegend=True
                            ))

                except Exception as e:
                    QMessageBox.warning(self, "Warning", f"Error coloring by covariate: {str(e)}")

        # Update layout with customized labels and fonts, now including variance information
        plot_title = self.plot_title_1.text() or f'{algorithm} Results'
        
        # Create x and y axis labels with variance information
        if algorithm == "PCA" and variance_info is not None:
            x_variance = variance_info['individual'][0] * 100
            y_variance = variance_info['individual'][1] * 100
            x_label = self.x_axis_label_1.text() or f'PC1 ({x_variance:.1f}% )'
            y_label = self.y_axis_label_1.text() or f'PC2 ({y_variance:.1f}% )'
        else:
            base_x_label = self.x_axis_label_1.text() or f'First Component ({algorithm})'
            base_y_label = self.y_axis_label_1.text() or f'Second Component ({algorithm})'
            
            if ci_bounds is not None:
                ci_level = self.ci_level.value()
                x_label = f'{base_x_label} ({ci_level}% CI)'
                y_label = f'{base_y_label} ({ci_level}% CI)'
            else:
                x_label = base_x_label
                y_label = base_y_label

        fig.update_layout(
            title=dict(
                text=plot_title,
                font=dict(size=self.title_size_1.value(), color='black')
            ),
            xaxis_title=dict(
                text=x_label,
                font=dict(size=self.x_label_size_1.value(), color='black')
            ),
            yaxis_title=dict(
                text=y_label,
                font=dict(size=self.y_label_size_1.value(), color='black')
            ),
            template='plotly_white',
            width=800,
            height=600,
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,  # Changed from right to left
                bgcolor="rgba(255, 255, 255, 0.8)",
                bordercolor="rgba(0,0,0,0.2)",
                borderwidth=1,
                font=dict(size=18, color='black'),
                itemsizing='constant'
            ),
            font=dict(size=18, color='black')
        )

        # Update axis properties with black font color and larger font size
        fig.update_xaxes(nticks=self.xticks_slider_1.value(), tickfont=dict(size=18, color='black'))  # Added size=18
        fig.update_yaxes(nticks=self.yticks_slider_1.value(), tickfont=dict(size=18, color='black'))  # Added size=18

        # Get the number of ticks from sliders
        nticks_x = self.xticks_slider_1.value()
        nticks_y = self.yticks_slider_1.value()

        # Update axis properties
        fig.update_xaxes(nticks=nticks_x)
        fig.update_yaxes(nticks=nticks_y)

        # Center align the plot in the QWebEngineView
        self.web_view.setHtml(fig.to_html(include_plotlyjs='cdn', config={
            'displayModeBar': True,
            'responsive': True,
            'scrollZoom': True
        }))

        # Save HTML for download (CHANGE: Made exported HTML interactive plot)

        #CHANGE: Change self.plot_Html to an array consisting of html for all plots
        
        #self.plots_html = []
        plot1_html = fig.to_html(include_plotlyjs='cdn', config = {
            'displayModeBar': True,
            'responsive': True,
            'scrollZoom': True

        })


        #CHANGE


        #CHANGE: Incorporate a check to see if we are resetting all plots (as a result of running another clustering algorithm) or if we are just changing this plot (just plot customization / coloring etc)
        if resetAllPlots == True:
            self.plots_html.append(plot1_html)
            self.plot_list.append(fig)
        else:
            self.plots_html[0] = plot1_html
            self.plot_list[0] = fig

    def update_plot2(self, result, resetAllPlots):
        X_reduced, X_scaled, variance_info, algorithm, features_used = result

        fig = go.Figure()
        #CHANGE: Loading Plot Functionality
        #'eigenvalues': pca.explained_variance_,
        #'eigenvectors': pca.components_

        if algorithm == "PCA":
            loadings = variance_info['eigenvectors'].T * np.sqrt(variance_info['eigenvalues'])
            
            #CHANGE: Calculate absolute loading contribution of feature over all components (Sum all elements / columns for each row)

            loadings_rowwise_sum = np.sum(loadings, axis = 1)

            #CHANGE: Create dictionary (pairs of feature and total contribution) LOOK INTO IF IT IS ABSOLUTE VALUE OF TOTAL OR TOTAL OF ABSOLUTE VALUE
            dictionary = {}

            dictionary_from_feature_to_idx = {}

            for feature_idx in range(len(loadings_rowwise_sum)):
                dictionary[features_used[feature_idx]] = loadings_rowwise_sum[feature_idx]
                dictionary_from_feature_to_idx[features_used[feature_idx]] = feature_idx

            print(dictionary)


            #CHANGE: Create decreasing sorted dictionary in terms of magnitude (absolute value) of total contribution. Largest contirbution first, smallest contributiosn last
            sorted_dictionary = dict(sorted(dictionary.items(), key = lambda x: abs(x[1]), reverse=True))


            print(sorted_dictionary)

            #CHANGE: Create user input option to define how many of the largest magnitude cumulative loadings to look at (how many important features to look at and visualize)
            

            print("LOADING SHAPE: ", loadings.shape)
            print(loadings)
            print(loadings_rowwise_sum)

            #Color top 10 contributing features

            color_threshold = 10


            #Dictionary of feature to color e.g. (Gene1, 'Red')
            color_dictionary = {}

            counter_of_iterations = 1
            for key, value in sorted_dictionary.items():

                feature_converted_to_index = dictionary_from_feature_to_idx[key]
                
                if counter_of_iterations <= color_threshold:
                    color_dictionary[feature_converted_to_index] = 'Red'

                else:
                    color_dictionary[feature_converted_to_index] = 'Blue'

                counter_of_iterations += 1

            #Create a list of colors in order (Gene1 Color, Gene2 Color, Gene3 Color)
            color_list_for_ordered_features = []
            
            for i in range(len(loadings)):
                color_list_for_ordered_features.append(color_dictionary[i])

            


            #CHANGE: Create scatter plot based off of loading data
            x_data = loadings[:, 0]
            y_data = loadings[:, 1]

            #figure_scatter_loadings = px.scatter(x=x_data, y=y_data, text = features_used, color=color_list_for_ordered_features)

            feature_metadata_pd = pd.read_csv(self.feature_metadata_file, index_col = False)

            feature_metadata_groups = feature_metadata_pd.iloc[:, 0]

            unique_feature_groups = 0

            unique_feature_list = []
            feature_group_to_color = {}

            for i in range(len(feature_metadata_groups)):
                feature_metadata_group_i = feature_metadata_groups[i]
                if feature_metadata_group_i not in unique_feature_list:
                    unique_feature_groups += 1
                    unique_feature_list.append(feature_metadata_group_i)
            
            

            color_list = px.colors.qualitative.Set1[:unique_feature_groups]

            for i in range(len(unique_feature_list)):
                feature_group_to_color[unique_feature_list[i]] = color_list[i]
            
            colors_by_feature_metadata = []

            for i in range(len(feature_metadata_groups)):
                feature_metadata_group_i = feature_metadata_groups[i]
                colors_by_feature_metadata.append(feature_group_to_color[feature_metadata_group_i])
            
            
            
            fig.add_trace(go.Scatter(
                x=x_data,
                y=y_data,
                mode='markers',
                marker=dict(
                    color=colors_by_feature_metadata,
                    size=8,
                    opacity=0.7
                ),
                text=features_used,
                hoverinfo='text',
                showlegend=False  # Add this line to hide the trace0 legend entry
            ))


            plot_title = self.plot_title_2.text() or "Loading Plot Results"
            x_label = self.x_axis_label_2.text() or "PC1"
            y_label = self.y_axis_label_2.text() or "PC2"
            fig.update_layout(
                title=dict(
                    text=plot_title,
                    font=dict(size=self.title_size_2.value(), color='black')
                ),
                xaxis_title=dict(
                    text=x_label,
                    font=dict(size=self.x_label_size_2.value(), color='black')
                ),
                yaxis_title=dict(
                    text=y_label,
                    font=dict(size=self.y_label_size_2.value(), color='black')
                ),
                template='plotly_white',
                width=800,
                height=600,
                showlegend=True,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01,  # Changed from right to left
                    bgcolor="rgba(255, 255, 255, 0.8)",
                    bordercolor="rgba(0,0,0,0.2)",
                    borderwidth=1,
                    font=dict(size=18, color='black'),
                    itemsizing='constant'
                ),
                font=dict(size=18, color='black')
            )

            # Update axis properties with black font color and larger font size
            fig.update_xaxes(nticks=self.xticks_slider_2.value(), tickfont=dict(size=18, color='black'))  # Added size=18
            fig.update_yaxes(nticks=self.yticks_slider_2.value(), tickfont=dict(size=18, color='black'))  # Added size=18

            #figure_scatter_loadings.update_layout()

            #figure_scatter_loadings.update_traces()
            # figure_scatter_loadings_html = figure_scatter_loadings.to_html(include_plotlyjs='cdn', config = {
            #     'displayModeBar': True,
            #     'responsive': True,
            #     'scrollZoom': True

            # })

            fig_html = fig.to_html(include_plotlyjs='cdn', config = {
                'displayModeBar': True,
                'responsive': True,
                'scrollZoom': True

            })
            

            #print(figure_scatter_loadings_html)
            #self.web_view2.setHtml(figure_scatter_loadings_html)
            self.web_view2.setHtml(fig_html)



            #CHANGE: Add check to ensure if we are resetting all plots (appending v.s. setting)
            if resetAllPlots == True:
                # self.plots_html.append(figure_scatter_loadings_html)
                # self.plot_list.append(figure_scatter_loadings)
                self.plots_html.append(fig_html)
                self.plot_list.append(fig)
            else:
                # self.plots_html[1] = figure_scatter_loadings_html
                # self.plot_list[1] = figure_scatter_loadings
                self.plots_html[1] = fig_html
                self.plot_list[1] = fig
            
            



            #CHANGE: Add to plot list that stores list of plot objects
            
            


            
            
        #CHANGE: incorporate random forest for UMAP and t-SNE
        
        if algorithm == "UMAP" or algorithm == "t-SNE":
            #TODO: Change num_cluster_to_use from a predefined value to an optimal value for number of clusters in data
            num_clusters_to_use = 5
            # kmeans = KMeans(n_clusters=num_clusters_to_use, random_state=42)
            # clusters = kmeans.fit_predict(X_reduced)

            DB = DBSCAN(eps = 0.5, min_samples = 4)
            clusters = DB.fit_predict(X_reduced)


            RFC = RandomForestClassifier(random_state = 42)
            RFC.fit(X_scaled, clusters)

            feature_importance_array = RFC.feature_importances_
            print("UMAP or t-SNE FEATURE IMPORTANCES: ", sorted(RFC.feature_importances_, reverse=True))


            #TOD: Make an option for the user to choose metadata groups for features to create grouped violin plots (e.g. Violin plots for different gene sets)
            
            # if isinstance(self.metadata_file, pd.DataFrame):
            #     metadata_for_violinplot = self.metadata_file
            # else:
            #     metadata_for_violinplot = pd.read_csv(self.metadata_file)
                    
            # values = metadata_for_violinplot["Gender"].values
            
            violin_plot = px.violin(y=feature_importance_array, box = True)

            violin_plot.update_layout(title = "Violin Plot of Feature Importance", yaxis_title = "Feature Importance")

            violin_plot_html = violin_plot.to_html(include_plotlyjs='cdn', config = {
                'displayModeBar': True,
                'responsive': True,
                'scrollZoom': True

            })

            self.web_view2.setHtml(violin_plot_html)

            #CHANGE: Add violin_plot_html to self.plots_html and add violin_plot to self.plot_list


            #CHANGE: Add check to make sure if we are resetting all plots or not
            if resetAllPlots == True:
                self.plot_list.append(violin_plot)
                self.plots_html.append(violin_plot_html)
            else:
                self.plot_list[1] = violin_plot
                self.plots_html[1] = violin_plot_html


    def update_plot4(self, result, resetAllPlots):
        X_reduced, X_scaled, variance_info, algorithm, features_used = result

        #CHANGE: Incorporated heatmap for top feature importances

        loadings = variance_info['eigenvectors'].T * np.sqrt(variance_info['eigenvalues'])

        loadings_rowwise_sum = np.sum(loadings, axis = 1)

        #CHANGE: Create dictionary (pairs of feature and total contribution) LOOK INTO IF IT IS ABSOLUTE VALUE OF TOTAL OR TOTAL OF ABSOLUTE VALUE
        dictionary = {}

        dictionary_from_feature_to_idx = {}

        for feature_idx in range(len(loadings_rowwise_sum)):
            dictionary[features_used[feature_idx]] = loadings_rowwise_sum[feature_idx]
            dictionary_from_feature_to_idx[features_used[feature_idx]] = feature_idx

        print(dictionary)


        #CHANGE: Create decreasing sorted dictionary in terms of magnitude (absolute value) of total contribution. Largest contirbution first, smallest contributiosn last
        sorted_dictionary = dict(sorted(dictionary.items(), key = lambda x: abs(x[1]), reverse=True))

        color_threshold = 10


        #Dictionary of feature to color e.g. (Gene1, 'Red')
        color_dictionary = {}

        counter_of_iterations = 1
        for key, value in sorted_dictionary.items():

            feature_converted_to_index = dictionary_from_feature_to_idx[key]
            
            if counter_of_iterations <= color_threshold:
                color_dictionary[feature_converted_to_index] = 'Red'

            else:
                color_dictionary[feature_converted_to_index] = 'Blue'

            counter_of_iterations += 1

        if algorithm == "PCA":
            loadings_for_heatmap = []
            features_for_heatmap = []
            list_of_important_features = []
            # print("HEATMAP LOADINGS: ", type(loadings_for_heatmap))

            for i in range(len(loadings)):
                #If the currrent feature is part of the top most importance features
                if color_dictionary[i] == 'Red':
                    list_of_important_features.append(i)
                    loadings_for_heatmap.append(loadings[i])
                    features_for_heatmap.append(features_used[i])
            
            heatmap_matrix = []
            for i in range(len(X_scaled)):
                vector_to_insert = []
                for j in range(len(list_of_important_features)):
                    vector_to_insert.append(X_scaled[i][j])
                heatmap_matrix.append(vector_to_insert)

                print("VECTOR INSERT LENGTH: ", len(vector_to_insert))

            print("HEATMAP MATRIX: ", len(heatmap_matrix))

            heatmap_matrix_np = np.array(heatmap_matrix)
            


            print("HEATMAP LOADINGS: ", loadings_for_heatmap)
            print("HEATMAP LOADINGS TYPE: ", type(loadings_for_heatmap))

            print("HEATMAP FEATURES: ", features_for_heatmap)

            #figure_heatmap = go.Figure(data=go.Heatmap(z=loadings_for_heatmap, x = ["PC1", "PC2"], y=features_for_heatmap))

            figure_heatmap = go.Figure(data=go.Heatmap(z=heatmap_matrix_np.T, x = [f"Sample {i}" for i in range(len(X_scaled))], y=features_for_heatmap))

            figure_heatmap.update_layout(title = "Top Feature Importance Heatmap")
            figure_heatmap_html = figure_heatmap.to_html(include_plotlyjs='cdn', config = {
                'displayModeBar': True,
                'responsive': True,
                'scrollZoom': True

            })

            

            self.web_view4.setHtml(figure_heatmap_html)

            #CHANGE: Added figure heatmap to plots_list and plots_html

            if resetAllPlots == True:
                self.plot_list.append(figure_heatmap)
                self.plots_html.append(figure_heatmap_html)
            else:
                self.plot_list[3] = figure_heatmap
                self.plots_html[3] = figure_heatmap_html 

        if algorithm == "UMAP" or algorithm == "t-SNE":
            print("Feature importance array shape: ", feature_importance_array.shape)
            print("Feature importance array type: ", type(feature_importance_array))

            #CHANGE: Reshape the feature_importance_array so that we can form a heatmap based off of it

            feature_importance_array_2d = feature_importance_array.reshape(-1, 1)

            #CHANGE: Adding plot 3 (Heatmap) of top important features to UMAP and t-SNE plots page
            figure_heatmap = go.Figure(data=go.Heatmap(z=feature_importance_array_2d, x = ['Feature Importance'], y = features_used))
            
            figure_heatmap_html = figure_heatmap.to_html(include_plotlyjs='cdn', config = {
                'displayModeBar': True,
                'responsive': True,
                'scrollZoom': True

            })

            self.web_view4.setHtml(figure_heatmap_html)
            
            #CHANGE: Add check to make sure if we are resetting all plots or not
            if resetAllPlots == True:
                self.plot_list.append(figure_heatmap)
                self.plots_html.append(figure_heatmap_html)
            else:
                self.plot_list[3] = figure_heatmap
                self.plots_html[3] = figure_heatmap_html

    def update_plot3(self, result, resetAllPlots):
        X_reduced, X_scaled, variance_info, algorithm, features_used = result
        #CHANGE: Create plot 4 which is a subplot grid consisting of scatter plots of pc1 v.s. pc2 and more

        loadings = variance_info['eigenvectors'].T * np.sqrt(variance_info['eigenvalues'])

        if algorithm == "PCA":

            num_components = loadings.shape[1]

            #MAX Components used for display is 5 (5x5 grid)
            num_plots_to_be_displayed = min(5, num_components)

            #subplot_titles = [f"Plot {i}" for i in range(1, num_plots_to_be_displayed * num_plots_to_be_displayed + 1)]
            multiplot_figure = make_subplots(rows=num_plots_to_be_displayed, cols=num_plots_to_be_displayed, vertical_spacing=.09, horizontal_spacing=.09)


            for i in range(0, num_components):
                for j in range(0, num_components):
                    pci_data = loadings[:, i]
                    pcj_data = loadings[:, j]
                    #figure_scatter_loadings_multiplot = go.Scatter(x=pci_data, y=pcj_data)
                    # if i == j:
                    #     amount_of_variance = variance_info['individual'][i]
                    #     multiplot_figure.add_trace(go.Scatter(x=[1, 1],y=[1, 2], text=[f"PC{i+1}", f"{amount_of_variance}"], mode='text'))
                    # else:
                    multiplot_figure.add_trace(go.Scatter(x=pci_data, y=pcj_data, mode='markers'), row = i+1, col = j+1)


            for i in range(0, num_components):
                for j in range(0, num_components):
                    multiplot_figure.update_xaxes(title_text = f"PC{i+1}", title_standoff = 3, row=i+1, col=j+1)
                    multiplot_figure.update_yaxes(title_text = f"PC{j+1}", title_standoff = 0, row=i+1, col=j+1)
            multiplot_figure.update_layout(title = "Principal Component Multiplot")
            multiplot_figure_html = multiplot_figure.to_html(include_plotlyjs='cdn', config = {
                'displayModeBar': True,
                'responsive': True,
                'scrollZoom': True

            })
            
            self.web_view3.setHtml(multiplot_figure_html)

            if resetAllPlots == True:
                self.plot_list.append(multiplot_figure)
                self.plots_html.append(multiplot_figure_html)
            else:
                self.plot_list[2] = multiplot_figure
                self.plots_html[2] = multiplot_figure_html



    def update_plot(self, result, plotNumber=-1):
        """
        Update the visualization plot with new data.
        
        Args:
            result (tuple): Contains (X_reduced, variance_info, algorithm)
                - X_reduced: The reduced dimensionality data
                - variance_info: Information about explained variance (for PCA)
                - algorithm: The algorithm used for reduction
        """




        #Reset plot list objects and plot list htmls (such as when choosing another clustering algorithm)


        #Resetting and changing all plots
        if plotNumber == -1:
            
            self.plots_html = []
            self.plot_list = []

            # First, store the result and unpack it
            self.last_result = result

            self.update_plot1(result, True)
            self.update_plot2(result, True)
            self.update_plot3(result, True)
            self.update_plot4(result, True)
        else:
            if plotNumber == 1:
                self.update_plot1(result, False)
            elif plotNumber == 2:
                self.update_plot2(result, False)
            elif plotNumber == 3:
                self.update_plot3(result, False)
            elif plotNumber == 4:
                self.update_plot4(result, False)
            
            #variance_info['eigenvectors']

    def update_plot_colors(self):
        """
        Update the plot's color scheme based on current settings.
        
        Reapplies the current coloring mode to the existing plot data.
        """
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result, 1)

    def update_plot_ticks(self, plotNumber):
        """
        Update the plot's axis ticks based on slider values.
        
        Updates both the display labels and the actual plot configuration.
        """
        # Update the labels

        getattr(self, f"xticks_value_label_{plotNumber}").setText(str(getattr(self, f"xticks_slider_{plotNumber}").value()))
        getattr(self, f"yticks_value_label_{plotNumber}").setText(str(getattr(self, f"yticks_slider_{plotNumber}").value()))
        #self.xticks_value_label.setText(str(self.xticks_slider.value()))
        #self.yticks_value_label.setText(str(self.yticks_slider.value()))
        
        # Update the plot if we have data
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result, plotNumber)

    def go_to_page2(self):
        """
        Navigate to the second page of the application.
        
        Updates the content widget to display the file selection page.
        """
        self.content_widget.setCurrentIndex(1)

    def update_file_selection(self):
        """
        Update the file selection interface based on selected format.
        
        Enables/disables metadata file selection based on the chosen file format.
        """
        selected_format = self.format_group.checkedButton().text()
        if selected_format == "AnnData":
            self.metadata_button.setEnabled(False)
            self.metadata_file_label.setText("Metadata will be extracted from AnnData")
        else:
            self.metadata_button.setEnabled(True)
            self.metadata_file_label.setText("No file selected")

    def select_file(self, file_type):
        """
        Handle file selection dialog and processing.
        
        Args:
            file_type (str): Type of file being selected ('data' or 'metadata')
            
        Shows a file dialog and processes the selected file based on its type.
        """
        selected_format = self.format_group.checkedButton().text()
        file_filter = ""
        if selected_format == "CSV":
            file_filter = "CSV Files (*.csv)"
        elif selected_format == "XLSX":
            file_filter = "Excel Files (*.xlsx)"
        elif selected_format == "AnnData":
            file_filter = "AnnData Files (*.h5ad)"
        
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {file_type.capitalize()} File",
            "",
            file_filter
        )
        
        if file_name:
            setattr(self, f"{file_type}_file", file_name)
            label = getattr(self, f"{file_type}_file_label")
            label.setText(f"{file_type.capitalize()} File: {os.path.basename(file_name)}")
            
            if selected_format == "AnnData":
                self.process_anndata(file_name)
            else:
                self.update_preview(file_name, getattr(self, f"{file_type}_preview"))

    def process_anndata(self, file_name):
        """
        Process an AnnData file and update the UI.
        
        Args:
            file_name (str): Path to the AnnData file
            
        Extracts data and metadata from the AnnData file and updates the preview tables.
        """
        import anndata
        adata = anndata.read_h5ad(file_name)
        
        # Update data preview
        self.update_preview(adata.to_df(), self.data_preview)
        
        # Update metadata preview
        metadata = adata.obs
        self.update_preview(metadata, self.metadata_preview)
        
        # Store metadata for later use
        self.metadata_file = metadata

     #CHANGE: Created link between left side plot tab change to right side plot visualization settings change
    def change_plot_customization_tab(self, indexChangedTo):
        self.right_tabwidget_stack.setCurrentIndex(indexChangedTo)

    def update_preview(self, data, preview_widget):
        """
        Update the preview table with data.
        Args:
            data (DataFrame or str): Data to display or path to data file
            preview_widget (QWidget): Widget to display the preview table
        Creates and configures a table widget to display the data preview.
        """
        if isinstance(data, str):
            if data.endswith('.csv'):
                df = pd.read_csv(data, header=0)  # Always read headers, do not use index_col
            elif data.endswith('.xlsx'):
                df = pd.read_excel(data)
        else:
            df = data

        # Do NOT drop the first column for preview! Always show all columns and headers.

        # Clear existing widgets
        for i in reversed(range(preview_widget.layout().count())):
            preview_widget.layout().itemAt(i).widget().setParent(None)

        # Create and configure table
        table = QTableWidget()
        table.setColumnCount(len(df.columns))
        table.setRowCount(len(df.index))  # Show all rows instead of just head()

        # Set headers and populate data
        table.setHorizontalHeaderLabels(list(df.columns))
        # Style the headers
        header = table.horizontalHeader()
        header.setStyleSheet("""
            QHeaderView::section {
                background-color: #4a90e2;
                color: white;
                padding: 8px;
                border: 1px solid #357abd;
                font-weight: bold;
                font-size: 14px;
            }
        """)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.Interactive)  # Allow manual column resizing
        header.setVisible(True)
        # Enable sorting
        table.setSortingEnabled(True)
        # Populate data
        for i in range(len(df.index)):
            for j in range(len(df.columns)):
                item = QTableWidgetItem(str(df.iloc[i, j]))
                table.setItem(i, j, item)
        # Style the table
        self.setup_table_style(table)
        # Configure table behavior
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.verticalHeader().setVisible(True)  # Show row numbers
        table.setShowGrid(True)
        table.setAlternatingRowColors(True)
        # Set dimensions
        table.setMinimumHeight(400)  # Increased height to show more rows
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Resize columns to fit content initially
        table.resizeColumnsToContents()
        # Add table to preview widget
        preview_widget.layout().addWidget(table)

    def setup_table_style(self, table):
        """
        Apply styling to a table widget.
        
        Args:
            table (QTableWidget): The table widget to style
            
        Applies consistent styling to the table including colors, borders, and fonts.
        """
        table.setStyleSheet(f"""
            QTableWidget {{
                background-color: white;
                border: 1px solid {self.COLORS['border']};
                border-radius: 5px;
                gridline-color: #d4d4d4;
            }}
            QHeaderView::section {{
                background-color: {self.COLORS['primary']};
                color: black;
                padding: 8px;
                border: 1px solid {self.COLORS['border']};
                font-size: {self.FONT_SIZES['text']}px;
                font-weight: bold;
            }}
            QTableWidget::item {{
                color: #000000;
                padding: 6px;
                border-bottom: 1px solid #eeeeee;
            }}
        """)

    def go_to_page3(self):
        """
        Navigate to the third page of the application.
        
        Updates the content widget to display the analysis configuration page.
        """
        if hasattr(self, 'data_file'):
            if self.format_group.checkedButton().text() == "AnnData":
                metadata = self.metadata_file
            else:
                metadata = pd.read_csv(self.metadata_file)
            
            # Clear existing checkboxes
            for i in reversed(range(self.checkbox_layout.count())):
                self.checkbox_layout.itemAt(i).widget().setParent(None)
            
            # Add new checkboxes
            for column in metadata.columns:
                checkbox = QCheckBox(column)
                checkbox.setFont(QFont('Arial', 18))
                self.checkbox_layout.addWidget(checkbox)
            
            self.content_widget.setCurrentIndex(2)

    def create_loading_page(self, data_shape, metadata_shape, algorithm, algorithm_params):
        """Create a loading page with progress information and details."""
        loading_page = QWidget()
        layout = QVBoxLayout(loading_page)
        layout.setSpacing(20)

        # Main info area as a single card
        info_card = QFrame()
        info_card.setStyleSheet("""
            QFrame {
                background-color: #f8f9fa;
                border: 2px solid #b3d4fc;
                border-radius: 14px;
                padding: 24px;
            }
        """)
        info_layout = QHBoxLayout(info_card)
        info_layout.setSpacing(40)
        info_layout.setContentsMargins(20, 20, 20, 20)

        # Left info (Data)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(12)
        left_layout.setContentsMargins(0, 0, 0, 0)

        data_info = QLabel("Data Information")
        data_info.setStyleSheet("font-weight: bold; font-size: 20px; color: #111; background: transparent; border: none;")
        data_info.setAlignment(Qt.AlignLeft)
        left_layout.addWidget(data_info)

        data_shape_label = QLabel(f"Data Shape: {data_shape[0]} samples × {data_shape[1]} features")
        data_shape_label.setStyleSheet("font-size: 16px; color: #222; background: transparent; border: none;")
        data_shape_label.setAlignment(Qt.AlignLeft)
        left_layout.addWidget(data_shape_label)

        metadata_shape_label = QLabel(f"Metadata Shape: {metadata_shape[0]} samples × {metadata_shape[1]} features")
        metadata_shape_label.setStyleSheet("font-size: 16px; color: #222; background: transparent; border: none;")
        metadata_shape_label.setAlignment(Qt.AlignLeft)
        left_layout.addWidget(metadata_shape_label)

        info_layout.addWidget(left_widget)

        # Right info (Algorithm)
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(12)
        right_layout.setContentsMargins(0, 0, 0, 0)

        algo_info = QLabel("Algorithm Information")
        algo_info.setStyleSheet("font-weight: bold; font-size: 20px; color: #111; background: transparent; border: none;")
        algo_info.setAlignment(Qt.AlignLeft)
        right_layout.addWidget(algo_info)

        algo_label = QLabel(f"Algorithm: {algorithm}")
        algo_label.setStyleSheet("font-size: 16px; color: #222; background: transparent; border: none;")
        algo_label.setAlignment(Qt.AlignLeft)
        right_layout.addWidget(algo_label)

        params_text = "Parameters: "
        if algorithm_params:
            params_text += ", ".join([f"{param}: {value}" for param, value in algorithm_params.items()])
        else:
            params_text += "None"
        params_label = QLabel(params_text)
        params_label.setStyleSheet("font-size: 16px; color: #222; background: transparent; border: none;")
        params_label.setAlignment(Qt.AlignLeft)
        right_layout.addWidget(params_label)

        estimated_time = self.estimate_processing_time(data_shape, algorithm, algorithm_params)
        time_label = QLabel(f"Estimated Time: {estimated_time}")
        time_label.setStyleSheet("font-size: 16px; color: #222; background: transparent; border: none;")
        time_label.setAlignment(Qt.AlignLeft)
        right_layout.addWidget(time_label)

        info_layout.addWidget(right_widget)
        main_layout = QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.addWidget(info_card)

        # Loading title
        loading_label = QLabel("Loading...")
        loading_label.setStyleSheet("font-size: 28px; font-weight: bold; color: #2c3e50; background: transparent; border: none;")
        loading_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(loading_label)

        # Loading GIF
        gif_path = os.path.join(os.path.dirname(__file__), "loading.gif")
        movie = QMovie(gif_path)
        movie.setScaledSize(QSize(200, 200))
        gif_label = QLabel()
        gif_label.setMovie(movie)
        gif_label.setAlignment(Qt.AlignCenter)
        gif_label.setStyleSheet("background: transparent; border: none;")
        movie.start()
        main_layout.addWidget(gif_label)

        # Progress information
        self.progress_label = QLabel("Initializing...")
        self.progress_label.setStyleSheet("font-size: 16px; color: #2c3e50; background: transparent; border: none;")
        self.progress_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.progress_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #e0e0e0;
                border-radius: 5px;
                text-align: center;
                background-color: white;
                height: 20px;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 4px;
            }
        """)
        self.progress_bar.setRange(0, 100)
        main_layout.addWidget(self.progress_bar)

        layout.addLayout(main_layout)
        layout.setAlignment(Qt.AlignTop)
        return loading_page

    def estimate_processing_time(self, data_shape, algorithm, algorithm_params):
        """
        Estimate processing time based on data size and algorithm complexity.
        """
        try:
            if not data_shape or not isinstance(data_shape, tuple) or len(data_shape) != 2:
                return "Unknown"
            n_samples, n_features = data_shape
            algorithm_params = algorithm_params or {}

            # Defensive: ensure all params are numbers
            def safe_num(val, default):
                try:
                    if val is None:
                        return default
                    return float(val)
                except Exception:
                    return default

            n_iter = safe_num(algorithm_params.get('n_iter'), 1000)
            n_neighbors = safe_num(algorithm_params.get('n_neighbors'), 15)
            min_dist = safe_num(algorithm_params.get('min_dist'), 0.1)
            perplexity = safe_num(algorithm_params.get('perplexity'), 30)

            base_times = {
                'PCA': 0.0001 * n_samples * n_features,
                't-SNE': 0.001 * n_samples * n_features * n_iter,
                'UMAP': 0.0005 * n_samples * n_features * n_neighbors,
                'PLS-DA': 0.0002 * n_samples * n_features
            }

            if algorithm == 't-SNE':
                base_times[algorithm] *= (perplexity / 30)
            elif algorithm == 'UMAP':
                base_times[algorithm] *= (0.1 / max(min_dist, 0.01))

            estimated_seconds = base_times.get(algorithm, 0)
            if estimated_seconds is None:
                return "Unknown"
            if estimated_seconds < 60:
                return f"{estimated_seconds:.1f} seconds"
            elif estimated_seconds < 3600:
                minutes = estimated_seconds / 60
                return f"{minutes:.1f} minutes"
            else:
                hours = estimated_seconds / 3600
                return f"{hours:.1f} hours"
        except Exception as e:
            print(f"Error estimating processing time: {str(e)}")
            return "Unknown"

    def go_to_page4(self):
        """
        Navigate to the fourth page of the application.
        """
        try:
            algorithm = self.algorithm_combo.currentText()
            if algorithm == "Select Algorithm":
                QMessageBox.warning(self, "Warning", "Please select an algorithm before proceeding.")
                return

            # Gather covariates
            covs = [
                cb.text() for cb in self.page3.findChildren(QCheckBox)
                if cb.isChecked() and cb is not self.feature_checkbox
            ]

            # Gather any pasted features
            pasted = None
            if self.feature_selection_enabled:
                txt = self.feature_text_box.toPlainText().strip()
                if txt:
                    pasted = [f.strip() for f in txt.split(',') if f.strip()]

            # Build algorithm_params defensively
            params = {}
            if algorithm == "PCA":
                params['n_components'] = self.pca_components.value()

            elif algorithm == "t-SNE":
                params['perplexity']    = self.tsne_perplexity.value()
                params['learning_rate'] = self.tsne_learning_rate.value()
                params['n_iter']        = self.tsne_number_of_iterations.value()

            elif algorithm == "UMAP":
                # These spin‐boxes must exist—otherwise user must re-select UMAP
                try:
                    nc = self.umap_number_of_components.value()
                    nn = self.umap_number_of_neighbors.value()
                    md = self.umap_minimum_distance.value()
                except AttributeError:
                    QMessageBox.warning(self, "Error",
                        "UMAP controls not initialized. Please pick UMAP from the dropdown again.")
                    return

                # Sanity‐check
                if not all(isinstance(x, (int, float)) for x in (nc, nn, md)):
                    QMessageBox.warning(self, "Error",
                        "UMAP parameters missing or invalid. Please enter n_components, n_neighbors, and min_dist.")
                    return

                params['n_components'] = nc
                params['n_neighbors']  = nn
                params['min_dist']     = md

            elif algorithm == "PLS-DA":
                params['n_components'] = self.plsda_components.value()
                params['class_label'] = self.plsda_dropdown.currentText()

            # Read shapes for the loading page
            data   = pd.read_csv(self.data_file)
            meta   = pd.read_csv(self.metadata_file)
            loading = self.create_loading_page(data.shape, meta.shape, algorithm, params)
            self.content_widget.addWidget(loading)
            self.content_widget.setCurrentWidget(loading)

            # Start background processing
            self.data_processor = DataProcessor(
                self.data_file, self.metadata_file,
                covs, pasted, algorithm, params
            )

            #CHANGE: Change call to update_plot to include extra parameter
            self.data_processor.finished.connect(self.update_plot)
            self.data_processor.finished.connect(lambda: self.content_widget.removeWidget(loading))
            # self.data_processor.finished.connect(lambda: self.content_widget.setCurrentIndex(0))
            self.data_processor.error.connect(self.handle_processing_error)
            self.data_processor.progress.connect(self.update_progress)
            self.data_processor.start()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start processing: {e}")

    def handle_processing_error(self, error_message):
        """
        Handle errors during data processing.
        
        Args:
            error_message (str): The error message to display
            
        Shows an error dialog with the error message and closes the progress dialog.
        """
        # Remove loading page if it exists
        for i in range(self.content_widget.count()):
            widget = self.content_widget.widget(i)
            if isinstance(widget, QWidget) and widget.objectName() == "loading_page":
                self.content_widget.removeWidget(widget)
                break
        
        QMessageBox.critical(self, "Error", f"Processing failed: {error_message}")

    def update_progress(self, value, message):
        """
        Update the progress dialog with current status.
        
        Args:
            value (int): Current progress percentage
            message (str): Status message to display
            
        Updates the progress dialog with the current processing status.
        """
        if hasattr(self, 'progress_dialog'):
            self.progress_dialog.setValue(value)
            self.progress_dialog.setLabelText(f"{message}\nProgress: {value}%")

    def toggle_gene_input(self, button):
        """
        Toggle the gene input field based on coloring mode.
        
        Args:
            button (QRadioButton): The button that triggered the toggle
            
        Enables/disables the gene input field based on the selected coloring mode.
        """
        is_gene_based = self.coloring_group.checkedId() == 1
        self.gene_input.setEnabled(is_gene_based)
        self.recolor_button.setEnabled(is_gene_based)
        self.palette_combo.setEnabled(not is_gene_based)
        
        if not is_gene_based and hasattr(self, 'last_result'):
            self.update_plot(self.last_result, -1)

    def update_gene_coloring(self):
        """
        Update the plot coloring based on gene expression.
        
        Updates the visualization to color points based on the selected gene's expression values.
        """
        if hasattr(self, 'last_result') and self.coloring_group.checkedId() == 1:
            gene_name = self.gene_input.toPlainText().strip()
            if gene_name:  # Only update if there's a gene name entered
                self.update_plot(self.last_result, -1)

    def update_algorithm_parameters(self, algorithm):
        """
        Update the algorithm parameter controls based on selected algorithm.
        
        Args:
            algorithm (str): The selected dimensionality reduction algorithm
            
        Shows/hides and configures parameter controls specific to the selected algorithm.
        """
        # Hide parameters if "Select Algorithm" is chosen
        if algorithm == "Select Algorithm":
            self.algorithm_params_frame.hide()
            return
            
        # Show parameters frame
        self.algorithm_params_frame.show()
        
        # Clear existing parameters
        for i in reversed(range(self.algorithm_params_layout.count())):
            widget = self.algorithm_params_layout.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)
        
        # Add title back
        params_title = QLabel("Algorithm Parameters")
        params_title.setFont(QFont(self.label_font.family(), 14))
        params_title.setAlignment(Qt.AlignCenter)
        self.algorithm_params_layout.addWidget(params_title)
        
        # Add parameters based on selected algorithm
        if algorithm == "PCA":
            param_widget = QWidget()
            param_layout = QHBoxLayout(param_widget)
            
            label = QLabel("Number of components:")
            label.setFont(QFont(self.label_font.family(), 10))
            param_layout.addWidget(label)
            
            self.pca_components = QSpinBox()
            self.pca_components.setRange(1, 999999)  # Allow large range
            self.pca_components.setValue(2)
            self.pca_components.setFont(QFont(self.label_font.family(), 10))
            param_layout.addWidget(self.pca_components)
            
            self.algorithm_params_layout.addWidget(param_widget)
            
        elif algorithm == "t-SNE":

            

            params = [
                ("Perplexity:", QDoubleSpinBox, 30.0),
                ("Learning rate:", QDoubleSpinBox, 200.0),
                ("Number of iterations:", QSpinBox, 1000)
            ]
            
            for param_name, widget_type, default in params:
                param_widget = QWidget()
                param_layout = QHBoxLayout(param_widget)
                
                label = QLabel(param_name)
                label.setFont(QFont(self.label_font.family(), 10))
                param_layout.addWidget(label)
                
                spin_box = widget_type()
                if widget_type == QDoubleSpinBox:
                    spin_box.setRange(-999999.0, 999999.0)
                    spin_box.setDecimals(3)
                    spin_box.setSingleStep(0.1)
                else:
                    spin_box.setRange(1, 999999)
                spin_box.setValue(default)
                spin_box.setFont(QFont(self.label_font.family(), 10))
                param_layout.addWidget(spin_box)
                
                # Store the spin box for later access

                #CHANGE: Changed setattr() to convert space to underscore as in UMAP, so that t-SNE attributes would be there and t-SNE would work 
                #print("TSNE TEXT:", f"tsne_{param_name.lower().replace(':', '')}")
                setattr(self, f"tsne_{param_name.lower().replace(':', '').replace(' ', '_')}", spin_box)
                
                self.algorithm_params_layout.addWidget(param_widget)
                
        elif algorithm == "UMAP":
            params = [
                ("Number of components:", QSpinBox, 2),
                ("Number of neighbors:", QSpinBox, 15),
                ("Minimum distance:", QDoubleSpinBox, 0.1)
            ]
            
            for param_name, widget_type, default in params:
                param_widget = QWidget()
                param_layout = QHBoxLayout(param_widget)
                
                label = QLabel(param_name)
                label.setFont(QFont(self.label_font.family(), 10))
                param_layout.addWidget(label)
                
                spin_box = widget_type()
                if widget_type == QDoubleSpinBox:
                    spin_box.setRange(0.0, 999999.0)  # Min distance must be positive
                    spin_box.setDecimals(3)
                    spin_box.setSingleStep(0.01)
                else:
                    spin_box.setRange(1, 999999)
                spin_box.setValue(default)
                spin_box.setFont(QFont(self.label_font.family(), 10))
                param_layout.addWidget(spin_box)
                
                # Store the spin box for later access with underscores
                attr_name = f"umap_{param_name.lower().replace(':', '').replace(' ', '_')}"
                setattr(self, attr_name, spin_box)
                
                self.algorithm_params_layout.addWidget(param_widget)
                
        elif algorithm == "PLS-DA":
            param_widget = QWidget()
            param_layout = QHBoxLayout(param_widget)
            
            label = QLabel("Number of components:")
            label.setFont(QFont(self.label_font.family(), 10))
            param_layout.addWidget(label)
            
            self.plsda_components = QSpinBox()
            self.plsda_components.setRange(1, 999999)
            self.plsda_components.setValue(2)
            self.plsda_components.setFont(QFont(self.label_font.family(), 10))
            param_layout.addWidget(self.plsda_components)


            #CHANGE: Add dropdown for metadata column selection for PLS-DA
            param_widget2 = QWidget()
            param_layout2 = QHBoxLayout(param_widget2)

            label2 = QLabel("Select Class Label: ")
            label2.setFont(QFont(self.label_font.family(), 10))
            param_layout2.addWidget(label2)

            if isinstance(self.metadata_file, pd.DataFrame):
                dropdown_selection = self.metadata_file.columns.tolist()
            else:
                metadata = pd.read_csv(self.metadata_file)
                dropdown_selection = metadata.columns.tolist()

            self.plsda_dropdown = QComboBox()

            self.plsda_dropdown.addItems(dropdown_selection)
        
            param_layout2.addWidget(self.plsda_dropdown)


            
            self.algorithm_params_layout.addWidget(param_widget)
            self.algorithm_params_layout.addWidget(param_widget2)

        # Add some spacing at the bottom
        self.algorithm_params_layout.addStretch()

    def validate_algorithm_parameters(self):
        """
        Validate the current algorithm parameters.
        
        Returns:
            bool: True if parameters are valid, False otherwise
            
        Checks if the current algorithm parameters are within valid ranges.
        """
        """Validate the parameters for the selected algorithm"""
        algorithm = self.algorithm_combo.currentText()
        
        if algorithm == "PCA":
            n_components = self.pca_components.value()
            if n_components < 2:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "PCA requires at least 2 components.")
                return False
            
        elif algorithm == "t-SNE":
            perplexity = self.tsne_perplexity.value()
            if perplexity <= 0:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "t-SNE perplexity must be positive.")
                return False
            
            learning_rate = self.tsne_learning_rate.value()
            if learning_rate <= 0:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "t-SNE learning rate must be positive.")
                return False
            
        elif algorithm == "UMAP":
            n_neighbors = self.umap_number_of_neighbors.value()
            if n_neighbors < 2:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "UMAP requires at least 2 neighbors.")
                return False
            
            min_dist = self.umap_minimum_distance.value()
            if min_dist < 0:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "UMAP minimum distance must be non-negative.")
                return False
            
        elif algorithm == "PLS-DA":
            n_components = self.plsda_components.value()
            if n_components < 2:
                QMessageBox.warning(self, "Invalid Parameters", 
                                  "PLS-DA requires at least 2 components.")
                return False
            
        return True

    def update_coloring_options(self, button):
        """
        Update the coloring options based on selected mode.
        
        Args:
            button (QRadioButton): The button that triggered the update
            
        Shows/hides and configures controls specific to the selected coloring mode.
        """
        # Hide all parameter widgets first
        self.kmeans_params.hide()
        self.feature_params.hide()
        self.covariate_params.hide()
        
        # Show relevant parameters based on selection
        if self.coloring_group.checkedId() == 1:  # K-means
            self.kmeans_params.show()
            if hasattr(self, 'last_result'):
                self.update_plot(self.last_result)
        
        elif self.coloring_group.checkedId() == 2:  # Feature
            self.feature_params.show()
            # Populate feature combo box if not already done
            if self.feature_combo.count() == 0 and hasattr(self, 'data_file'):
                try:
                    if self.data_file.endswith('.h5ad'):
                        import anndata
                        adata = anndata.read_h5ad(self.data_file)
                        features = adata.var_names.tolist()
                    else:
                        data = pd.read_csv(self.data_file)
                        features = data.columns.tolist()
                    self.feature_combo.addItems(features)
                except Exception as e:
                    QMessageBox.warning(self, "Warning", f"Error loading features: {str(e)}")
        
        elif self.coloring_group.checkedId() == 3:  # Covariate
            self.covariate_params.show()
            # Populate covariate combo box if not already done
            if self.covariate_combo.count() == 0 and hasattr(self, 'metadata_file'):
                try:
                    if isinstance(self.metadata_file, pd.DataFrame):
                        covariates = self.metadata_file.columns.tolist()
                    else:
                        metadata = pd.read_csv(self.metadata_file)
                        covariates = metadata.columns.tolist()
                    self.covariate_combo.addItems(covariates)
                except Exception as e:
                    QMessageBox.warning(self, "Warning", f"Error loading covariates: {str(e)}")
        
        # Update plot if we have data
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result)

    def apply_coloring(self):
        """
        Apply the current coloring settings to the plot.
        
        Updates the visualization with the current coloring configuration,
        showing a loading dialog during the process.
        """
        """Apply the selected coloring options with loading indicator"""
        if hasattr(self, 'last_result'):
            # Show loading dialog
            loading = QProgressDialog("Applying colors...", None, 0, 0, self)
            loading.setWindowTitle("Please Wait")
            loading.setWindowModality(Qt.WindowModal)
            loading.setCancelButton(None)  # Remove cancel button
            loading.setMinimumDuration(0)
            loading.show()
            QApplication.processEvents()
            
            try:
                # Force update of plot with current settings
                self.update_plot(self.last_result)
            finally:
                loading.close()

    def create_styled_button(self, text, size='button'):
        """
        Create a styled button with consistent appearance.
        
        Args:
            text (str): Button text
            size (str, optional): Size category for the button. Defaults to 'button'
            
        Returns:
            QPushButton: The styled button widget
        """
        button = QPushButton(text)
        button.setFont(QFont(self.app_font.family(), self.FONT_SIZES[size]))
        button.setStyleSheet(self.STYLES['button'])
        return button

    def create_styled_frame(self, title=None):
        """
        Create a styled frame with optional title.
        
        Args:
            title (str, optional): Title text for the frame
            
        Returns:
            tuple: (QFrame, QVBoxLayout) The frame and its layout
        """
        frame = QFrame()
        frame.setStyleSheet(self.STYLES['frame'])
        layout = QVBoxLayout(frame)
        
        if title:
            title_label = QLabel(title)
            title_label.setFont(QFont(self.app_font.family(), self.FONT_SIZES['subtitle']))
            title_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(title_label)
        
        return frame, layout

    def setup_layout_spacing(self, layout):
        """
        Configure consistent spacing for a layout.
        
        Args:
            layout (QLayout): The layout to configure
            
        Sets standard spacing and margins for the layout.
        """
        # Standard spacing for layouts
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

    def setup_plot_customization_controls(self, parent_layout, plotNumber):
        """
        Create plot customization controls.
        
        Args:
            parent_layout (QLayout): The layout to add controls to
            
        Creates and configures controls for customizing plot appearance.
        """
        # Create a frame for plot customization
        customization_frame = QFrame()
        customization_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 20px;
                margin: 20px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
                font-size: 14px;
                padding: 5px;
                background-color: transparent;
            }
            QLineEdit {
                background-color: white;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 8px;
                min-width: 200px;
            }
            QSpinBox {
                background-color: white;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 8px;
                min-width: 100px;
            }
        """)
        
        customization_layout = QVBoxLayout(customization_frame)
        customization_layout.setSpacing(15)
        customization_layout.setContentsMargins(15, 15, 15, 15)
        
        # Title for the section
        title_label = QLabel("Plot Customization")
        title_label.setFont(QFont(self.label_font.family(), 16, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        customization_layout.addWidget(title_label)

        # Plot Title
        title_widget = QWidget()
        title_layout = QHBoxLayout(title_widget)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(15)
        
        title_label = QLabel("Plot Title:")

        #CHANGE: Change self.plot_title to self.plot_title_{PLOTNumber}
        #self.plot_title = QLineEdit()

        setattr(self, f"plot_title_{plotNumber}", QLineEdit())

        getattr(self, f"plot_title_{plotNumber}").setPlaceholderText("Enter plot title")

        #self.plot_title.setPlaceholderText("Enter plot title")
        title_layout.addWidget(title_label)
        #title_layout.addWidget(self.plot_title)
        title_layout.addWidget(getattr(self, f"plot_title_{plotNumber}"))
        
        # Title font size
        title_size_label = QLabel("Title Size:")

        setattr(self, f"title_size_{plotNumber}", QSpinBox())
        
        title_size_obj = getattr(self, f"title_size_{plotNumber}")
        title_size_obj.setRange(8, 40)
        title_size_obj.setValue(24)

        #self.title_size = QSpinBox()
        #self.title_size.setRange(8, 40)
        #self.title_size.setValue(24)
        title_layout.addWidget(title_size_label)
        title_layout.addWidget(title_size_obj)
        
        customization_layout.addWidget(title_widget)

        # X-axis Label
        x_label_widget = QWidget()
        x_label_layout = QHBoxLayout(x_label_widget)
        x_label_layout.setContentsMargins(0, 0, 0, 0)
        x_label_layout.setSpacing(15)
        
        x_label = QLabel("X-axis Label:")

        setattr(self, f"x_axis_label_{plotNumber}", QLineEdit())
        #self.x_axis_label = QLineEdit()
        
        x_axis_label_obj = getattr(self, f"x_axis_label_{plotNumber}")
        x_axis_label_obj.setPlaceholderText("Enter x-axis label")

        #self.x_axis_label.setPlaceholderText("Enter x-axis label")
        x_label_layout.addWidget(x_label)
        #x_label_layout.addWidget(self.x_axis_label)
        x_label_layout.addWidget(x_axis_label_obj)
        
        # X-axis font size
        x_size_label = QLabel("Size:")

        setattr(self, f"x_label_size_{plotNumber}", QSpinBox())


        #self.x_label_size = QSpinBox()

        x_label_size_obj = getattr(self, f"x_label_size_{plotNumber}")

        x_label_size_obj.setRange(8, 40)
        x_label_size_obj.setValue(18)


        #self.x_label_size.setRange(8, 40)
        #self.x_label_size.setValue(18)
        x_label_layout.addWidget(x_size_label)
        #x_label_layout.addWidget(self.x_label_size)
        x_label_layout.addWidget(x_label_size_obj)
        
        customization_layout.addWidget(x_label_widget)

        # Y-axis Label
        y_label_widget = QWidget()
        y_label_layout = QHBoxLayout(y_label_widget)
        y_label_layout.setContentsMargins(0, 0, 0, 0)
        y_label_layout.setSpacing(15)
        
        y_label = QLabel("Y-axis Label:")
        #self.y_axis_label = QLineEdit()
        #self.y_axis_label.setPlaceholderText("Enter y-axis label")

        setattr(self, f"y_axis_label_{plotNumber}", QLineEdit())

        y_axis_label_obj = getattr(self, f"y_axis_label_{plotNumber}")
        y_axis_label_obj.setPlaceholderText("Enter y-axis label")


        y_label_layout.addWidget(y_label)
        #y_label_layout.addWidget(self.y_axis_label)

        y_label_layout.addWidget(y_axis_label_obj)


        
        # Y-axis font size
        y_size_label = QLabel("Size:")

        setattr(self, f"y_label_size_{plotNumber}", QSpinBox())

        y_label_size_obj = getattr(self, f"y_label_size_{plotNumber}")

        y_label_size_obj.setRange(8, 40)
        y_label_size_obj.setValue(18)

        #self.y_label_size = QSpinBox()
        #self.y_label_size.setRange(8, 40)
        #self.y_label_size.setValue(18)
        y_label_layout.addWidget(y_size_label)
        #y_label_layout.addWidget(self.y_label_size)
        y_label_layout.addWidget(y_label_size_obj)
        
        customization_layout.addWidget(y_label_widget)

        # Add to parent layout
        parent_layout.addWidget(customization_frame)

        # Connect signals


        getattr(self, f"plot_title_{plotNumber}").textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        getattr(self, f"title_size_{plotNumber}").valueChanged.connect(lambda: self.update_plot_customization(plotNumber))
        getattr(self, f"x_axis_label_{plotNumber}").textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        getattr(self, f"x_label_size_{plotNumber}").valueChanged.connect(lambda: self.update_plot_customization(plotNumber))
        getattr(self, f"y_axis_label_{plotNumber}").textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        getattr(self, f"y_label_size_{plotNumber}").valueChanged.connect(lambda: self.update_plot_customization(plotNumber))

        #self.plot_title.textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        #self.title_size.valueChanged.connect(lambda: self.update_plot_customization(plotNumber))
        
        #self.x_axis_label.textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        
        #self.x_label_size.valueChanged.connect(lambda: self.update_plot_customization(plotNumber))
        #self.y_axis_label.textChanged.connect(lambda: self.update_plot_customization(plotNumber))
        #self.y_label_size.valueChanged.connect(lambda: self.update_plot_customization(plotNumber))

    def update_plot_customization(self, plotNumber):
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result, plotNumber)

    def setup_confidence_interval_controls(self, parent_layout):
        """
        Create confidence interval control widgets.
        
        Args:
            parent_layout (QLayout): The layout to add controls to
            
        Creates and configures controls for customizing confidence intervals.
        """
        # Create a frame for confidence interval controls
        ci_frame = QFrame()
        ci_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 15px;
                margin: 10px;
            }
            QLabel {
                color: #2c3e50;
                font-weight: bold;
            }
        """)
        
        ci_layout = QVBoxLayout(ci_frame)
        
        # Title
        ci_title = QLabel("Advanced")
        ci_title.setFont(QFont(self.label_font.family(), 12, QFont.Bold))
        ci_title.setAlignment(Qt.AlignCenter)
        ci_layout.addWidget(ci_title)

        # Enable/Disable CI
        self.ci_checkbox = QCheckBox("Show Confidence Intervals")
        self.ci_checkbox.setFont(QFont(self.label_font.family(), 10))
        self.ci_checkbox.stateChanged.connect(self.update_confidence_intervals)
        ci_layout.addWidget(self.ci_checkbox)

        # CI Parameters
        self.ci_params = QWidget()
        ci_params_layout = QVBoxLayout(self.ci_params)

        # Confidence Level
        level_widget = QWidget()
        level_layout = QHBoxLayout(level_widget)
        level_label = QLabel("Confidence Level (%):")
        self.ci_level = QSpinBox()
        self.ci_level.setRange(1, 99)
        self.ci_level.setValue(95)
        self.ci_level.valueChanged.connect(self.update_confidence_intervals)
        level_layout.addWidget(level_label)
        level_layout.addWidget(self.ci_level)
        ci_params_layout.addWidget(level_widget)

        # Method Selection
        method_widget = QWidget()
        method_layout = QHBoxLayout(method_widget)
        method_label = QLabel("CI Method:")
        self.ci_method = QComboBox()
        self.ci_method.addItems(["Bootstrap", "Normal", "Student's t"])
        self.ci_method.currentTextChanged.connect(self.update_confidence_intervals)
        method_layout.addWidget(method_label)
        method_layout.addWidget(self.ci_method)
        ci_params_layout.addWidget(method_widget)

        # Bootstrap samples (only for bootstrap method)
        self.bootstrap_widget = QWidget()
        bootstrap_layout = QHBoxLayout(self.bootstrap_widget)
        bootstrap_label = QLabel("Bootstrap Samples:")
        self.bootstrap_samples = QSpinBox()
        self.bootstrap_samples.setRange(100, 10000)
        self.bootstrap_samples.setValue(1000)
        self.bootstrap_samples.setSingleStep(100)
        self.bootstrap_samples.valueChanged.connect(self.update_confidence_intervals)
        bootstrap_layout.addWidget(bootstrap_label)
        bootstrap_layout.addWidget(self.bootstrap_samples)
        ci_params_layout.addWidget(self.bootstrap_widget)

        # Style options
        style_widget = QWidget()
        style_layout = QVBoxLayout(style_widget)
        
        # CI Fill color
        fill_widget = QWidget()
        fill_layout = QHBoxLayout(fill_widget)
        fill_label = QLabel("Fill Opacity:")
        self.ci_opacity = QDoubleSpinBox()
        self.ci_opacity.setRange(0, 1)
        self.ci_opacity.setValue(0.2)
        self.ci_opacity.setSingleStep(0.1)
        self.ci_opacity.valueChanged.connect(self.update_confidence_intervals)
        fill_layout.addWidget(fill_label)
        fill_layout.addWidget(self.ci_opacity)
        style_layout.addWidget(fill_widget)
        
        ci_params_layout.addWidget(style_widget)

        # Add params widget to main CI layout
        ci_layout.addWidget(self.ci_params)
        self.ci_params.setVisible(False)
        
        # Add to parent layout
        parent_layout.addWidget(ci_frame)

    def update_confidence_intervals(self):
        """
        Update the confidence interval display.
        
        Shows/hides confidence interval controls and updates the visualization
        based on current settings.
        """
        # Show/hide CI parameters based on checkbox
        self.ci_params.setVisible(self.ci_checkbox.isChecked())
        
        # Show/hide bootstrap options based on method
        self.bootstrap_widget.setVisible(
            self.ci_checkbox.isChecked() and 
            self.ci_method.currentText() == "Bootstrap"
        )
        
        # Update plot if we have data
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result, 1)

    def calculate_confidence_intervals(self, X_reduced):
        """
        Calculate confidence intervals for the reduced data.
        
        Args:
            X_reduced (ndarray): The reduced dimensionality data
            
        Returns:
            tuple or None: Confidence interval bounds if enabled, None otherwise
        """
        if not self.ci_checkbox.isChecked():
            return None
        
        confidence_level = self.ci_level.value() / 100
        method = self.ci_method.currentText()
        
        try:
            if method == "Bootstrap":
                n_samples = self.bootstrap_samples.value()
                ci_bounds = self._bootstrap_ci(X_reduced, confidence_level, n_samples)
            elif method == "Normal":
                ci_bounds = self._normal_ci(X_reduced, confidence_level)
            else:  # Student's t
                ci_bounds = self._students_t_ci(X_reduced, confidence_level)
            
            return ci_bounds
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Error calculating confidence intervals: {str(e)}")
            return None

    def _bootstrap_ci(self, X_reduced, confidence_level, n_samples):
        """
        Calculate bootstrap confidence intervals.
        
        Args:
            X_reduced (ndarray): The reduced dimensionality data
            confidence_level (float): The confidence level (0-1)
            n_samples (int): Number of bootstrap samples
            
        Returns:
            tuple: (lower_bound, upper_bound) Confidence interval bounds
        """
        # Perform bootstrap sampling
        bootstrap_samples = []
        n_points = len(X_reduced)
        alpha = 1 - confidence_level
        
        for _ in range(n_samples):
            indices = np.random.choice(n_points, size=n_points, replace=True)
            sample = X_reduced[indices]
            mean = np.mean(sample, axis=0)
            bootstrap_samples.append(mean)
        
        # Calculate confidence bounds
        bootstrap_samples = np.array(bootstrap_samples)
        lower_bound = np.percentile(bootstrap_samples, alpha/2 * 100, axis=0)
        upper_bound = np.percentile(bootstrap_samples, (1 - alpha/2) * 100, axis=0)
        
        return lower_bound, upper_bound

    def _normal_ci(self, X_reduced, confidence_level):
        """
        Calculate normal distribution confidence intervals.
        
        Args:
            X_reduced (ndarray): The reduced dimensionality data
            confidence_level (float): The confidence level (0-1)
            
        Returns:
            tuple: (lower_bound, upper_bound) Confidence interval bounds
        """
        from scipy import stats
        
        mean = np.mean(X_reduced, axis=0)
        std = np.std(X_reduced, axis=0)
        n = len(X_reduced)
        
        z_score = stats.norm.ppf(1 - (1 - confidence_level)/2)
        margin = z_score * (std / np.sqrt(n))
        
        return mean - margin, mean + margin

    def _students_t_ci(self, X_reduced, confidence_level):
        """
        Calculate Student's t-distribution confidence intervals.
        
        Args:
            X_reduced (ndarray): The reduced dimensionality data
            confidence_level (float): The confidence level (0-1)
            
        Returns:
            tuple: (lower_bound, upper_bound) Confidence interval bounds
        """
        from scipy import stats
        
        mean = np.mean(X_reduced, axis=0)
        std = np.std(X_reduced, axis=0)
        n = len(X_reduced)
        
        t_score = stats.t.ppf(1 - (1 - confidence_level)/2, df=n-1)
        margin = t_score * (std / np.sqrt(n))
        
        return mean - margin, mean + margin

if __name__ == '__main__':
    QPixmapCache.setCacheLimit(100 * 1024)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.setStyleSheet("background-color: #D3D3D3")
    window.show()
    sys.exit(app.exec_())  
