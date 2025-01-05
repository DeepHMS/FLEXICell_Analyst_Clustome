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
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.cross_decomposition import PLSRegression
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QCheckBox, QStackedWidget,
                             QScrollArea, QTableWidget, QTableWidgetItem, QFrame, QTextEdit,
                             QComboBox, QSizePolicy, QProgressBar, QHeaderView, QMessageBox,
                             QProgressDialog, QSlider, QSpinBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QUrl, QSize
from PyQt5.QtGui import QPixmapCache, QFont, QFontDatabase, QMovie, QPixmap
from PyQt5.QtWidgets import QButtonGroup,QRadioButton,QMessageBox
from plotly.colors import sequential, qualitative, diverging
from numba import NumbaWarning
import warnings

class DataProcessor(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, data_file, metadata_file, covariates, pasted_features=None, algorithm='PCA',algorithm_params=None):
        super().__init__()
        self.data_file = data_file
        self.metadata_file = metadata_file
        self.covariates = covariates
        self.pasted_features = pasted_features
        self.algorithm = algorithm
        self.algorithm_params = algorithm_params or {}

    def run(self):
        try:
            # Loading data (10%)
            self.progress.emit(0, "Loading data...")
            if self.data_file.endswith('.h5ad'):
                import anndata
                adata = anndata.read_h5ad(self.data_file)
                data = adata.to_df()
                metadata = adata.obs
            else:
                data = pd.read_csv(self.data_file)
                if data.shape[1] > 1:
                    data = data.iloc[:, 1:]
                metadata = pd.read_csv(self.metadata_file)
            self.progress.emit(10, "Data loaded")

            # Feature selection (20%)
            self.progress.emit(15, "Processing features...")
            if self.pasted_features:
                valid_features = [f for f in self.pasted_features if f in data.columns]
                if not valid_features:
                    raise ValueError(f"No specified features exist in the dataset")
                data = data[valid_features]
            self.progress.emit(20, "Features processed")

            X = data.values
            total_covariates = len(self.covariates)
            
            # Covariate adjustment (30%)
            self.progress.emit(25, "Adjusting for covariates...")
            for i, covariate in enumerate(self.covariates):
                if covariate in metadata.columns:
                    covariate_values = metadata[covariate].values
                    
                    # Check if covariate is numeric or categorical
                    try:
                        # Try to convert to numeric
                        covariate_values = covariate_values.astype(float)
                        # Center numeric covariate
                        covariate_values = covariate_values - np.mean(covariate_values)
                    except (ValueError, TypeError):
                        # Handle categorical covariate (like gender)
                        # Convert to dummy variables (one-hot encoding)
                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        covariate_values = le.fit_transform(covariate_values)
                        covariate_values = covariate_values - np.mean(covariate_values)
                    
                    # Regress out the covariate
                    X -= np.outer(covariate_values, np.ones(X.shape[1]))
                    progress = 25 + (i + 1) * 5 // total_covariates
                    self.progress.emit(progress, f"Adjusted for {covariate}")
            
            # Scaling (40%)
            self.progress.emit(35, "Scaling data...")
            X_scaled = StandardScaler().fit_transform(X)
            self.progress.emit(40, "Data scaled")

            # Dimensionality reduction (70%)
            self.progress.emit(45, f"Performing {self.algorithm}...")
            if self.algorithm == 'PCA':
                pca = PCA(n_components=self.algorithm_params.get('n_components', 2))
                X_reduced = pca.fit_transform(X_scaled)
                self.progress.emit(60, f"PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")
            elif self.algorithm == 't-SNE':
                tsne = TSNE(n_components=2, random_state=42)
                # t-SNE has a built-in iteration process
                for i in range(250):  # Typical number of iterations
                    if i % 50 == 0:
                        progress = 45 + (i // 50) * 5
                        self.progress.emit(progress, f"t-SNE iteration {i}")
                X_reduced = tsne.fit_transform(X_scaled)
            elif self.algorithm == 'UMAP':
                try:
                    self.progress.emit(45, "Initializing UMAP (this may take a moment)...")
                    
                    # Import UMAP here to avoid initialization delays
                    from umap import UMAP
                    import warnings
                    warnings.filterwarnings('ignore', category=NumbaWarning)  # Suppress Numba warnings
                    
                    # Initialize UMAP with verbose=False to reduce TF messages
                    umap_reducer = UMAP(n_components=2, 
                                      random_state=42,
                                      n_neighbors=15,
                                      min_dist=0.1,
                                      verbose=False)
                    
                    self.progress.emit(50, "Fitting UMAP...")
                    
                    # Perform the actual UMAP reduction
                    X_reduced = umap_reducer.fit_transform(X_scaled)
            
                    self.progress.emit(60, "UMAP completed")
                    
                except Exception as e:
                    self.error.emit(f"UMAP failed: {str(e)}\nTry another algorithm or restart the application.")
                    return
            self.progress.emit(70, f"{self.algorithm} completed")

            # Clustering (90%)
            # self.progress.emit(75, "Performing clustering...")
            # kmeans = KMeans(n_clusters=3, random_state=42)
            # for i in range(10):  # KMeans typically converges in fewer iterations
            #     progress = 75 + (i + 1) * 1.5
            #     self.progress.emit(int(progress), f"Clustering iteration {i+1}")
            # clusters = kmeans.fit_predict(X_reduced)
            
            # Finishing up (100%)
            self.progress.emit(90, "Finalizing results...")
            self.finished.emit((X_reduced, None, self.algorithm))
            self.progress.emit(100, "Complete!")
            
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Clustering App')
        self.feature_selection_enabled = False
        self.setup_fonts()
        self.setup_ui()

    def setup_fonts(self):
        font_id = QFontDatabase.addApplicationFont("path/to/Roboto-Regular.ttf")
        if font_id != -1:
            font_family = QFontDatabase.applicationFontFamilies(font_id)[0]
            self.app_font = QFont(font_family)
        else:
            self.app_font = QFont("Arial")  # Fallback to Arial if Roboto is not available
        
        self.app_font.setPointSize(12)
        QApplication.setFont(self.app_font)

    def setup_ui(self):
        
        self.setGeometry(100, 100, 1200, 800)
        # self.centralWidget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        self.showMaximized()

        self.title_font = QFont()
        self.title_font.setPointSize(36)
        self.title_font.setBold(True)
        self.button_font = QFont()
        self.button_font.setPointSize(24)
        self.label_font = QFont()
        self.label_font.setPointSize(20)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)




        self.create_header()



        
        self.content_widget = QStackedWidget()
        self.layout.addWidget(self.content_widget)

        self.setup_page1()
        QTimer.singleShot(0, self.deferred_init)



        
    def resize_table_to_contents(self):
        vh = self.table.verticalHeader()
        hh = self.table.horizontalHeader()
        size = QtCore.QSize(hh.length() + 40, vh.length() + 40)
        self.resize(size)[5]

    def create_section_frame(self, layout):
        frame = QFrame()
        frame.setLayout(layout)
        frame.setStyleSheet("""
            QFrame {
                background-color: #E6F3FF;
                border-radius: 15px;
                margin: 10px;
                padding: 15px;
            }
        """)
        return frame

    def create_header(self):
        header = QFrame(self)
        header.setStyleSheet("""
        QFrame {
            background-color: white;
            border-bottom: 2px solid #ddd;
        }
        QPushButton {
            background-color: #e0e0e0;
            border-radius: 15px;
            padding: 10px 20px;
            font-size: 14px;
            min-width: 100px;
            min-height: 40px;
            margin: 5px;
        }
        QPushButton:hover {
            background-color: #d0d0d0;
        }
        """)

        header_layout = QHBoxLayout(header)

        # Left side - Footer logo
        footer_logo = QLabel()
        footer_pixmap = QPixmap("footer1.png")
        footer_logo.setPixmap(footer_pixmap.scaled(280, 112, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        header_layout.addWidget(footer_logo)

        # Home button
        home_btn = QPushButton("Home")
        home_btn.setFixedSize(60, 25)
        home_btn.clicked.connect(self.go_to_home)
        header_layout.addWidget(home_btn)

        # Center - Main logo
        center_logo = QLabel()
        logo_pixmap = QPixmap("logo.png")
        center_logo.setPixmap(logo_pixmap.scaled(800, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        center_logo.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(center_logo, 1)

        # Right side buttons
        right_buttons = QHBoxLayout()
        tutorial_btn = QPushButton("Tutorial")
        tutorial_btn.setFixedSize(60, 25)
        faq_btn = QPushButton("FAQ")
        faq_btn.setFixedSize(60, 25)
        right_buttons.addWidget(tutorial_btn)
        right_buttons.addWidget(faq_btn)

        # Add widgets to header layout
        header_layout.setSpacing(40)
        header_layout.setContentsMargins(20, 20, 20, 20)
        header_layout.addLayout(right_buttons)

        # Connect button clicks to their respective functions
        tutorial_btn.clicked.connect(self.open_tutorial)
        faq_btn.clicked.connect(self.open_tutorial)  # FAQ opens same PDF as tutorial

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
        QTextEdit {
            background-color: #f0f7ff;
            border: 1px solid #b3d4fc;
            border-radius: 5px;
            padding: 5px;
        }
        """)

        footer_layout = QHBoxLayout(footer)
        footer_layout.setSpacing(28)
        footer_layout.setContentsMargins(14, 7, 14, 7)

        # Left side - Correspondence and other details
        details_layout = QVBoxLayout()
        details_label = QLabel("Correspondence and Other Details:")
        details_label.setFont(QFont(self.label_font.family(), 10, QFont.Bold))
        details_layout.addWidget(details_label)

        self.details_text = QTextEdit()
        self.details_text.setPlaceholderText("Enter correspondence and other details here...")
        self.details_text.setMaximumHeight(100)
        details_layout.addWidget(self.details_text)

        footer_layout.addLayout(details_layout, 1)

        # Right side - Footer images
        images_layout = QHBoxLayout()
        for i in range(3):
            logo_label = QLabel()
            pixmap = QPixmap(f"footer{i+1}.png")
            logo_label.setPixmap(pixmap.scaled(280, 112, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            logo_label.setAlignment(Qt.AlignCenter)
            images_layout.addWidget(logo_label)

        footer_layout.addLayout(images_layout, 2)

        return footer
    
    def setup_page1(self):
        page1 = QWidget()
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(page1)
        layout = QVBoxLayout(page1)

        # Title
        title = QLabel("Welcome to Clustome")
        title.setFont(self.title_font)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Full-width paragraph
        paragraph_frame = QFrame()
        paragraph_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                padding: 20px;
                margin: 10px;
            }
        """)
        paragraph_layout = QVBoxLayout(paragraph_frame)
        
        paragraph_text = QLabel(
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
        paragraph_text.setWordWrap(True)
        paragraph_text.setFont(QFont(self.label_font.family(), 14))
        paragraph_text.setStyleSheet("""
            color: #2c3e50;
            line-height: 1.6;
        """)
        paragraph_layout.addWidget(paragraph_text)
        
        layout.addWidget(paragraph_frame)

        # Next button at the bottom
        next_button = QPushButton("NEXT")
        next_button.setFont(self.button_font)
        next_button.clicked.connect(self.go_to_page2)
        next_button.setFixedSize(500, 100)
        next_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 10px;
                padding: 10px;
                font-size: 18px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        layout.addWidget(next_button, alignment=Qt.AlignCenter)

        # Add footer
        layout.addStretch()
        layout.addWidget(self.create_footer())
        self.content_widget.addWidget(scroll_area)


    def deferred_init(self):
        self.setup_page2()
        self.setup_page3()
        self.setup_page4()

    def setup_page2(self):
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

        # Add the frames to the file selection layout
        file_selection_layout.addWidget(data_frame)
        file_selection_layout.addWidget(metadata_frame)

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
        self.n_neighbors = QSpinBox()
        self.n_neighbors.setRange(2, 100)
        self.n_neighbors.setValue(15)
        self.add_option("Number of neighbors:", self.n_neighbors)

        self.min_dist = QDoubleSpinBox()
        self.min_dist.setRange(0.0, 1.0)
        self.min_dist.setSingleStep(0.01)
        self.min_dist.setValue(0.1)
        self.add_option("Minimum distance:", self.min_dist)

    def add_option(self, label_text, widget):
        option_layout = QHBoxLayout()
        label = QLabel(label_text)
        label.setFont(QFont(self.label_font.family(), 10))
        option_layout.addWidget(label)
        option_layout.addWidget(widget)
        self.algorithm_options_layout.addLayout(option_layout)

    def setup_page3(self):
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
                color: #2c3e50;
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
                border: 1px solid #cccccc;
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
        self.algorithm_combo.addItems(["PCA", "PLS-DA", "t-SNE", "UMAP"])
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
                color: #2c3e50;
            }
            QSpinBox, QDoubleSpinBox {
                background-color: white;
                border: 1px solid #cccccc;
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
        
    def toggle_feature_selection(self, state):
            self.feature_selection_enabled = state == Qt.Checked
            self.feature_text_box.setEnabled(self.feature_selection_enabled)
            if not self.feature_selection_enabled:
                self.feature_text_box.clear()

    def setup_page4(self):
        page4 = QWidget()
        layout = QVBoxLayout(page4)
        layout.setContentsMargins(20, 20, 20, 0)
        layout.setSpacing(10)

        # Add back button at the top
        back_button = QPushButton("← Back")
        back_button.setFont(QFont(self.label_font.family(), 10))
        back_button.clicked.connect(lambda: self.content_widget.setCurrentIndex(2))  # Go to page 3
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
                background-color: #f7f7f7;
                border: 2px solid #e0e0e0;
                border-radius: 10px;
                margin: 10px;
                padding: 15px;
            }
        """)
        plot_frame_layout = QVBoxLayout(plot_frame)
        plot_frame_layout.setContentsMargins(10, 10, 10, 10)
        
        self.web_view = QWebEngineView()
        self.web_view.setMinimumSize(800, 700)
        self.web_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        plot_frame_layout.addWidget(self.web_view)
        
        plot_container.setWidget(plot_frame)
        main_layout.addWidget(plot_container, stretch=2)

        # Right side - Controls frame with scroll area
        controls_container = QScrollArea()
        controls_container.setWidgetResizable(True)
        controls_container.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        controls_container.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        controls_frame = QFrame()
        controls_frame.setStyleSheet("""
            QFrame {
                background-color: #f0f7ff;
                border: 2px solid #b3d4fc;
                border-radius: 10px;
                margin: 10px;
                padding: 20px;
            }
        """)
        controls_layout = QVBoxLayout(controls_frame)
        controls_layout.setContentsMargins(10, 10, 10, 10)
        controls_layout.setSpacing(15)

        # Initialize palette selection
        self.setup_palette_selection(controls_layout)

        # Comment out shape selection initialization
        # Initialize shape selection
        # self.setup_shape_selection(controls_layout)

        # Initialize axis controls
        self.setup_axis_controls(controls_layout)

        # Initialize coloring controls
        self.setup_coloring_controls(controls_layout)

        # Add stretch to push download controls to bottom
        controls_layout.addStretch()

        # Add download controls at the bottom
        self.setup_download_button(controls_layout)

        controls_container.setWidget(controls_frame)
        main_layout.addWidget(controls_container, stretch=1)

        # Add footer with minimal spacing
        footer = self.create_footer()
        footer.setContentsMargins(0, 10, 0, 0)
        layout.addWidget(footer)

        self.content_widget.addWidget(page4)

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

    def setup_axis_controls(self, parent_layout):
        # X-axis ticks control
        xticks_layout = QVBoxLayout()
        xlabel_container = QWidget()
        xlabel_layout = QHBoxLayout(xlabel_container)
        xlabel_layout.setContentsMargins(0, 0, 0, 0)
        xlabel_layout.setSpacing(10)
        
        xticks_label = QLabel("X-axis Ticks:")
        xticks_label.setFont(QFont(self.label_font.family(), 10))
        xlabel_layout.addWidget(xticks_label)
        
        self.xticks_value_label = QLabel("5")
        self.xticks_value_label.setFont(QFont(self.label_font.family(), 10))
        xlabel_layout.addWidget(self.xticks_value_label)
        xlabel_layout.addStretch()
        
        xticks_layout.addWidget(xlabel_container)
        
        self.xticks_slider = QSlider(Qt.Horizontal)
        self.xticks_slider.setMinimum(2)
        self.xticks_slider.setMaximum(20)
        self.xticks_slider.setValue(5)
        self.xticks_slider.setTickPosition(QSlider.TicksBelow)
        self.xticks_slider.setTickInterval(1)
        self.xticks_slider.valueChanged.connect(self.update_plot_ticks)
        xticks_layout.addWidget(self.xticks_slider)
        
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
        
        self.yticks_value_label = QLabel("5")
        self.yticks_value_label.setFont(QFont(self.label_font.family(), 10))
        ylabel_layout.addWidget(self.yticks_value_label)
        ylabel_layout.addStretch()
        
        yticks_layout.addWidget(ylabel_container)
        
        self.yticks_slider = QSlider(Qt.Horizontal)
        self.yticks_slider.setMinimum(2)
        self.yticks_slider.setMaximum(20)
        self.yticks_slider.setValue(5)
        self.yticks_slider.setTickPosition(QSlider.TicksBelow)
        self.yticks_slider.setTickInterval(1)
        self.yticks_slider.valueChanged.connect(self.update_plot_ticks)
        yticks_layout.addWidget(self.yticks_slider)
        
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

    def setup_download_button(self, parent_layout):
        download_layout = QHBoxLayout()
        
        # Create download label
        download_label = QLabel("Download Format:")
        download_label.setFont(QFont(self.label_font.family(), 10))
        download_layout.addWidget(download_label)

        # Create download combo box
        self.download_combo = QComboBox()
        self.download_combo.addItems(["HTML", "PNG", "JPG"])
        self.download_combo.setFont(QFont(self.label_font.family(), 10))
        self.download_combo.setFixedWidth(100)
        download_layout.addWidget(self.download_combo)

        # Download button
        download_button = QPushButton("Download")
        download_button.setFont(QFont(self.label_font.family(), 10))
        download_button.clicked.connect(self.download_selected_format)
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

    def download_selected_format(self):
        selected_format = self.download_combo.currentText()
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
                    screenshot = screen.grabWindow(self.web_view.winId())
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

    def update_plot(self, result):
        self.last_result = result
        X_reduced, clusters, algorithm = result
        fig = go.Figure()

        # Get coloring mode
        coloring_mode = self.coloring_group.checkedId()
        
        if coloring_mode == 0:  # No color
            # Show all points in black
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
                hoverinfo='text'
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

        # Comment out shape boundaries code
        """
        # Add shape boundaries if selected and clusters exist
        if self.shape_combo.currentText() != "None" and coloring_mode == 1:
            shape_type = self.shape_combo.currentText()
            
            # Get unique clusters and their colors
            unique_clusters = np.unique(clusters)
            
            for i, cluster_id in enumerate(unique_clusters):
                # Get points for this cluster
                mask = clusters == cluster_id
                cluster_points = X_reduced[mask]
                current_color = colors[i % len(colors)]
                
                if shape_type == "Convex Hull":
                    # Compute convex hull
                    if len(cluster_points) >= 3:  # Need at least 3 points for convex hull
                        try:
                            hull = ConvexHull(cluster_points)
                            hull_points = cluster_points[hull.vertices]
                            # Close the polygon by adding the first point again
                            hull_points = np.vstack([hull_points, hull_points[0]])
                            
                            # Add the hull boundary
                            fig.add_trace(go.Scatter(
                                x=hull_points[:, 0],
                                y=hull_points[:, 1],
                                mode='lines',
                                line=dict(
                                    color=current_color,
                                    width=2,
                                    dash='dash'
                                ),
                                showlegend=False,
                                hoverinfo='skip'
                            ))
                        except Exception as e:
                            print(f"Error creating convex hull for cluster {cluster_id}: {str(e)}")
                
                elif shape_type == "Ellipse":
                    if len(cluster_points) >= 2:  # Need at least 2 points for ellipse
                        try:
                            # Calculate mean and covariance
                            mean = np.mean(cluster_points, axis=0)
                            cov = np.cov(cluster_points.T)
                            
                            # Get eigenvalues and eigenvectors
                            eigenvals, eigenvecs = np.linalg.eig(cov)
                            
                            # Create points for ellipse
                            theta = np.linspace(0, 2*np.pi, 100)
                            ellipse_radius = 2  # Adjust this value to change ellipse size
                            
                            # Create the ellipse points
                            ellipse = np.array([
                                [np.sqrt(abs(eigenvals[0])) * np.cos(theta) * ellipse_radius],
                                [np.sqrt(abs(eigenvals[1])) * np.sin(theta) * ellipse_radius]
                            ])
                            
                            # Rotate and translate the ellipse
                            rotation_matrix = eigenvecs.real  # Use real part of eigenvectors
                            ellipse = rotation_matrix @ ellipse
                            ellipse = ellipse.T + mean
                            
                            # Add the ellipse boundary
                            fig.add_trace(go.Scatter(
                                x=ellipse[:, 0],
                                y=ellipse[:, 1],
                                mode='lines',
                                line=dict(
                                    color=current_color,
                                    width=2,
                                    dash='dash'
                                ),
                                showlegend=False,
                                hoverinfo='skip'
                            ))
                        except Exception as e:
                            print(f"Error creating ellipse for cluster {cluster_id}: {str(e)}")
        """

        # Update layout with legend
        fig.update_layout(
            title=f'{algorithm} Results',
            xaxis_title=f'First Component ({algorithm})',
            yaxis_title=f'Second Component ({algorithm})',
            template='plotly_white',
            width=800,
            height=600,
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(255, 255, 255, 0.8)",
                bordercolor="rgba(0,0,0,0.2)",
                borderwidth=1,
                font=dict(size=10),
                itemsizing='constant'  # Make legend items consistent size
            )
        )

        # Get the number of ticks from sliders
        nticks_x = self.xticks_slider.value()
        nticks_y = self.yticks_slider.value()

        # Update axis properties
        fig.update_xaxes(nticks=nticks_x)
        fig.update_yaxes(nticks=nticks_y)

        # Center align the plot in the QWebEngineView
        self.web_view.setHtml(fig.to_html(include_plotlyjs='cdn', config={
            'displayModeBar': True,
            'responsive': True,
            'scrollZoom': True
        }))

        # Save HTML for download
        self.plot_html = fig.to_html(include_plotlyjs='cdn')

    def update_plot_colors(self):
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result)

    def update_plot_ticks(self):
        # Update the labels
        self.xticks_value_label.setText(str(self.xticks_slider.value()))
        self.yticks_value_label.setText(str(self.yticks_slider.value()))
        
        # Update the plot if we have data
        if hasattr(self, 'last_result'):
            self.update_plot(self.last_result)

    def go_to_page2(self):
        self.content_widget.setCurrentIndex(1)

    def update_file_selection(self):
        selected_format = self.format_group.checkedButton().text()
        if selected_format == "AnnData":
            self.metadata_button.setEnabled(False)
            self.metadata_file_label.setText("Metadata will be extracted from AnnData")
        else:
            self.metadata_button.setEnabled(True)
            self.metadata_file_label.setText("No file selected")

    def select_file(self, file_type):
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
        import anndata
        adata = anndata.read_h5ad(file_name)
        
        # Update data preview
        self.update_preview(adata.to_df(), self.data_preview)
        
        # Update metadata preview
        metadata = adata.obs
        self.update_preview(metadata, self.metadata_preview)
        
        # Store metadata for later use
        self.metadata_file = metadata

    def update_preview(self, data, preview_widget):
        if isinstance(data, str):
            if data.endswith('.csv'):
                df = pd.read_csv(data)
            elif data.endswith('.xlsx'):
                df = pd.read_excel(data)
        else:
            df = data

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
        table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                gridline-color: #d4d4d4;
                border: 1px solid #cccccc;
                border-radius: 5px;
            }
            QTableWidget::item {
                padding: 6px;
                border-bottom: 1px solid #eeeeee;
            }
            QTableWidget::item:selected {
                background-color: #e8f0fe;
                color: black;
            }
            QScrollBar:vertical {
                border: none;
                background: #f0f0f0;
                width: 14px;
                margin: 0px;
            }
            QScrollBar:horizontal {
                border: none;
                background: #f0f0f0;
                height: 14px;
                margin: 0px;
            }
            QScrollBar::handle {
                background: #c0c0c0;
                border-radius: 7px;
            }
            QScrollBar::handle:hover {
                background: #a0a0a0;
            }
        """)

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



    def go_to_page3(self):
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

    def go_to_page4(self):
        try:
            selected_covariates = [checkbox.text() for checkbox in self.page3.findChildren(QCheckBox) 
                                 if checkbox.isChecked() and checkbox != self.feature_checkbox]
            
            pasted_features = None
            if self.feature_selection_enabled:
                pasted_features_text = self.feature_text_box.toPlainText().strip()
                if pasted_features_text:
                    pasted_features = [feature.strip() for feature in pasted_features_text.split(',') if feature.strip()]
            
            selected_algorithm = self.algorithm_combo.currentText()
            
            # Create progress dialog with more detailed information
            self.progress_dialog = QProgressDialog("Initializing...", "Cancel", 0, 100, self)
            self.progress_dialog.setWindowTitle("Processing")
            self.progress_dialog.setWindowModality(Qt.WindowModal)
            self.progress_dialog.setAutoClose(True)
            self.progress_dialog.setAutoReset(True)
            self.progress_dialog.setMinimumDuration(0)
            self.progress_dialog.setValue(0)
            self.progress_dialog.show()
            
            self.data_processor = DataProcessor(self.data_file, self.metadata_file, 
                                              selected_covariates, pasted_features, selected_algorithm)
            self.data_processor.finished.connect(self.update_plot)
            self.data_processor.finished.connect(self.progress_dialog.close)
            self.data_processor.error.connect(self.handle_processing_error)
            self.data_processor.progress.connect(self.update_progress)
            self.data_processor.start()
            
            self.content_widget.setCurrentIndex(3)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start processing: {str(e)}")

    def handle_processing_error(self, error_message):
        if hasattr(self, 'progress_dialog'):
            self.progress_dialog.close()
        QMessageBox.critical(self, "Error", f"Processing failed: {error_message}")

    def update_progress(self, value, message):
        if hasattr(self, 'progress_dialog'):
            self.progress_dialog.setValue(value)
            self.progress_dialog.setLabelText(f"{message}\nProgress: {value}%")

    def toggle_gene_input(self, button):
        is_gene_based = self.coloring_group.checkedId() == 1
        self.gene_input.setEnabled(is_gene_based)
        self.recolor_button.setEnabled(is_gene_based)
        self.palette_combo.setEnabled(not is_gene_based)
        
        if not is_gene_based and hasattr(self, 'last_result'):
            self.update_plot(self.last_result)

    def update_gene_coloring(self):
        if hasattr(self, 'last_result') and self.coloring_group.checkedId() == 1:
            gene_name = self.gene_input.toPlainText().strip()
            if gene_name:  # Only update if there's a gene name entered
                self.update_plot(self.last_result)

    def update_algorithm_parameters(self, algorithm):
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
                setattr(self, f"tsne_{param_name.lower().replace(':', '')}", spin_box)
                
                self.algorithm_params_layout.addWidget(param_widget)
                
        elif algorithm == "UMAP":
            params = [
                ("Number of neighbors:", QSpinBox, 15),
                ("Minimum distance:", QDoubleSpinBox, 0.1),
                ("Number of components:", QSpinBox, 2)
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
                
                # Store the spin box for later access
                setattr(self, f"umap_{param_name.lower().replace(':', '')}", spin_box)
                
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
            
            self.algorithm_params_layout.addWidget(param_widget)

        # Add some spacing at the bottom
        self.algorithm_params_layout.addStretch()

    def validate_algorithm_parameters(self):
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

if __name__ == '__main__':
    QPixmapCache.setCacheLimit(100 * 1024)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())  