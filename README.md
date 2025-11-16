# GEO Pipeline - Automated GEO Analysis Platform

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A powerful automated GEO (Gene Expression Omnibus) data analysis platform that supports the complete workflow from data retrieval, download, preprocessing, differential expression analysis, enrichment analysis to machine learning modeling.

## ✨ Key Features

- 🔍 **Intelligent Data Retrieval**: Natural language query support for automatic GEO/SRA dataset search
- 📥 **Automated Download**: One-click download of GEO series matrix and SRA data
- 🔬 **Complete Analysis Pipeline**: Differential expression analysis, enrichment analysis, batch correction, multi-cohort meta-analysis
- 🤖 **Machine Learning Module**: Support for classification, clustering, survival analysis, and other ML tasks
- 📊 **Rich Visualizations**: Volcano plots, PCA, UMAP, heatmaps, and various visualization charts
- 📝 **Automated Report Generation**: Generate HTML/PDF format analysis reports
- 🖥️ **Multiple Interfaces**: CLI, GUI, and Web interfaces

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/pipeline.git
cd pipeline
```

2. Install dependencies:
```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn
pip install gseapy GEOparse pysradb
pip install neuroCombat statsmodels umap-learn
pip install xgboost shap scikit-survival  # Optional, for ML module
```

### Basic Usage

#### Command Line Interface (CLI)

**Natural Language Query:**
```bash
python -m app.main nl "mutated genes in relapsed refractory multiple myeloma"
```

**Search Datasets:**
```bash
python -m app.main search "multiple myeloma RNA-seq"
```

**Download GEO Data:**
```bash
python -m app.main download GSE12345
```

**Analyze Expression Matrix:**
```bash
python -m app.main analyze expression_matrix.csv \
    --groups groups.csv \
    --batch batch.csv \
    --padj_cutoff 0.05 \
    --lfc_cutoff 1.0
```

**Machine Learning Analysis:**
```bash
python -m app.main ml expression_matrix.csv \
    --labels labels.csv \
    --task classify \
    --algo random_forest \
    --feature_select topde \
    --top_n 100 \
    --cv 5
```

#### Graphical User Interface (GUI)

```bash
python -m app.main gui
```

#### Web Interface

```bash
python -m app.main web --host 127.0.0.1 --port 8000
```

## 📖 Detailed Features

### 1. Data Retrieval and Download

- **GEO Search**: Keyword-based search for GEO datasets
- **SRA Search**: Search Sequence Read Archive data
- **Automated Download**: Download series matrix files and convert to standard format
- **Data Caching**: Avoid redundant downloads for improved efficiency

### 2. Expression Matrix Analysis

- **Data Preprocessing**:
  - Log2 transformation
  - Gene ID unification (supports probe-to-gene mapping)
  - Batch correction (ComBat/batch centering)
  
- **Differential Expression Analysis**:
  - t-test (independent samples)
  - Paired t-test
  - Covariate-adjusted OLS regression
  - FDR correction (Benjamini-Hochberg)

- **Enrichment Analysis**:
  - ORA (Over-Representation Analysis)
  - GSEA (Gene Set Enrichment Analysis)
  - Support for GO, KEGG, Reactome, MSigDB databases

### 3. Machine Learning Module

- **Unsupervised Learning**:
  - K-means clustering
  - Hierarchical clustering
  - Clustering evaluation (Silhouette, Davies-Bouldin)

- **Supervised Learning**:
  - Binary classification (Logistic, SVM, Random Forest, XGBoost)
  - Cross-validation (with batch-aware splitting)
  - Feature selection (variance filtering, Top DE genes, LASSO)
  - Model interpretation (Permutation Importance, SHAP)

- **Survival Analysis** (Optional):
  - Cox regression
  - Kaplan-Meier curves
  - C-index evaluation

### 4. Visualizations

- Volcano plots
- PCA dimensionality reduction plots
- UMAP dimensionality reduction plots
- Sample distance heatmaps
- Top differential gene heatmaps
- Enrichment analysis bar plots
- GSEA enrichment plots
- ROC/PR curves (machine learning)
- Confusion matrices (machine learning)

### 5. Multi-Cohort Meta-Analysis

Support for combined analysis of multiple GEO datasets:
- Batch evaluation and correction
- Effect size merging
- Meta-analysis visualizations

## 📁 Project Structure

```
pipeline/
├── app/
│   ├── __init__.py
│   ├── main.py              # Main entry point, CLI command definitions
│   ├── config.py            # Configuration file handling
│   ├── deps.py              # Dependency checking
│   ├── geo.py               # GEO data retrieval and download
│   ├── sra.py               # SRA data retrieval
│   ├── gdc.py               # GDC data interface
│   ├── pipeline.py          # Core analysis pipeline
│   ├── ml.py                # Machine learning module
│   ├── meta.py              # Meta-analysis module
│   ├── rnaseq.py            # RNA-seq quantification import
│   ├── nlp.py               # Natural language intent parsing
│   ├── gene_sets.py         # Gene set management
│   ├── report.py            # Report generation
│   ├── gui.py               # GUI interface
│   ├── web.py               # Web interface
│   ├── pack.py              # Output packaging
│   └── utils.py             # Utility functions
├── outputs/                 # Output directory
│   ├── de_results.csv       # Differential expression results
│   ├── enrichment_*.csv     # Enrichment analysis results
│   ├── figures/             # Figure files
│   ├── ml/                  # Machine learning results
│   └── report.html          # Analysis report
└── README.md
```

## 🔧 Configuration

### Analysis Configuration File Example

Create `config.yaml`:

```yaml
groups_file: groups.csv
batch_file: batch.csv
covariates_file: covariates.csv
feature_map_file: probe_to_gene.csv
padj_cutoff: 0.05
lfc_cutoff: 1.0
enrich_sets:
  - KEGG_2021_Human
  - GO_Biological_Process_2021
contrast: "Control,Treatment"
top_n: 50
```

### Input File Formats

**groups.csv** (Sample grouping):
```csv
sample,group
GSM123456,Control
GSM123457,Treatment
```

**batch.csv** (Batch information):
```csv
sample,batch
GSM123456,Batch1
GSM123457,Batch2
```

**labels.csv** (Machine learning labels):
```csv
sample,label
GSM123456,0
GSM123457,1
```

## 📊 Output Description

After analysis completion, all results are saved in the `outputs/` directory:

- `de_results.csv`: Differential expression analysis results
- `enrichment_*.csv`: Enrichment analysis results
- `gsea/`: GSEA analysis results
- `figures/`: All visualization charts
- `ml/`: Machine learning models and results
- `report.html`: Complete HTML analysis report

## 🛠️ Dependencies

### Required Dependencies

- `pandas` - Data processing
- `numpy` - Numerical computing
- `scipy` - Scientific computing
- `matplotlib` - Basic plotting
- `seaborn` - Statistical visualization
- `scikit-learn` - Machine learning
- `gseapy` - Enrichment analysis
- `GEOparse` - GEO data parsing

### Optional Dependencies

- `neuroCombat` - Batch correction
- `statsmodels` - Statistical modeling
- `umap-learn` - UMAP dimensionality reduction
- `xgboost` - Gradient boosting
- `shap` - Model interpretation
- `scikit-survival` - Survival analysis

## 📝 Usage Examples

### Example 1: Complete GEO Data Analysis Workflow

```bash
# 1. Search datasets
python -m app.main search "multiple myeloma"

# 2. Download data
python -m app.main download GSE12345

# 3. Prepare grouping file groups.csv

# 4. Run analysis
python -m app.main analyze outputs/GSE12345_expression.csv \
    --groups groups.csv \
    --padj_cutoff 0.05 \
    --lfc_cutoff 1.0

# 5. View report
# Open outputs/report.html
```

### Example 2: Machine Learning Classification

```bash
python -m app.main ml expression_matrix.csv \
    --labels labels.csv \
    --task classify \
    --algo random_forest \
    --feature_select lasso \
    --top_n 200 \
    --cv 5 \
    --test_size 0.2
```

### Example 3: Natural Language Query

```bash
python -m app.main nl "differentially expressed genes in relapsed refractory multiple myeloma"
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- GEO (Gene Expression Omnibus) database
- All contributors and users for their support

## 📮 Contact

For questions or suggestions, please contact us through:

- Submit an Issue
- Send an email

## 🔗 Related Links

- [GEO Database](https://www.ncbi.nlm.nih.gov/geo/)
- [SRA Database](https://www.ncbi.nlm.nih.gov/sra)
- [GDC Data Portal](https://portal.gdc.cancer.gov/)

---

**Note**: This project is for research purposes only. Please ensure compliance with relevant data usage agreements and ethical guidelines before use.
