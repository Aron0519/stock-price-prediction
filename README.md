# Intelligent Stock Price Prediction

A machine learning research project investigating whether technical indicators improve next-day stock price movement prediction compared to historical market data alone.

## Project Overview

This project uses Random Forest classification to predict whether a stock's closing price will increase on the following trading day.

The system collects historical financial data, performs feature engineering, trains machine learning models, and evaluates their predictive performance across five stocks.

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Yahoo Finance (yfinance)
- Matplotlib

## Methodology

Three approaches are evaluated:

- **Baseline Model:** Uses five historical market features.
- **Proposed Model:** Incorporates Moving Average (MA), Relative Strength Index (RSI), and Moving Average Convergence Divergence (MACD).
- **Always-UP Benchmark:** Predicts an increase for every trading day.

The dataset is divided chronologically into 80% training data and 20% testing data.

## Experimental Results

| Stock | Baseline | Proposed | Always-UP |
|-------|----------|----------|-----------|
| AAPL | 49.24% | 51.76% | 53.78% |
| MSFT | 49.58% | 50.92% | 52.10% |
| TSLA | 52.77% | 56.13% | 50.25% |
| JPM | 45.71% | 50.08% | 55.97% |
| WMT | 54.45% | 50.42% | 53.78% |
| Average | 50.35% | 51.87% | 53.18% |

## Key Findings

- The proposed model improved accuracy across four of five stocks compared to the baseline.
- Tesla achieved the highest proposed model accuracy of 56.13%.
- Average accuracy improved by 1.52 percentage points.
- The proposed model did not consistently outperform the Always-UP benchmark.
- Technical indicators provided modest predictive improvements, but their effectiveness varied across stocks.

## Project Structure

- `data_collection.py` - Historical stock data collection
- `preprocessing.py` - Data preprocessing and feature engineering
- `preprocessing_v1.py` - Initial preprocessing implementation
- `model.py` - Machine learning model training
- `evaluation.py` - Model performance evaluation
- `main.py` - Multi-stock experimental pipeline
- `visualization.py` - Performance visualization
- `graphs/` - Experimental charts
- `requirements.txt` - Project dependencies
- CSV files - Experimental results

## Installation

Clone the repository:

```bash
git clone https://github.com/Aron0519/stock-price-prediction.git
cd stock-price-prediction
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the multi-stock evaluation:

```bash
python main.py
```

Generate performance visualizations:

```bash
python visualization.py
```

## Future Improvements

- Hyperparameter optimization
- Walk-forward validation
- Financial news sentiment analysis
- Additional technical indicators
- Comparison with alternative machine learning algorithms

## Author

Aron Mezretab

Computer Science | Georgia State University

## Disclaimer

This project was developed for academic research and educational purposes. It is not intended to provide financial or investment advice.