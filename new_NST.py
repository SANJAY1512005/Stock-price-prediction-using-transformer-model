"""
Non-Stationary Transformer – Real Stock Forecasting + Future Prediction
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import matplotlib.pyplot as plt

# =========================
# Data Loading
# =========================
def load_stock_data(ticker="AAPL", period="2y"):
    data = yf.download(ticker, period=period)
    data.dropna(inplace=True)
    close_prices = data["Close"].values.reshape(-1, 1)
    return close_prices

# =========================
# Dataset Class
# =========================
class StockDataset(Dataset):
    def __init__(self, series, time_step=30):
        X, y = [], []
        for i in range(len(series) - time_step):
            X.append(series[i:i + time_step])
            y.append(series[i + time_step])
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# =========================
# Non-Stationary Transformer
# =========================
class NonStationaryTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.input_projection(x)
        x = self.transformer(x)
        out = self.regressor(x[:, -1, :])
        return out

# =========================
# Main Function
# =========================
def main():
    # 1️⃣ Load Real Data
    prices = load_stock_data("AAPL", period="2y")
    print(f"Data shape: {prices.shape}")


    # 2️⃣ Normalize
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(prices)

    # 3️⃣ Dataset
    time_step = 30
    dataset = StockDataset(scaled_prices, time_step)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


    print("Total samples:", len(dataset))
    print("Shape of one input (X):", dataset[0][0].shape)
    print("Shape of one output (y):", dataset[0][1].shape)

    # Display a few examples
    for i in range(3):
        X_sample, y_sample = dataset[i]
        print(f"\nSample {i+1}:")
        print("X (input sequence):", X_sample.flatten().numpy())
        print("y (target):", y_sample.item())

        
    # 4️⃣ Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NonStationaryTransformer().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 5️⃣ Training
    epochs = 20
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.6f}")

    # 6️⃣ Evaluation
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch)
            predictions.extend(preds.cpu().numpy())
            actuals.extend(y_batch.cpu().numpy())

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
    actuals = scaler.inverse_transform(np.array(actuals).reshape(-1, 1))

    # 7️⃣ Future Forecasting (Next 30 Days)
    last_sequence = scaled_prices[-time_step:].reshape(1, time_step, 1)
    future_preds = []

    model.eval()
    with torch.no_grad():
        for _ in range(30):  # predict 30 days ahead
            inp = torch.tensor(last_sequence, dtype=torch.float32).to(device)
            pred = model(inp)
            future_preds.append(pred.item())
            # Append new pred and slide window
            new_input = np.append(last_sequence[0, 1:, 0], pred.item())
            last_sequence = new_input.reshape(1, time_step, 1)

    future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))

    # 8️⃣ Plot Results
    plt.figure(figsize=(14, 7))
    plt.plot(prices, label="Historical Data", color="blue")
    plt.plot(range(len(prices), len(prices) + len(future_preds)), future_preds, 
             label="Future Prediction (30 days)", color="red", linestyle="--")
    plt.title("Non-Stationary Transformer – AAPL Stock Forecast (Future 30 Days)")
    plt.xlabel("Time")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()

