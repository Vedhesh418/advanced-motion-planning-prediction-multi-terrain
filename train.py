import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils import MotionDataset
from models.transformer_model import TransformerPredictor

# Hyperparameters
seq_len = 5
pred_len = 2
batch_size = 1
num_epochs = 20
learning_rate = 0.001

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# Dataset & DataLoader
dataset = MotionDataset('data/better_mock_normalized.csv', seq_len=seq_len, pred_len=pred_len)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model (Transformer)
model = TransformerPredictor(input_dim=4, hidden_dim=64, num_heads=4,
                             num_layers=2, output_dim=2, pred_len=pred_len).to(device)

# Loss & Optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

# Save trained model
torch.save(model.state_dict(), 'models/transformer_motion_model.pth')

print("✅ Model saved to models/transformer_motion_model.pth")
