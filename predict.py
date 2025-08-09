import torch
import numpy as np
import matplotlib.pyplot as plt
from models.transformer_model import TransformerPredictor

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Transformer model
pred_len = 2
model = TransformerPredictor(input_dim=4, hidden_dim=64, num_heads=4,
                             num_layers=2, output_dim=2, pred_len=pred_len).to(device)

model.load_state_dict(torch.load('models/transformer_motion_model.pth', map_location=device))
model.eval()

# Dummy input
dummy_input = np.array([[  
    [1.0, 1.0, 0.4, 0.2],
    [1.4, 1.2, 0.4, 0.2],
    [1.8, 1.4, 0.4, 0.2],
    [2.2, 1.6, 0.4, 0.2],
    [2.6, 1.8, 0.4, 0.2]
]])
input_tensor = torch.tensor(dummy_input, dtype=torch.float32).to(device)

# Predict
with torch.no_grad():
    predicted = model(input_tensor)
    predicted_np = predicted.cpu().numpy()
    print("🔮 Predicted future positions:\n", predicted_np)

# Ground truth for visualization
ground_truth = np.array([[3.0, 2.0], [3.4, 2.2]])

# Plot
plt.plot(ground_truth[:, 0], ground_truth[:, 1], 'bo-', label='Ground Truth (x, y)')
plt.plot(predicted_np[0, :, 0], predicted_np[0, :, 1], 'ro--', label='Predicted (x, y)')
plt.title("Sample Trajectory Prediction (Transformer)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.axis("equal")
plt.tight_layout()
plt.show()
