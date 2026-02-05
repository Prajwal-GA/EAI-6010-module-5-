import torch
from torch import nn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Bike Demand Prediction Service")

class LSTMModel(nn.Module):
    def __init__(self, input_size=3, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

model = LSTMModel()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

class PredictionInput(BaseModel):
    sequence: list

@app.post("/predict")
def predict(data: PredictionInput):
    x = torch.tensor(data.sequence, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        prediction = model(x).item()
    return {"predicted_demand": round(prediction)}
