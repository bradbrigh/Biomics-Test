import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pickle
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


data = load_breast_cancer()

X = data.data
y = data.target

feature_names = list(data.feature_names)

# Splitting into test and train, 20/80 split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42 
)

# Scaling for nerual networks

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Using matrix tensors

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# Constructing the neural network

class BreastCancerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)


model = BreastCancerModel()

# Ensuring attempt accuracy increases

loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop

for epoch in range(300):
    predictions = model(X_train)
    loss = loss_function(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    test_outputs = model(X_test)
    predicted_classes = torch.argmax(test_outputs, dim=1)
    accuracy = (predicted_classes == y_test).float().mean()

print("Test accuracy:", accuracy.item())

# Saving the instance

torch.save(model.state_dict(), "breast_cancer_model.pth")

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print("Model, scaler and feature names saved.")