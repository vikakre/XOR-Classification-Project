# -*- coding: utf-8 -*-
"""
Created on Sat Feb 15 08:48:06 2025

@author: vikre
"""

import numpy as np

#%%

# Define sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

#%% Initialize

# XOR dataset (transformed)
X = np.array([
    [0, 0, 0],  # ψ1(x), ψ2(x), ψ3(x)
    [0, 1, 0],
    [1, 0, 0],
    [1, 1, 1]
])
t = np.array([0, 1, 1, 0])  # Labels

# Initialize weights
w = np.array([-0.6, 2, 1.2, -2.8])  # [w0, w1, w2, w3]
alpha = 0.1  # Learning rate
epochs = 1000  # Training iterations
history = []  # Store last 10 updates

#%% Training loop

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(X)):
        # Compute weighted sum (z)
        z = w[0] + np.dot(w[1:], X[i])
        
        # Compute sigmoid output (y)
        y = sigmoid(z)
        
        # Compute loss
        loss = - (t[i] * np.log(y) + (1 - t[i]) * np.log(1 - y))
        total_loss += loss

        # Compute gradient
        gradient = (y - t[i]) * np.insert(X[i], 0, 1)  # Insert 1 for w0
        
        # Update weights
        w -= alpha * gradient

    # Store last 10 updates
    if epoch >= epochs - 10:
        history.append((z, y, total_loss / len(X)))
        
#%% Print Results

# Print last 10 updates
print("Last 10 Updates (z, y, Loss):")
for i, (z, y, loss) in enumerate(history):
    print(f"Step {epochs - 10 + i + 1}: z={z:.4f}, y={y:.4f}, Loss={loss:.4f}")

# Final trained weights
print("\nFinal weights:", w)