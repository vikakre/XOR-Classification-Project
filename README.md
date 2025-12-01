This project implements a manual Logistic Regression model using fundamental Python and NumPy operations to solve the classic non-linearly separable XOR (Exclusive OR) classification problem
The key insight demonstrated by this code is the use of Feature Engineering (input transformation) to make the dataset linearly separable, allowing a single-layer model to find a solution

The XOR Problem: The XOR function is famously the simplest function that a standard single-layer perceptron (or linear classifier) cannot solve because the positive (1) and negative (0) classes cannot be separated by a single straight line in the original 2D input space

Solution: To allow the linear model to classify the data, the original 2-dimensional input (x_1, x_2) is transformed into a 3-dimensional space using a new feature, x_3 = x_1*x_2

Running code:
1. Ensure you have NumPy installed (pip install numpy).
2. Run the Python script: python xor_classification.py
The output will show the convergence of the model, printing the final weights, the prediction probability (y) and average loss from the last 10 training steps
