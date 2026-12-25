def gradient_descent(x, y, w_in, alpha, num_iters, eps, cost_function, gradient_function):
    """
    Performs gradient descent to fit parameters. Updates model parameters
    by taking num_iters gradient steps with learning rate alpha 

    Args:
        x (ndarray (m,))    : Data, m examples
        y (ndarray (m,))    : Target values
        w_in (ndarray)      : Initial values of model parameters
        alpha (float)       : Learning Rate
        num_iters (int)     : Number of iterations to run gradient descent
        cost_function       : Function to call to produce cost
        gradient_function   : Function to call to produce gradient
    
    Returns:
        w: Updated value of model parameters
    """

    w = w_in
    for _ in range(num_iters):
        # Calculate the gradient and update the parameters
        dj_dw = gradient_function(x, y, w)

        # Update Parameters
        for j in range(len(w)):
            w[j] = w[j] - alpha * dj_dw[j]

    return w
