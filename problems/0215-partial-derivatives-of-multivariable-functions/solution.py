import numpy as np

def compute_partial_derivatives(func_name: str, point: tuple[float, ...]) -> tuple[float, ...]:
    """
    Compute partial derivatives of multivariable functions.
    
    Args:
        func_name: Function identifier
            'poly2d': f(x,y) = x²y + xy²
            'exp_sum': f(x,y) = e^(x+y)
            'product_sin': f(x,y) = x·sin(y)
            'poly3d': f(x,y,z) = x²y + yz²
            'squared_error': f(x,y) = (x-y)²
        point: Point (x, y) or (x, y, z) at which to evaluate
    
    Returns:
        Tuple of partial derivatives (∂f/∂x, ∂f/∂y, ...) at point
    """
    # Your code here
    if func_name == 'poly2d':
        p1,p2 = point
        x = 2*p1*p2 + p2**2
        y = p1**2 + 2*p1*p2

        return tuple([x,y])

    if func_name == 'exp_sum':
        p1,p2 = point
        x = y = np.exp(p1+p2)

        return tuple([x,y])

    if func_name == 'product_sin':
        p1,p2 = point        
        x = np.sin(p2)
        y = p1 * np.cos(p2)

        return tuple([x,y])

    if func_name == 'poly3d':
        p1,p2,p3 = point
        x = 2*p1*p2
        y = p1**2 + p3**2
        z = 2*p2*p3

        return tuple([x,y,z])
    
    if func_name == 'squared_error':
        p1, p2 = point
        x = 2 * p1 - 2 * p2
        y = -2 * p1 + 2 * p2

        return tuple([x,y])




    