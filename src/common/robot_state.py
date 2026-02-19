import numpy as np
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class RobotState:
    """
    Robot state (x, y, theta) with optional covariance for EKF.
    """
    x: float
    y: float
    theta: float  # heading in radians
    v: float = 0.0
    omega: float = 0.0
    
    # Covariance matrix (3x3) for [x, y, theta]
    # Initialize to zero (perfect certainty) if not provided
    covariance: Optional[np.ndarray] = field(default=None)

    def __post_init__(self):
        if self.covariance is None:
            self.covariance = np.zeros((3, 3))

    def copy(self):
        s = RobotState(self.x, self.y, self.theta, self.v, self.omega)
        if self.covariance is not None:
            s.covariance = self.covariance.copy()
        return s

    def __repr__(self):
        return f"State(x={self.x:.3f}, y={self.y:.3f}, θ={np.degrees(self.theta):.1f}°, v={self.v:.2f})"
