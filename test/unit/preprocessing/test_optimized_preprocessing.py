import pandas as pd
import numpy as np
from fairlearn.preprocessing.optimized_preprocessing import OptimizedPreprocessing
from sklearn.linear_model import LogisticRegression

def test_optimized_preprocessing_basic():
    X = pd.DataFrame({
        'feature': np.random.rand(50),
        'gender': np.random.choice([0,1], size=50)
    })
    y = pd.Series(np.random.choice([0,1], size=50))

    opp = OptimizedPreprocessing(constraints="demographic_parity", distortion_limit=0.05)
    X_transformed = opp.fit_transform(X[['feature']], y, sensitive_features=X['gender'])
    
    assert X_transformed.shape == X[['feature']].shape
