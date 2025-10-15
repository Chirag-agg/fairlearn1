import pandas as pd
import numpy as np
from fairlearn.preprocessing.learning_fair_representations import LearningFairRepresentations

def test_lfr_basic():
    X = pd.DataFrame({
        'feature1': np.random.rand(50),
        'feature2': np.random.rand(50),
        'gender': np.random.choice([0,1], size=50)
    })
    y = pd.Series(np.random.choice([0,1], size=50))

    lfr = LearningFairRepresentations(k=5, max_iter=10)
    X_transformed = lfr.fit_transform(X[['feature1', 'feature2']], y, sensitive_features=X['gender'])
    
    assert X_transformed.shape[0] == X.shape[0]
