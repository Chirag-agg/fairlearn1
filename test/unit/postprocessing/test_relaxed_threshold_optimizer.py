import numpy as np
import pandas as pd
from fairlearn.postprocessing.relaxed_threshold_optimizer import RelaxedThresholdOptimizer
from sklearn.linear_model import LogisticRegression

def test_relaxed_threshold_optimizer_basic():
    # Sample data
    X = pd.DataFrame({
        'feature': np.random.rand(50),
        'gender': np.random.choice([0,1], size=50)
    })
    y = pd.Series(np.random.choice([0,1], size=50))
    
    # Fit relaxed optimizer
    clf = LogisticRegression()
    rto = RelaxedThresholdOptimizer(estimator=clf, constraints="equalized_odds", tolerance=0.05)
    rto.fit(X[['feature']], y, sensitive_features=X['gender'])
    
    preds = rto.predict(X[['feature']])
    
    # Assertions
    assert len(preds) == len(y)
    assert set(np.unique(preds)).issubset({0,1})
