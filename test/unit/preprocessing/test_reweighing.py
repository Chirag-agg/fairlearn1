import pandas as pd
import numpy as np
from fairlearn.preprocessing.reweighing import Reweighing

def test_reweighing_basic():
    # Sample data
    data = pd.DataFrame({
        'age': np.random.randint(20, 60, size=50),
        'income': np.random.randint(30000, 120000, size=50),
        'gender': np.random.choice([0, 1], size=50)
    })
    target = pd.Series(np.random.choice([0, 1], size=50))

    # Fit reweighing
    rw = Reweighing(sensitive_features='gender')
    rw.fit(data, target)
    X_transformed, y_transformed, sample_weights = rw.transform(data, target)

    # Assertions
    assert len(sample_weights) == len(target)
    assert np.all(sample_weights > 0), "All weights should be positive"
