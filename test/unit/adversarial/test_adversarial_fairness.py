import pandas as pd
import numpy as np
from fairlearn.adversarial import AdversarialFairness

def test_basic_fit_predict():
    data = pd.DataFrame({
        'age': np.random.randint(20, 60, size=50),
        'income': np.random.randint(30000, 120000, size=50)
    })
    target = pd.Series(np.random.choice([0, 1], size=50))
    
    model = AdversarialFairness(lambda_fairness=0.5)
    model.fit(data, target, epochs=2, batch_size=16)
    preds = model.predict(data)
    
    assert len(preds) == len(target)
    assert set(np.unique(preds)).issubset({0, 1})
