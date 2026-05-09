import shap


class ShapExplainer:

    def __init__(self, model):
        self.explainer = shap.Explainer(model)

    def explain(self, data):
        shap_values = self.explainer(data)
        return shap_values