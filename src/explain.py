import shap
from lime.lime_tabular import LimeTabularExplainer

def shap_explain(model, X):
    explainer = shap.Explainer(model)
    shap_values = explainer(X)
    shap.plots.bar(shap_values)

def lime_explain(model, X):
    explainer = LimeTabularExplainer(X.values)
    exp = explainer.explain_instance(X.iloc[0].values, model.predict_proba)
    exp.show_in_notebook()