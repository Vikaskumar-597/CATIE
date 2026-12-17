import numpy as np


def explain_prediction(model, scaled_features, feature_names, device=None):
    """Use SHAP KernelExplainer when available; label fallback honestly."""
    row = np.asarray(scaled_features, dtype=np.float32).reshape(1, -1)
    try:
        import shap
        import torch
        model_device = device or next(model.parameters()).device
        background = np.zeros((1, row.shape[1]), dtype=np.float32)

        def predict_fn(data):
            tensor = torch.tensor(np.asarray(data, dtype=np.float32), device=model_device)
            model.eval()
            with torch.no_grad():
                return torch.softmax(model(tensor), dim=1).cpu().numpy()

        explainer = shap.KernelExplainer(predict_fn, background)
        values = explainer.shap_values(row, nsamples=50)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim > 1:
            values = values.reshape(-1, values.shape[-1])[0]
        pairs = list(zip(feature_names, values.tolist()))
        return sorted(pairs, key=lambda item: abs(item[1]), reverse=True), "SHAP"
    except Exception:
        # Magnitudes are not SHAP values. Do not label this fallback as SHAP.
        pairs = list(zip(feature_names, row.flatten().tolist()))
        return sorted(pairs, key=lambda item: abs(item[1]), reverse=True), "Scaled-feature fallback (not SHAP)"
