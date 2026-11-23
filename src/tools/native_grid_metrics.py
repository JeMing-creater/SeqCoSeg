"""Model-independent three-modality scoring on unchanged native label grids."""
import numpy as np

from tools.physical_grid_logits import resample_logits_to_grid


MODALITIES = ('T1', 'T1+C', 'T2')
EPSILON = 1e-8


def native_grid_scores(logits, source_affine, labels, label_affines, include_hd95=False):
    """Map continuous CXYZ logits, then score each original binary mask.

    Each modality may have a different native shape and affine. References are
    never resized or modified. Zero logit is foreground (probability >=0.5);
    outside the prediction FOV is background. Empty prediction and target yield
    Dice1, precision0 and undefined recall, matching the legacy count convention.
    This function evaluates predictions; it does not define input FOV from GT.
    """
    logits = np.asarray(logits)
    if (logits.ndim != 4 or logits.shape[0] != 3 or min(logits.shape) < 1
            or not np.issubdtype(logits.dtype, np.floating) or not np.isfinite(logits).all()):
        raise ValueError('expected finite floating three-channel CXYZ logits')
    if set(labels) != set(MODALITIES) or set(label_affines) != set(MODALITIES):
        raise ValueError('expected exactly the three modalities T1,T1+C,T2')
    targets = {}
    for modality in MODALITIES:
        target = np.asarray(labels[modality])
        numeric = np.issubdtype(target.dtype, np.number) or target.dtype == np.bool_
        if (target.ndim != 3 or min(target.shape) < 1 or not numeric
                or not np.isfinite(target).all() or not np.isin(target, [0, 1]).all()):
            raise ValueError(f'{modality}: expected a finite binary 3D native mask')
        targets[modality] = target
    result = {'score_space': 'native_label_grid'}
    scores = []
    for channel, modality in enumerate(MODALITIES):
        target = targets[modality]
        mapped = resample_logits_to_grid(logits[channel:channel+1], source_affine,
                                         target.shape, label_affines[modality])[0]
        prediction = mapped >= 0
        truth = target == 1
        tp = int(np.count_nonzero(prediction & truth))
        predicted = int(np.count_nonzero(prediction))
        expected = int(np.count_nonzero(truth))
        score = (2.0*tp+EPSILON)/(predicted+expected+EPSILON)
        fields = dict(tp=tp, fp=predicted-tp, fn=expected-tp,
                      predicted_voxels=predicted, target_voxels=expected,
                      dice=score, precision=tp/predicted if predicted else 0.0,
                      recall=tp/expected if expected else None)
        if include_hd95:
            from tools.native_surface_metrics import surface_hd95
            fields.update(surface_hd95(prediction, truth, label_affines[modality]))
        result.update({f'{key}_{modality}': value for key, value in fields.items()})
        scores.append(score)
    result['mean_dice'] = float(np.mean(scores))
    return result
