import torch
from .models import GeneINR

def sample_points(
    model: GeneINR,
    xyz: torch.Tensor,
    batch_size: int = 4096,
    output_mode: str = "detection_weighted",
) -> dict:
    """Sample gene expression and optional categorical labels at 3D coordinates.

    ``output_mode`` selects the expression returned when dropout is enabled:
    ``"detection_weighted"`` (default) multiplies expression by 1 - dropout probability,
    ``"mask"`` applies a hard threshold at dropout probability 0.5, and
    ``"raw"`` returns softplus expression without masking or weighting.
    If dropout is disabled, all modes return the unweighted expression.
    """
    model.eval()
    if output_mode not in {"mask", "raw", "detection_weighted"}:
        raise ValueError(f"Unknown output_mode: {output_mode}")
    shape = xyz.shape[:-1]
    xyz_flat = xyz.view(-1, 3)

    v = torch.empty(xyz_flat.shape[0], model.n_genes, dtype=torch.float32, device=xyz.device)
    # If dropout prediction is enabled, also allocate a tensor for probabilities
    dropout_probs_tensor = None
    if not model.args.no_dropout:
        dropout_probs_tensor = torch.empty(xyz_flat.shape[0], model.n_genes, dtype=torch.float32, device=xyz.device)

    
    with torch.no_grad():
        for i in range(0, xyz_flat.shape[0], batch_size):
            s = slice(i, i + batch_size)
            xyz_batch = xyz_flat[s]

            # --- Inference with Dropout Logic ---
            # 1. Get raw model output
            results = model(xyz_batch[:, None])

            # 2. Get predicted expression values
            v_pred = results[0].squeeze(1) # remove n_samples dimension

            if not model.args.no_dropout:
                # 3. Get dropout probabilities
                dropout_logits = results[1].squeeze(1)
                dropout_prob = torch.sigmoid(dropout_logits)
                dropout_probs_tensor[s] = dropout_prob

                if output_mode == "mask":
                    v_batch = v_pred * (dropout_prob < 0.5)
                elif output_mode == "detection_weighted":
                    v_batch = v_pred * (1.0 - dropout_prob)
                else:
                    v_batch = v_pred
            else:
                v_batch = v_pred

            v[s] = v_batch

        output = {"expression": v.view(*shape, model.n_genes)}
        if dropout_probs_tensor is not None:
            output["dropout_prob"] = dropout_probs_tensor.view(*shape, model.n_genes)

    annotator = getattr(model, 'annotator', None)
    if annotator is not None:
        output["labels"] = annotator.predict(xyz_flat.cpu().numpy())

    return output