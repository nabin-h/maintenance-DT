def evaluate_without_dropout(model, evaluator, **kwargs):
    """Call an evaluator in eval mode and restore the model's prior mode."""
    was_training = model.training
    model.eval()
    try:
        return evaluator(model=model, **kwargs)
    finally:
        model.train(was_training)
