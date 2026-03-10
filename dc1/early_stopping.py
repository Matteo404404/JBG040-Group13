import torch


class EarlyStopping:
    """
    Monitors macro F1-score and halts training when improvement stalls.
    Saves best model weights in memory to restore after convergence.
    """
    def __init__(self, patience: int = 5, delta: float = 0.001):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_weights = None

    def __call__(self, score: float, model: torch.nn.Module) -> None:
        if self.best_score is None:
            self.best_score = score
            self._save(model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"  EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save(model)
            self.counter = 0

    def _save(self, model: torch.nn.Module) -> None:
        self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    def restore(self, model: torch.nn.Module) -> None:
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            print(f"  Restored best weights (F1: {self.best_score:.4f})")