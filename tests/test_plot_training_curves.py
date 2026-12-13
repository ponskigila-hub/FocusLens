from scripts.plot_training_curves import curves


def test_best_epoch_follows_validation_macro_f1_not_train():
    def row(epoch, train_f1, val_f1):
        metrics = lambda f1: {"loss": 1.0, "macro_f1": f1}
        return {"epoch": epoch, "train": metrics(train_f1), "validation": metrics(val_f1)}

    epochs, series, best_epoch, best_f1 = curves({"history": [row(1, 0.2, 0.3), row(2, 0.9, 0.25)]})
    assert epochs == [1, 2]
    assert series["train_macro_f1"] == [0.2, 0.9]
    assert (best_epoch, best_f1) == (1, 0.3)
