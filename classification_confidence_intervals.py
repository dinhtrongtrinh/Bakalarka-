"""Společný výpočet 95% intervalů pro klasifikační experimenty."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


N_RESAMPLES = 2000
RANDOM_SEED = 42


def bootstrap_intervals(true_intents, predicted_intents):
    if len(true_intents) == 0 or len(true_intents) != len(predicted_intents):
        raise ValueError("Potřebujeme stejně dlouhé neprázdné seznamy správných a předpovězených intentů.")

    # Každému intentu dáme číslo. Výpočet ve smyčce je pak rychlejší.
    intents = sorted(set(true_intents) | set(predicted_intents))
    intent_to_id = {intent: index for index, intent in enumerate(intents)}
    y_true = np.array([intent_to_id[intent] for intent in true_intents])
    y_pred = np.array([intent_to_id[intent] for intent in predicted_intents])
    labels = np.arange(len(intents))

    # Hlavní skóre spočítáme na celé původní testovací sadě.
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)

    rng = np.random.default_rng(RANDOM_SEED)
    bootstrap_accuracies = []
    bootstrap_macro_f1s = []
    for _ in range(N_RESAMPLES):
        # Losujeme stejně řádků, kolik má původní test. Losujeme s vracením,
        # takže stejný řádek může padnout víckrát. Správný a předpovězený
        # intent bereme vždy ze stejného řádku.
        indices = rng.choice(len(y_true), size=len(y_true), replace=True)
        sampled_true = y_true[indices]
        sampled_pred = y_pred[indices]
        correct = sampled_true == sampled_pred
        bootstrap_accuracies.append(correct.mean())

        # F1 pro třídu je 2 × správné předpovědi / (skutečný + předpovězený počet).
        # Třída chybějící v obou seznamech dostane F1 = 0, stejně jako u zero_division=0.
        correct_counts = np.bincount(sampled_true[correct], minlength=len(labels))
        total_counts = (
            np.bincount(sampled_true, minlength=len(labels))
            + np.bincount(sampled_pred, minlength=len(labels))
        )
        class_f1 = np.divide(2 * correct_counts, total_counts, out=np.zeros(len(labels)), where=total_counts != 0)
        bootstrap_macro_f1s.append(class_f1.mean())

    # Percentily nechají mezi dolní a horní mezí prostředních 95 % výsledků.
    accuracy_low, accuracy_high = np.percentile(bootstrap_accuracies, [2.5, 97.5])
    f1_low, f1_high = np.percentile(bootstrap_macro_f1s, [2.5, 97.5])
    return {
        "test_samples": len(y_true),
        "test_accuracy": accuracy,
        "test_accuracy_ci_95_low": accuracy_low,
        "test_accuracy_ci_95_high": accuracy_high,
        "test_macro_f1": macro_f1,
        "test_macro_f1_ci_95_low": f1_low,
        "test_macro_f1_ci_95_high": f1_high,
        "bootstrap_resamples": N_RESAMPLES,
        "bootstrap_seed": RANDOM_SEED,
    }
