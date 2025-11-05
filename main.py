import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import string

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import LeaveOneOut
from sklearn.base import clone
from sklearn.decomposition import PCA

plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["figure.labelweight"] = "bold"
plt.rcParams["axes.linewidth"] = 2


def main():

    # If does not exists, create results directory
    if not os.path.exists("results"):
        os.makedirs("results")

    # Load data
    kraken = pd.read_csv("data/dft_kraken.csv")
    X_kraken = kraken.drop(columns=["molecule_id", "smiles"]).dropna()

    df_1 = pd.read_csv(f"data/kraken_dft_aryl_5_y.csv")
    df_2 = pd.read_csv(f"data/kraken_dft_aryl_6_y.csv")

    # Get training SMILES
    train_smiles = df_2[df_2["yield"] != 0]["smiles"]

    # Find entries in df_2 that are not in df_1
    entries_diff = df_2[~df_2["molecule_id"].isin(df_1["molecule_id"])]

    # Prepare training and test sets, drop data points with 0% yield in training set, normalize yields
    X_train = df_1[df_1["yield"] != 0].drop(columns=["molecule_id", "smiles", "yield"])
    y_train = df_1[df_1["yield"] != 0]["yield"] / 100

    X_test = entries_diff.drop(columns=["molecule_id", "smiles", "yield"])
    y_test = entries_diff["yield"] / 100

    X_full = df_2[df_2["yield"] != 0].drop(columns=["molecule_id", "smiles", "yield"])
    y_full = df_2[df_2["yield"] != 0]["yield"] / 100

    base_estimator = make_pipeline(StandardScaler(), BayesianRidge())

    mlr_pipe = make_pipeline(
        StandardScaler(),
        SequentialFeatureSelector(
            estimator=clone(base_estimator),
            n_features_to_select="auto",
            tol=1e-3,
            direction="forward",
            scoring="neg_mean_squared_error",
            cv=LeaveOneOut(),
            n_jobs=-1,
        ),
        BayesianRidge(compute_score=True),
    )

    pca_pipe = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=42))

    # Run retro experiment
    retro_experiment(
        X_kraken, X_train, y_train, X_test, y_test, X_full, y_full, mlr_pipe, pca_pipe
    )
    # Run prosp experiment
    prosp_experiment(
        kraken,
        X_kraken,
        X_train,
        y_train,
        X_test,
        y_test,
        X_full,
        y_full,
        mlr_pipe,
        pca_pipe,
        train_smiles,
    )


def retro_experiment(
    X_kraken, X_train, y_train, X_test, y_test, X_full, y_full, mlr_pipe, pca_pipe
):

    mlr_pipe = clone(mlr_pipe)
    pca_pipe = clone(pca_pipe)

    # Retro MLR, fit and predict
    retro_mlr = mlr_pipe.fit(X_train, y_train)
    retro_mlr_mask = mlr_pipe[1].get_support()
    retro_mlr_coefs = mlr_pipe[-1].coef_
    retro_mlr_pred_train, retro_mlr_pred_train_si = mlr_pipe.predict(
        X_train, return_std=True
    )
    retro_mlr_pred_test, retro_mlr_pred_test_si = mlr_pipe.predict(
        X_test, return_std=True
    )

    # Retro PCA, fit and transform
    retro_pca_sub_kraken = pca_pipe.fit_transform(X_kraken.iloc[:, retro_mlr_mask])
    retro_pca_sub_train = pca_pipe.transform(X_train.iloc[:, retro_mlr_mask])
    retro_pca_sub_test = pca_pipe.transform(X_test.iloc[:, retro_mlr_mask])
    retro_pca_sub_full = pca_pipe.transform(X_full.iloc[:, retro_mlr_mask])
    retro_explained_variance_sub = pca_pipe.named_steps["pca"].explained_variance_ratio_

    # Retro PCA full, fit and transform
    retro_pca_full_kraken = pca_pipe.fit_transform(X_kraken)
    retro_pca_full_train = pca_pipe.transform(X_train)
    retro_pca_full_test = pca_pipe.transform(X_test)
    retro_pca_full_full = pca_pipe.transform(X_full)
    retro_explained_variance_full = pca_pipe.named_steps[
        "pca"
    ].explained_variance_ratio_

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Scatter plot "a": True vs Predicted for MLR
    axes[0].plot([0, 50], [0, 50], color="black", linestyle="--", zorder=-1)
    # axes[0].scatter(y_train * 100, retro_mlr_pred_train * 100, c="#F39869", label="Train", marker="o")
    axes[0].errorbar(
        y_train * 100,
        retro_mlr_pred_train * 100,
        yerr=retro_mlr_pred_train_si * 100,
        fmt="o",
        ecolor="#F39869",
        color="#F39869",
        capsize=2,
    )

    # axes[0].scatter(y_test * 100, retro_mlr_pred_test * 100, c="#B51F1F", label="Test", marker="X")
    axes[0].errorbar(
        y_test * 100,
        retro_mlr_pred_test * 100,
        yerr=retro_mlr_pred_test_si * 100,
        fmt="X",
        ecolor="#B51F1F",
        color="#B51F1F",
        capsize=2,
        zorder=3,
    )

    axes[0].set_xlabel("True Yield (%)")
    axes[0].set_ylabel("Predicted Yield (%)")
    axes[0].set_title("a", fontweight="bold", loc="left")
    # axes[0].legend()

    # Scatter plot "b": PCA of the feature subset
    axes[1].scatter(
        retro_pca_sub_kraken[:, 0],
        retro_pca_sub_kraken[:, 1],
        c="#007480",
        label="Kraken",
        marker="s",
        alpha=0.5,
    )
    axes[1].scatter(
        retro_pca_sub_train[:, 0],
        retro_pca_sub_train[:, 1],
        c="#F39869",
        label="Train",
        marker="o",
    )
    axes[1].scatter(
        retro_pca_sub_test[:, 0],
        retro_pca_sub_test[:, 1],
        c="#B51F1F",
        label="Test",
        marker="X",
    )
    axes[1].set_xlabel(f"PC1 ({retro_explained_variance_sub[0]:.2%})")
    axes[1].set_ylabel(f"PC2 ({retro_explained_variance_sub[1]:.2%})")
    axes[1].set_title("b", fontweight="bold", loc="left")
    axes[1].legend()

    # Scatter plot "c": PCA of the full feature set
    axes[2].scatter(
        retro_pca_full_kraken[:, 0],
        retro_pca_full_kraken[:, 1],
        c="#007480",
        label="Kraken",
        marker="s",
        alpha=0.5,
    )
    axes[2].scatter(
        retro_pca_full_train[:, 0],
        retro_pca_full_train[:, 1],
        c="#F39869",
        label="Train",
        marker="o",
    )
    axes[2].scatter(
        retro_pca_full_test[:, 0],
        retro_pca_full_test[:, 1],
        c="#B51F1F",
        label="Test",
        marker="X",
    )
    axes[2].set_xlabel(f"PC1 ({retro_explained_variance_full[0]:.2%})")
    axes[2].set_ylabel(f"PC2 ({retro_explained_variance_full[1]:.2%})")
    axes[2].set_title("c", fontweight="bold", loc="left")
    axes[2].legend()

    # Adjust layout
    fig.tight_layout()
    # plt.savefig("results/carboether_v1.png", dpi=300, bbox_inches='tight')
    fig.savefig("results/carboether_step1_v1.svg", bbox_inches="tight")
    print("Figures saved to results/carboether_step1_v1.svg")

    train_mae = np.mean(np.abs(retro_mlr_pred_train - y_train))
    test_mae = np.mean(np.abs(retro_mlr_pred_test - y_test))

    # Save stats to a text file
    with open("results/carboether_step1_stats.txt", "w") as f:
        f.write(f"Number of training samples: {X_train.shape[0]}\n")
        f.write(f"Number of test samples: {X_test.shape[0]}\n")
        f.write(f"Retro MLR Train MAE: {train_mae:.4f}\n")
        f.write(f"Retro MLR Test MAE: {test_mae:.4f}\n")
        f.write(f"Number of selected features: {np.sum(retro_mlr_mask)}\n")
        f.write(f"Selected features: {X_kraken.columns[retro_mlr_mask].tolist()}\n")
        f.write(f"Selected features coefficients: {retro_mlr_coefs.tolist()}\n")
        f.write(f"Intercept: {mlr_pipe[-1].intercept_}\n")

    print("Stats saved to results/carboether_step1_stats.txt")


def prosp_experiment(
    kraken,
    X_kraken,
    X_train,
    y_train,
    X_test,
    y_test,
    X_full,
    y_full,
    mlr_pipe,
    pca_pipe,
    train_smiles,
):
    mlr_pipe = clone(mlr_pipe)
    pca_pipe = clone(pca_pipe)

    # Prosp MLR, fit and predict
    prosp_mlr = mlr_pipe.fit(X_full, y_full)
    prosp_mlr_mask = mlr_pipe[1].get_support()
    prosp_mlr_coefs = mlr_pipe[-1].coef_
    prosp_mlr_pred_train, prosp_mlr_pred_train_si = mlr_pipe.predict(
        X_train, return_std=True
    )
    prosp_mlr_pred_test, prosp_mlr_pred_test_si = mlr_pipe.predict(
        X_test, return_std=True
    )
    prosp_mlr_pred_full, prosp_mlr_pred_full_si = mlr_pipe.predict(
        X_full, return_std=True
    )

    # Prosp PCA, fit and transform
    prosp_mlr_pred_kraken_mu, prosp_mlr_pred_kraken_si = mlr_pipe.predict(
        X_kraken, return_std=True
    )

    # Save Kraken predictions with uncertainties
    kraken_y = kraken.dropna().copy()
    kraken_y["pred_mu"] = prosp_mlr_pred_kraken_mu
    kraken_y["pred_si"] = prosp_mlr_pred_kraken_si

    # Get indices of top 10 predictions
    best_preds_idx = kraken_y.sort_values(by="pred_mu", ascending=False).head(10).index

    # Prosp PCA subset, fit and transform
    prosp_pca_sub_kraken = pca_pipe.fit_transform(X_kraken.iloc[:, prosp_mlr_mask])
    prosp_pca_sub_train = pca_pipe.transform(X_train.iloc[:, prosp_mlr_mask])
    prosp_pca_sub_test = pca_pipe.transform(X_test.iloc[:, prosp_mlr_mask])
    prosp_pca_sub_full = pca_pipe.transform(X_full.iloc[:, prosp_mlr_mask])
    prosp_explained_variance_sub = pca_pipe.named_steps["pca"].explained_variance_ratio_

    # Prosp PCA subset top predictions
    prosp_pca_sub_top = pca_pipe.transform(
        X_kraken.iloc[best_preds_idx, prosp_mlr_mask]
    )

    # Prosp PCA full, fit and transform
    prosp_pca_full_kraken = pca_pipe.fit_transform(X_kraken)
    prosp_pca_full_train = pca_pipe.transform(X_train)
    prosp_pca_full_test = pca_pipe.transform(X_test)
    prosp_pca_full_full = pca_pipe.transform(X_full)
    prosp_explained_variance_full = pca_pipe.named_steps[
        "pca"
    ].explained_variance_ratio_

    # Prosp PCA full top predictions
    prosp_pca_full_top = pca_pipe.transform(X_kraken.iloc[best_preds_idx, :])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Scatter plot "a": True vs Predicted for MLR
    axes[0].plot([0, 50], [0, 50], color="black", linestyle="--", zorder=-1)
    # axes[0].scatter(y_full * 100, prosp_mlr_pred_full * 100, c="#F39869", label="Train", marker="o")
    axes[0].errorbar(
        y_full * 100,
        prosp_mlr_pred_full * 100,
        yerr=prosp_mlr_pred_full_si * 100,
        fmt="o",
        ecolor="#F39869",
        color="#F39869",
        capsize=2,
    )
    axes[0].set_xlabel("True Yield (%)")
    axes[0].set_ylabel("Predicted Yield (%)")
    axes[0].set_title("a", fontweight="bold", loc="left")
    # axes[0].legend()

    # Scatter plot "b": PCA of the feature subset
    axes[1].scatter(
        prosp_pca_sub_kraken[:, 0],
        prosp_pca_sub_kraken[:, 1],
        c="#007480",
        label="Kraken",
        marker="s",
        alpha=0.5,
    )
    axes[1].scatter(
        prosp_pca_sub_full[:, 0],
        prosp_pca_sub_full[:, 1],
        c="#F39869",
        label="Train",
        marker="o",
    )
    axes[1].scatter(
        prosp_pca_sub_top[:, 0],
        prosp_pca_sub_top[:, 1],
        c="#b51f1f",
        label="Top 10",
        marker="X",
    )

    for i, value in enumerate(prosp_pca_sub_top):
        axes[1].text(
            prosp_pca_sub_top[i, 0] + 0.1,
            prosp_pca_sub_top[i, 1] + 0.1,
            string.ascii_lowercase[i],
            color="black",
        )

    axes[1].set_xlabel(f"PC1 ({prosp_explained_variance_sub[0]:.2%})")
    axes[1].set_ylabel(f"PC2 ({prosp_explained_variance_sub[1]:.2%})")
    axes[1].set_title("b", fontweight="bold", loc="left")
    axes[1].legend()

    # Scatter plot "c": PCA of the full feature set
    axes[2].scatter(
        prosp_pca_full_kraken[:, 0],
        prosp_pca_full_kraken[:, 1],
        c="#007480",
        label="Kraken",
        marker="s",
        alpha=0.5,
    )
    axes[2].scatter(
        prosp_pca_full_full[:, 0],
        prosp_pca_full_full[:, 1],
        c="#F39869",
        label="Train",
        marker="o",
    )
    axes[2].scatter(
        prosp_pca_full_top[:, 0],
        prosp_pca_full_top[:, 1],
        c="#b51f1f",
        label="Top 10",
        marker="X",
    )

    for i, value in enumerate(prosp_pca_full_top):
        axes[2].text(
            prosp_pca_full_top[i, 0] + 0.1,
            prosp_pca_full_top[i, 1] + 0.1,
            string.ascii_lowercase[i],
            color="black",
        )

    axes[2].set_xlabel(f"PC1 ({prosp_explained_variance_full[0]:.2%})")
    axes[2].set_ylabel(f"PC2 ({prosp_explained_variance_full[1]:.2%})")
    axes[2].set_title("c", fontweight="bold", loc="left")
    axes[2].legend()

    # Adjust layout
    fig.tight_layout()
    # plt.savefig("results/carboether_v2.png", dpi=300, bbox_inches='tight')
    fig.savefig("results/carboether_step2_v2.svg", bbox_inches="tight")
    print("Figures saved to results/carboether_step2_v2.svg")

    train_mae = np.mean(np.abs(prosp_mlr_pred_full - y_full))

    # Save stats to a text file
    with open("results/carboether_step2_stats.txt", "w") as f:
        f.write(f"Number of full samples: {X_full.shape[0]}\n")
        f.write(f"Prosp MLR Train MAE: {train_mae:.4f}\n")
        f.write(f"Number of selected features: {np.sum(prosp_mlr_mask)}\n")
        f.write(f"Selected features: {X_kraken.columns[prosp_mlr_mask].tolist()}\n")
        f.write(f"Selected features coefficients: {prosp_mlr_coefs.tolist()}\n")
        f.write(f"Intercept: {mlr_pipe[-1].intercept_}\n")
        f.write(f"Top 10 predicted molecules:\n")
        for idx in best_preds_idx:
            mol_id = kraken.iloc[idx]["molecule_id"]
            pred_mu = kraken_y.loc[idx, "pred_mu"]
            pred_si = kraken_y.loc[idx, "pred_si"]
            f.write(
                f"{mol_id}: Predicted Yield = {pred_mu*100:.2f}% ± {pred_si*100:.2f}%\n"
            )
    print("Stats saved to results/carboether_step2_stats.txt")

    kraken_y.iloc[best_preds_idx].to_csv(
        "results/carboether_top10_predictions.csv", index=False
    )
    print("Top 10 predictions saved to results/carboether_top10_predictions.csv")

    ### Contribution analysis ###
    if not os.path.exists("results/ce_figs"):
        os.makedirs("results/ce_figs")

    contribs = prosp_mlr[0].transform(X_full)[:, prosp_mlr_mask] * prosp_mlr_coefs

    waterfall_colors = ["#CAC7C7", "#FF0000", "#00A79F", "#B51F1F", "#007480"]
    labels = ["intercept"] + list(X_full.columns[prosp_mlr_mask])

    for value in range(len(contribs)):

        # value = 4

        fig, ax = plt.subplots(figsize=(2, 4))

        hl = 1  # head length

        bottom = prosp_mlr[-1].intercept_ * 100
        shift = 0

        arrow_0 = ax.arrow(
            shift,
            0.0,
            0,
            bottom - hl,
            width=1,
            head_width=1,
            head_length=hl,
            fc=waterfall_colors[0],
            lw=0,
        )
        text_0 = ax.text(
            shift,
            bottom + 0.5,
            f"{prosp_mlr[-1].intercept_:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        shift += 1

        for i, contrib in enumerate(contribs[value]):

            if contrib * 100 < 0:
                va_align = "top"
            else:
                va_align = "bottom"

            if abs(contrib * 100) < 1:
                hl = abs(contrib) * 100
                if contrib < 0:
                    hl_corr = -1
                else:
                    hl_corr = 1

            else:
                hl = 1
                hl_corr = 1

            arrow = ax.arrow(
                shift,
                bottom,
                0,
                contrib * 100 - hl * np.sign(contrib),
                width=1,
                head_width=1,
                head_length=hl * hl_corr,
                fc=waterfall_colors[i + 1],
                lw=0,
            )
            text = ax.text(
                shift,
                bottom + contrib * 100 + 0.5 * np.sign(contrib),
                f"{contrib:.0%}",
                ha="center",
                va=va_align,
                fontsize=8,
            )

            bottom += contrib * 100
            shift += 1

        ax.axhline(
            prosp_mlr_pred_full[value] * 100,
            color="grey",
            linestyle="--",
            label="Predicted Value",
        )
        ax.axhline(
            y_full.iloc[value] * 100, color="black", linestyle="-", label="True Value"
        )

        ax.set_ylim(0, 50)
        # ax.set_xlim(-1, shift)

        ax.set_xticklabels([])
        ax.set_xticks([])

        ax.set_ylabel("Yield (%)")

        fig.savefig(
            f"results/ce_figs/carboether_train_{value:02d}_v2.svg", bbox_inches="tight"
        )
        plt.close(fig)

    print("Contribution figures of the training set saved to results/ce_figs/")

    # Make contribution plots for the top 10 predicted molecules
    pred_contribs = (
        prosp_mlr[0].transform(X_kraken.iloc[best_preds_idx])[:, prosp_mlr_mask]
        * prosp_mlr_coefs
    )

    for value in range(len(best_preds_idx)):

        # value = 4

        fig, ax = plt.subplots(figsize=(2, 4))

        hl = 1  # head length

        bottom = prosp_mlr[-1].intercept_ * 100
        shift = 0

        arrow_0 = ax.arrow(
            shift,
            0.0,
            0,
            bottom - hl,
            width=1,
            head_width=1,
            head_length=hl,
            fc=waterfall_colors[0],
            lw=0,
        )
        text_0 = ax.text(
            shift,
            bottom + 0.5,
            f"{prosp_mlr[-1].intercept_:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        shift += 1

        for i, contrib in enumerate(pred_contribs[value]):

            if contrib * 100 < 0:
                va_align = "top"
            else:
                va_align = "bottom"

            if abs(contrib * 100) < 1:
                hl = abs(contrib) * 100
                if contrib < 0:
                    hl_corr = -1
                else:
                    hl_corr = 1

            else:
                hl = 1
                hl_corr = 1

            arrow = ax.arrow(
                shift,
                bottom,
                0,
                contrib * 100 - hl * np.sign(contrib),
                width=1,
                head_width=1,
                head_length=hl * hl_corr,
                fc=waterfall_colors[i + 1],
                lw=0,
            )
            text = ax.text(
                shift,
                bottom + contrib * 100 + 0.5 * np.sign(contrib),
                f"{contrib:.0%}",
                ha="center",
                va=va_align,
                fontsize=8,
            )

            bottom += contrib * 100
            shift += 1

        ax.axhline(
            prosp_mlr_pred_kraken_mu[best_preds_idx][value] * 100,
            color="grey",
            linestyle="--",
            label="Predicted Value",
        )

        ax.set_ylim(0, 80)
        # ax.set_xlim(-1, shift)

        ax.set_xticklabels([])
        ax.set_xticks([])

        ax.set_ylabel("Yield (%)")

        fig.savefig(
            f"results/ce_figs/carboether_kraken_{value:02d}_v2.svg", bbox_inches="tight"
        )
        plt.close(fig)

    print(
        "Contribution figures of the top 10 predicted molecules saved to results/ce_figs/"
    )


if __name__ == "__main__":
    main()
