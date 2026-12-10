import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==================================================
# 設定
# ==================================================

BASE_DIR = Path("./combination/plots")

PROTOCOLS = {
    "filter": "Filter",
    "filter-bennet": "Filter-Bennet",
    "filter-deutsch": "Filter-Deutsch"
}

COMPARISONS = [
    ("filter", "filter-bennet"),
    ("filter", "filter-deutsch")
]

NOISES = ["amplitude", "depolar", "phase"]

FILENAMES = {
    "filter": "Filter result_1.csv",
    "filter-bennet": "Filter-Bennet result_1.csv",
    "filter-deutsch": "Filter-Deutsch result_1.csv"
}

SAVE_DIR = BASE_DIR / "comparison" / "filter_comparison"

# ノイズごとに使用するノイズ率の列名
def get_rate_column(noise):
    if noise == "depolar":
        return "depolar_rate"
    return "damp_rate"


# ==================================================
# CSV読み込み
# ==================================================

def load_csv(protocol, noise):
    path = (
        BASE_DIR
        / protocol
        / "noise"
        / noise
        / FILENAMES[protocol]
    )

    df = pd.read_csv(path)

    # CSV保存時に追加された行番号の列を削除
    unnamed_columns = [
        column for column in df.columns
        if str(column).startswith("Unnamed:")
    ]
    df = df.drop(columns=unnamed_columns)

    rate_column = get_rate_column(noise)

    required_columns = [rate_column, "epsilon", "fidelity"]
    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{path} に {column} 列がありません。"
            )

    return df


# ==================================================
# ノイズ率・epsilonごとの平均値
# ==================================================

def calc_statistics(df, rate_column):
    """
    ノイズ率とepsilonの組み合わせごとに
    数値列の平均値を計算する。
    """
    summary = (
        df.groupby(
            [rate_column, "epsilon"],
            as_index=False
        )
        .mean(numeric_only=True)
    )

    return summary


# ==================================================
# Fidelityの比較
# ==================================================

def compare_fidelity(
    filter_df,
    other_df,
    filter_protocol,
    other_protocol,
    noise,
    rate_column
):
    """
    同じノイズ率・epsilonの組み合わせでFidelityを比較する。
    Fidelityが高い方のプロトコルの行データを採用する。
    """

    keys = [rate_column, "epsilon"]

    merged = pd.merge(
        filter_df,
        other_df,
        on=keys,
        how="inner",
        suffixes=("_filter", "_other")
    )

    results = []

    for _, row in merged.iterrows():
        fidelity_filter = row["fidelity_filter"]
        fidelity_other = row["fidelity_other"]

        if pd.isna(fidelity_filter) or pd.isna(fidelity_other):
            continue

        if fidelity_filter > fidelity_other:
            winner = filter_protocol
            selected_suffix = "_filter"
        elif fidelity_filter < fidelity_other:
            winner = other_protocol
            selected_suffix = "_other"
        else:
            winner = "Tie"
            selected_suffix = "_filter"

        # 勝ったプロトコルの平均化済みデータを取得
        if selected_suffix == "_filter":
            source_data = filter_df[
                (filter_df[rate_column] == row[rate_column])
                & (filter_df["epsilon"] == row["epsilon"])
            ].iloc[0]
        else:
            source_data = other_df[
                (other_df[rate_column] == row[rate_column])
                & (other_df["epsilon"] == row["epsilon"])
            ].iloc[0]

        result = source_data.to_dict()

        result["noise"] = noise
        result["comparison"] = (
            f"{filter_protocol} vs {other_protocol}"
        )
        result["winner_protocol"] = winner
        result["winner_label"] = (
            PROTOCOLS[winner] if winner != "Tie" else "Tie"
        )
        result["fidelity_filter"] = fidelity_filter
        result["fidelity_other"] = fidelity_other
        result["fidelity_difference"] = (
            fidelity_filter - fidelity_other
        )

        results.append(result)

    return pd.DataFrame(results)


# ==================================================
# Fidelity Differenceのヒートマップ
# ==================================================

def create_heatmap(
    result_df,
    noise,
    filter_protocol,
    other_protocol,
    rate_column
):
    if result_df.empty:
        print("No comparison data.")
        return

    # epsilon × ノイズ率の行列に変換
    filter_pivot = result_df.pivot(
        index="epsilon",
        columns=rate_column,
        values="fidelity_filter"
    ).sort_index().sort_index(axis=1)

    other_pivot = result_df.pivot(
        index="epsilon",
        columns=rate_column,
        values="fidelity_other"
    ).sort_index().sort_index(axis=1)

    # 正の値：Filterの方が高い
    # 負の値：比較対象の方が高い
    diff_pivot = filter_pivot - other_pivot

    fig, ax = plt.subplots(figsize=(12, 8))

    values = diff_pivot.to_numpy()
    finite_values = np.abs(values[np.isfinite(values)])

    limit = finite_values.max() if finite_values.size else 0.001
    if limit == 0:
        limit = 0.001

    im = ax.imshow(
        diff_pivot,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit
    )

    # 各ノイズ率において、2つのプロトコルを合わせた
    # 最大Fidelityとなるepsilonにマーカーを表示

    for rate in diff_pivot.columns:

        # 同じノイズ率における両プロトコルのFidelity
        filter_values = filter_pivot[rate]
        other_values = other_pivot[rate]

        # 両プロトコルのFidelityをまとめる
        combined_values = pd.concat(
            [filter_values, other_values],
            axis=1
        )

        # 全体の最大Fidelityを取得
        max_fidelity = combined_values.max().max()

        # 最大Fidelityとなるepsilonを取得
        max_epsilons = combined_values[
            np.isclose(
                combined_values,
                max_fidelity,
                rtol=1e-9,
                atol=1e-12
            )
        ].any(axis=1)

        # マーカーを表示
        x_position = diff_pivot.columns.get_loc(rate)

        for epsilon in max_epsilons[max_epsilons].index:
            y_position = diff_pivot.index.get_loc(epsilon)

            ax.scatter(
                x_position,
                y_position,
                marker="*",
                s=180,
                facecolors="yellow",
                edgecolors="black",
                linewidths=1.2,
                zorder=5
            )

    # カラーバー
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(
        f"Fidelity Difference (Filter - {PROTOCOLS[other_protocol]})"
    )

    # 正側（上端）：Filter
    cbar.ax.text(
        0.5, 1.02,
        PROTOCOLS[filter_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

    # 負側（下端）：比較対象
    cbar.ax.text(
        0.5, -0.02,
        PROTOCOLS[other_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold"
    )

    # 軸ラベル
    ax.set_xlabel(f"{rate_column}")
    ax.set_ylabel("Epsilon")

    ax.set_xticks(range(len(diff_pivot.columns)))
    ax.set_xticklabels(
        [f"{value:g}" for value in diff_pivot.columns],
        rotation=45
    )

    ax.set_yticks(range(len(diff_pivot.index)))
    ax.set_yticklabels(
        [f"{value:g}" for value in diff_pivot.index]
    )

    ax.set_title(
        f"Fidelity Difference: "
        f"{PROTOCOLS[filter_protocol]} vs "
        f"{PROTOCOLS[other_protocol]} ({noise})"
    )

    plt.tight_layout()

    save_dir = SAVE_DIR / "noise" / noise
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = (
        save_dir
        / f"{filter_protocol}_vs_{other_protocol}.png"
    )

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Heatmap saved: {save_path}")


# ==================================================
# メイン処理
# ==================================================

all_results = []

for noise in NOISES:
    print(f"\n===== {noise.upper()} =====")

    rate_column = get_rate_column(noise)
    data_dict = {}

    # 各プロトコルのCSV読み込み・平均化
    for protocol in PROTOCOLS:
        print(f"\n--- {protocol} ---")

        try:
            df = load_csv(protocol, noise)
        except FileNotFoundError:
            print(f"CSV not found: {protocol} ({noise})")
            continue

        data = calc_statistics(df, rate_column)
        data_dict[protocol] = data

        print(f"Loaded: {len(data)} combinations")
        print(f"Grouping columns: {rate_column}, epsilon")

    if "filter" not in data_dict:
        print("Filter data not found. Skip this noise.")
        continue

    # Filterと各比較対象を比較
    for filter_protocol, other_protocol in COMPARISONS:
        if other_protocol not in data_dict:
            print(
                f"{other_protocol} data not found. "
                "Skip comparison."
            )
            continue

        print(
            f"\nComparing: {filter_protocol} vs {other_protocol}"
        )

        result_df = compare_fidelity(
            data_dict[filter_protocol],
            data_dict[other_protocol],
            filter_protocol,
            other_protocol,
            noise,
            rate_column
        )

        if result_df.empty:
            print("No matching combinations.")
            continue

        all_results.append(result_df)

        print("\nComparison result:")
        print(result_df["winner_protocol"].value_counts())

        create_heatmap(
            result_df,
            noise,
            filter_protocol,
            other_protocol,
            rate_column
        )


# ==================================================
# 全比較結果を1つのCSVに保存
# ==================================================

if all_results:
    combined_df = pd.concat(
        all_results,
        ignore_index=True,
        sort=False
    )

    sort_columns = [
        "noise",
        "comparison",
        get_rate_column("amplitude"),  # 後で実際のrate列で補助ソート
        "epsilon"
    ]

    # amplitude/phaseとdepolarでrate列名が異なるため、
    # noiseごとに分けて並べ替えてから結合する
    sorted_parts = []
    for noise in NOISES:
        part = combined_df[combined_df["noise"] == noise].copy()
        if part.empty:
            continue

        rate_column = get_rate_column(noise)
        part = part.sort_values(
            ["comparison", rate_column, "epsilon"]
        )
        sorted_parts.append(part)

    combined_df = pd.concat(
        sorted_parts,
        ignore_index=True,
        sort=False
    )

    output_dir = SAVE_DIR / "noise"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "filter_fidelity_comparison.csv"
    combined_df.to_csv(csv_path, index=False)

    print("\n===== CSV SAVED =====")
    print(f"Saved: {csv_path}")
    print(f"Total rows: {len(combined_df)}")

else:
    print("\nNo comparison results to save.")

print("\nFinished.")
