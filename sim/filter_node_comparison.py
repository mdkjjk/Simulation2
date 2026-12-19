
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

matplotlib.use("Agg")

# ==================================================
# 設定
# ==================================================

BASE_DIR = Path("./combination/plots")

# 比較するプロトコル
PROTOCOLS = {
    "filter": "Filter",
    "filter-bennet": "Filter-Bennet",
    "filter-deutsch": "Filter-Deutsch"
}

# 比較対象
COMPARISONS = [
    ("filter", "filter-bennet"),
    ("filter", "filter-deutsch")
]

# ノイズ
NOISES = [
    "amplitude",
    "depolar",
    "phase"
]

# 読み込むファイル名
FILENAMES = {
    "filter": "Filter result_1.csv",
    "filter-bennet": "Filter-Bennet result_1.csv",
    "filter-deutsch": "Filter-Deutsch result_1.csv"
}

# 保存先
SAVE_DIR = BASE_DIR / "comparison" / "filter_comparison"

# 勝者ごとのマーカー
MARKERS = {
    "filter": "o",
    "filter-bennet": "s",
    "filter-deutsch": "^",
    "Tie": "x"
}

LABELS = {
    "filter": "Filter",
    "filter-bennet": "Filter-Bennet",
    "filter-deutsch": "Filter-Deutsch",
    "Tie": "Tie"
}


# ==================================================
# CSV読み込み
# ==================================================

def load_csv(protocol, noise):

    path = (
        BASE_DIR
        / protocol
        / "node_distance"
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

    # 必要な列が存在するか確認
    required_columns = [
        "node_distance",
        "epsilon",
        "fidelity"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{path} に {column} 列がありません。"
            )

    return df


# ==================================================
# node_distance・epsilonごとの平均値
# ==================================================

def calc_statistics(df):

    """
    node_distanceとepsilonの組み合わせごとに
    数値列の平均値を計算する。
    """

    summary = (
        df.groupby(
            ["node_distance", "epsilon"],
            as_index=False
        )
        .mean(numeric_only=True)
    )

    return summary


# ==================================================
# fidelityの比較
# ==================================================

def compare_fidelity(
    filter_df,
    other_df,
    filter_protocol,
    other_protocol,
    noise
):

    """
    Filterと比較対象プロトコルについて、
    同じnode_distance・epsilonの組み合わせで
    fidelityを比較する。

    fidelityが大きい方の行のデータを採用する。
    """

    # 比較に必要な列だけを取得
    filter_data = filter_df[
        ["node_distance", "epsilon", "fidelity"]
    ].copy()

    other_data = other_df[
        ["node_distance", "epsilon", "fidelity"]
    ].copy()

    # 同じ条件のデータ同士を結合
    merged = pd.merge(
        filter_data,
        other_data,
        on=["node_distance", "epsilon"],
        how="inner",
        suffixes=("_filter", "_other")
    )

    results = []

    for _, row in merged.iterrows():

        fidelity_filter = row["fidelity_filter"]
        fidelity_other = row["fidelity_other"]

        # 欠損値がある場合は比較しない
        if pd.isna(fidelity_filter) or pd.isna(fidelity_other):
            continue

        # fidelityを比較
        if fidelity_filter > fidelity_other:
            winner = filter_protocol
            selected_suffix = "_filter"

        elif fidelity_filter < fidelity_other:
            winner = other_protocol
            selected_suffix = "_other"

        else:
            winner = "Tie"
            selected_suffix = "_filter"

        # 勝ったプロトコルの行データを取得
        if selected_suffix == "_filter":
            source_data = filter_data[
                (filter_data["node_distance"] == row["node_distance"])
                & (filter_data["epsilon"] == row["epsilon"])
            ].iloc[0]

        else:
            source_data = other_data[
                (other_data["node_distance"] == row["node_distance"])
                & (other_data["epsilon"] == row["epsilon"])
            ].iloc[0]

        result = source_data.to_dict()

        # 比較結果を追加
        result["noise"] = noise
        result["comparison"] = (
            f"{filter_protocol} vs {other_protocol}"
        )
        result["winner_protocol"] = winner
        result["winner_label"] = LABELS[winner]

        result["fidelity_filter"] = fidelity_filter
        result["fidelity_other"] = fidelity_other

        result["fidelity_difference"] = (
            fidelity_filter - fidelity_other
        )

        results.append(result)

    return pd.DataFrame(results)


# ==================================================
# Fidelityが0.9以上となる組み合わせの割合
# ==================================================

def calculate_high_fidelity_ratio(
    result_df,
    filter_protocol,
    other_protocol,
    threshold=0.9
):
    """
    Fidelityがthreshold以上となる組み合わせの割合を計算する。
    分母は両プロトコルで共通して比較できた組み合わせの総数。
    """

    total_combinations = len(result_df)

    if total_combinations == 0:
        print("No combinations to calculate.")
        return

    print("\n===== High Fidelity Ratio =====")
    print(f"Threshold: Fidelity >= {threshold}")
    print(f"Total combinations: {total_combinations}")

    # Filterの割合
    filter_count = (
        result_df["fidelity_filter"] >= threshold
    ).sum()

    filter_ratio = filter_count / total_combinations * 100

    # 比較対象の割合
    other_count = (
        result_df["fidelity_other"] >= threshold
    ).sum()

    other_ratio = other_count / total_combinations * 100

    print(
        f"{PROTOCOLS[filter_protocol]}: "
        f"{filter_count}/{total_combinations} "
        f"({filter_ratio:.2f}%)"
    )

    print(
        f"{PROTOCOLS[other_protocol]}: "
        f"{other_count}/{total_combinations} "
        f"({other_ratio:.2f}%)"
    )


# ==================================================
# グラフ作成
# ==================================================


def create_heatmaps(result_df, noise, filter_protocol, other_protocol):

    if result_df.empty:
        print("No comparison data.")
        return

    # Fidelityを行列形式に変換
    filter_pivot = result_df.pivot(
        index="epsilon",
        columns="node_distance",
        values="fidelity_filter"
    ).sort_index().sort_index(axis=1)

    other_pivot = result_df.pivot(
        index="epsilon",
        columns="node_distance",
        values="fidelity_other"
    ).sort_index().sort_index(axis=1)

    # Fidelityの差を計算
    # 正の値：Filterの方が高い
    # 負の値：比較対象の方が高い
    diff_pivot = filter_pivot - other_pivot

    # ヒートマップ作成
    fig, ax = plt.subplots(figsize=(12, 8))

    limit = np.nanmax(np.abs(diff_pivot.to_numpy()))

    if not np.isfinite(limit) or limit == 0:
        limit = 0.001

    im = ax.imshow(
        diff_pivot,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit
    )

    # 各node_distanceにおいて、2つのプロトコルを合わせた
    # 最大Fidelityとなるepsilonにマーカーを表示

    for rate in diff_pivot.columns:

        # 同じnode_distanceにおける両プロトコルのFidelity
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

    cbar.set_label(f"Fidelity Difference(Filter-{PROTOCOLS[other_protocol]})")

    # カラーバーの上端・下端にプロトコル名を表示
    cbar.ax.text(
        0.5, 1.02,
        PROTOCOLS[filter_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

    cbar.ax.text(
        0.5, -0.02,
        PROTOCOLS[other_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold"
    )

    # 軸の設定
    ax.set_xlabel("Node distance [km]")
    ax.set_ylabel("Epsilon")

    ax.set_xticks(range(len(diff_pivot.columns)))
    ax.set_xticklabels(
        [f"{v:g}" for v in diff_pivot.columns],
        rotation=45
    )

    ax.set_yticks(range(len(diff_pivot.index)))
    ax.set_yticklabels(
        [f"{v:g}" for v in diff_pivot.index]
    )

    ax.set_title(
        f"Fidelity Difference: "
        f"{PROTOCOLS[filter_protocol]} vs "
        f"{PROTOCOLS[other_protocol]} ({noise})"
    )

    plt.tight_layout()

    # 保存
    save_dir = SAVE_DIR / "node_distance" / noise
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{filter_protocol}_vs_{other_protocol}.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Heatmap saved: {save_path}")



# ==================================================
# メイン処理
# ==================================================

all_results = []

for noise in NOISES:

    print(f"\n===== {noise.upper()} =====")

    # ----------------------------------------------
    # 各プロトコルのCSV読み込み・平均値計算
    # ----------------------------------------------

    data_dict = {}

    for protocol in PROTOCOLS:

        print(f"\n--- {protocol} ---")

        try:
            df = load_csv(protocol, noise)

        except FileNotFoundError:
            print(
                f"CSV not found: {protocol} ({noise})"
            )
            continue

        # node_distance・epsilonごとの平均値
        data = calc_statistics(df)

        data_dict[protocol] = data

        print(f"Loaded: {len(data)} combinations")

    # Filterが読み込めなければ比較できない
    if "filter" not in data_dict:
        print("Filter data not found. Skip this noise.")
        continue

    # ----------------------------------------------
    # Filterと各プロトコルを比較
    # ----------------------------------------------

    for filter_protocol, other_protocol in COMPARISONS:

        if other_protocol not in data_dict:
            print(
                f"{other_protocol} data not found. Skip comparison."
            )
            continue

        print(
            f"\nComparing: {filter_protocol} "
            f"vs {other_protocol}"
        )

        result_df = compare_fidelity(
            data_dict[filter_protocol],
            data_dict[other_protocol],
            filter_protocol,
            other_protocol,
            noise
        )

        if result_df.empty:
            print("No matching combinations.")
            continue

        # Fidelityが0.9以上となる組み合わせの割合を計算
        calculate_high_fidelity_ratio(
            result_df,
            filter_protocol,
            other_protocol,
            threshold=0.9
        )

        # 全結果を保存用リストに追加
        all_results.append(result_df)

        # 勝敗数を表示
        print("\nComparison result:")

        print(
            result_df["winner_protocol"]
            .value_counts()
        )

        # グラフ作成
        create_heatmaps(
            result_df,
            noise,
            filter_protocol,
            other_protocol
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

    # ノイズ・比較対象・距離・epsilonの順に並べる
    combined_df = combined_df.sort_values(
        [
            "noise",
            "comparison",
            "node_distance",
            "epsilon"
        ]
    ).reset_index(drop=True)

    SAVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        SAVE_DIR / "node_distance" / "filter_fidelity_comparison.csv"
    )

    combined_df.to_csv(
        csv_path,
        index=False
    )

    print("\n===== CSV SAVED =====")
    print(f"Saved: {csv_path}")
    print(f"Total rows: {len(combined_df)}")

else:

    print("\nNo comparison results to save.")


print("\nFinished.")
