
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

# 比較するプロトコル
PROTOCOLS = {
    "protect": "Protect",
    "protect-bennet": "Protect-Bennet",
    "protect-deutsch": "Protect-Deutsch"
}

# 比較対象
COMPARISONS = [
    ("protect", "protect-bennet"),
    ("protect", "protect-deutsch")
]

# ノイズ
NOISES = [
    "amplitude",
    "depolar",
    "phase"
]

# node_distance
NODE_DISTANCES = range(10, 961, 50)

# 保存先
SAVE_DIR = BASE_DIR / "comparison" / "protect_comparison"


# ==================================================
# CSV読み込み
# ==================================================

def load_csv(protocol, noise):

    data_list = []

    for distance in NODE_DISTANCES:

        filename = f"{PROTOCOLS[protocol]} result_{distance}km.csv"

        path = (
            BASE_DIR
            / protocol
            / "node_distance"
            / noise
            / filename
        )

        if not path.exists():
            print(f"CSV not found: {path}")
            continue

        df = pd.read_csv(path)

        # CSV保存時に追加された行番号の列を削除
        unnamed_columns = [
            column for column in df.columns
            if str(column).startswith("Unnamed:")
        ]

        df = df.drop(columns=unnamed_columns)

        # node_distance列が存在しない場合はファイル名の距離を設定
        if "node_distance" not in df.columns:
            df["node_distance"] = distance

        # 必要な列の確認
        required_columns = [
            "node_distance",
            "omega",
            "theta",
            "fidelity"
        ]

        for column in required_columns:
            if column not in df.columns:
                raise ValueError(
                    f"{path} に {column} 列がありません。"
                )

        data_list.append(df)

    if not data_list:
        return pd.DataFrame()

    return pd.concat(data_list, ignore_index=True)


# ==================================================
# node_distance・omega・thetaごとの平均値
# ==================================================

def calc_statistics(df):

    """
    node_distance、omega、thetaの組み合わせごとに
    数値列の平均値を計算する。
    """

    summary = (
        df.groupby(
            ["node_distance", "omega", "theta"],
            as_index=False
        )
        .mean(numeric_only=True)
    )

    return summary


# ==================================================
# Fidelityの比較
# ==================================================

def compare_fidelity(
    protect_df,
    other_df,
    protect_protocol,
    other_protocol,
    noise
):

    """
    同じnode_distance・omega・thetaの組み合わせで
    Fidelityを比較する。

    Fidelityが大きい方のデータを採用する。
    """

    keys = [
        "node_distance",
        "omega",
        "theta"
    ]

    # 比較に必要な列だけを抽出
    protect_data = protect_df[
        keys + ["fidelity"]
    ].copy()

    other_data = other_df[
        keys + ["fidelity"]
    ].copy()

    # 同じ条件のデータ同士を結合
    merged = pd.merge(
        protect_data,
        other_data,
        on=keys,
        how="inner",
        suffixes=("_protect", "_other")
    )

    results = []

    for _, row in merged.iterrows():

        fidelity_protect = row["fidelity_protect"]
        fidelity_other = row["fidelity_other"]

        # 欠損値がある場合は比較しない
        if pd.isna(fidelity_protect) or pd.isna(fidelity_other):
            continue

        # Fidelityを比較
        if fidelity_protect > fidelity_other:
            winner = protect_protocol
            source_data = protect_data[
                (protect_data["node_distance"] == row["node_distance"])
                & (protect_data["omega"] == row["omega"])
                & (protect_data["theta"] == row["theta"])
            ].iloc[0]

        elif fidelity_protect < fidelity_other:
            winner = other_protocol
            source_data = other_data[
                (other_data["node_distance"] == row["node_distance"])
                & (other_data["omega"] == row["omega"])
                & (other_data["theta"] == row["theta"])
            ].iloc[0]

        else:
            winner = "Tie"

            source_data = protect_data[
                (protect_data["node_distance"] == row["node_distance"])
                & (protect_data["omega"] == row["omega"])
                & (protect_data["theta"] == row["theta"])
            ].iloc[0]

        result = source_data.to_dict()

        # 比較結果を追加
        result["noise"] = noise

        result["comparison"] = (
            f"{protect_protocol} vs {other_protocol}"
        )

        result["winner_protocol"] = winner

        result["winner_label"] = (
            PROTOCOLS[winner] if winner != "Tie" else "Tie"
        )

        result["fidelity_protect"] = fidelity_protect
        result["fidelity_other"] = fidelity_other

        result["fidelity_difference"] = (
            fidelity_protect - fidelity_other
        )

        results.append(result)

    return pd.DataFrame(results)


# ==================================================
# Fidelityが0.9以上となる組み合わせの割合
# ==================================================

def calculate_high_fidelity_ratio(
    result_df,
    protect_protocol,
    other_protocol,
    threshold=0.9
):
    """
    Fidelityがthreshold以上となる
    (omega, theta, node_distance)の組み合わせの割合を計算する。
    """

    total_combinations = len(result_df)

    if total_combinations == 0:
        print("No combinations to calculate.")
        return

    # ProtectのFidelityが0.9以上となる組み合わせ数
    protect_count = (
        result_df["fidelity_protect"] >= threshold
    ).sum()

    # 比較対象のFidelityが0.9以上となる組み合わせ数
    other_count = (
        result_df["fidelity_other"] >= threshold
    ).sum()

    # 割合を計算
    protect_ratio = (
        protect_count / total_combinations * 100
    )

    other_ratio = (
        other_count / total_combinations * 100
    )

    print("\n===== High Fidelity Ratio =====")
    print(f"Threshold: Fidelity >= {threshold}")
    print(f"Total combinations: {total_combinations}")

    print(
        f"{PROTOCOLS[protect_protocol]}: "
        f"{protect_count}/{total_combinations} "
        f"({protect_ratio:.2f}%)"
    )

    print(
        f"{PROTOCOLS[other_protocol]}: "
        f"{other_count}/{total_combinations} "
        f"({other_ratio:.2f}%)"
    )


# ==================================================
# Fidelity Differenceのヒートマップ
# ==================================================

def create_heatmap(
    result_df,
    noise,
    protect_protocol,
    other_protocol
):

    if result_df.empty:
        print("No comparison data.")
        return

    # Fidelityを行列形式に変換
    protect_pivot = result_df.pivot(
        index=["omega", "theta"],
        columns="node_distance",
        values="fidelity_protect"
    ).sort_index().sort_index(axis=1)

    other_pivot = result_df.pivot(
        index=["omega", "theta"],
        columns="node_distance",
        values="fidelity_other"
    ).sort_index().sort_index(axis=1)

    # Fidelityの差
    # 正の値：Protectの方が高い
    # 負の値：比較対象の方が高い
    diff_pivot = protect_pivot - other_pivot

    # ヒートマップ作成
    fig_height = max(7, len(diff_pivot.index) * 0.35)

    fig, ax = plt.subplots(
        figsize=(13, fig_height)
    )

    values = diff_pivot.to_numpy()
    finite_values = np.abs(values[np.isfinite(values)])

    limit = (
        finite_values.max()
        if finite_values.size > 0
        else 0.001
    )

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

    # --------------------------------------------------
    # 各node_distanceにおいて、
    # 2つのプロトコルを合わせた最大Fidelityの
    # omega・thetaの組み合わせに星印を表示
    # --------------------------------------------------

    for distance in diff_pivot.columns:

        protect_values = protect_pivot[distance]
        other_values = other_pivot[distance]

        combined_values = pd.concat(
            [protect_values, other_values],
            axis=1
        )

        max_fidelity = combined_values.max().max()

        if pd.isna(max_fidelity):
            continue

        # 最大Fidelityとなるomega・thetaを取得
        max_combinations = combined_values[
            np.isclose(
                combined_values,
                max_fidelity,
                rtol=1e-9,
                atol=1e-12
            )
        ].any(axis=1)

        x_position = diff_pivot.columns.get_loc(distance)

        for combination in max_combinations[max_combinations].index:

            y_position = diff_pivot.index.get_loc(combination)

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

    # Fidelityが0.9以上の組み合わせに緑色の丸印を表示
    threshold = 0.9

    for rate in diff_pivot.columns:
        protect_values = protect_pivot[rate]
        other_values = other_pivot[rate]

        # どちらか一方でもFidelityが0.9以上なら対象
        high_fidelity = (
            (protect_values >= threshold)
            | (other_values >= threshold)
        )

        x_position = diff_pivot.columns.get_loc(rate)

        for combination in high_fidelity[high_fidelity].index:
            y_position = diff_pivot.index.get_loc(combination)

            ax.scatter(
                x_position,
                y_position,
                marker=".",
                s=80,
                facecolors="lime",
                edgecolors="black",
                linewidths=1,
                zorder=6
            )

    # --------------------------------------------------
    # カラーバー
    # --------------------------------------------------

    cbar = fig.colorbar(im, ax=ax)

    cbar.set_label(
        f"Fidelity Difference "
        f"({PROTOCOLS[protect_protocol]} - "
        f"{PROTOCOLS[other_protocol]})"
    )

    # カラーバーの上端：Protect
    cbar.ax.text(
        0.5, 1.02,
        PROTOCOLS[protect_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

    # カラーバーの下端：比較対象
    cbar.ax.text(
        0.5, -0.02,
        PROTOCOLS[other_protocol],
        transform=cbar.ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold"
    )

    # --------------------------------------------------
    # 軸の設定
    # --------------------------------------------------

    ax.set_xlabel("Node distance [km]")
    ax.set_ylabel("(Omega, Theta)")

    ax.set_xticks(range(len(diff_pivot.columns)))
    ax.set_xticklabels(
        [f"{value:g}" for value in diff_pivot.columns],
        rotation=45
    )

    ax.set_yticks(range(len(diff_pivot.index)))

    ax.set_yticklabels([
        f"({omega:g}, {theta:g})"
        for omega, theta in diff_pivot.index
    ])

    ax.set_title(
        f"Fidelity Difference: "
        f"{PROTOCOLS[protect_protocol]} vs "
        f"{PROTOCOLS[other_protocol]} ({noise})"
    )

    plt.tight_layout()

    # 保存
    save_dir = SAVE_DIR / "node_distance" / noise
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = (
        save_dir
        / f"{protect_protocol}_vs_{other_protocol}.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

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

        df = load_csv(protocol, noise)

        if df.empty:
            print(f"No data: {protocol}")
            continue

        # node_distance・omega・thetaごとの平均値
        data = calc_statistics(df)

        data_dict[protocol] = data

        print(f"Loaded: {len(data)} combinations")

    # Protectが読み込めなければ比較できない
    if "protect" not in data_dict:
        print("Protect data not found. Skip this noise.")
        continue

    # ----------------------------------------------
    # Protectと各プロトコルを比較
    # ----------------------------------------------

    for protect_protocol, other_protocol in COMPARISONS:

        if other_protocol not in data_dict:
            print(
                f"{other_protocol} data not found. "
                "Skip comparison."
            )
            continue

        print(
            f"\nComparing: {protect_protocol} "
            f"vs {other_protocol}"
        )

        result_df = compare_fidelity(
            data_dict[protect_protocol],
            data_dict[other_protocol],
            protect_protocol,
            other_protocol,
            noise
        )

        if result_df.empty:
            print("No matching combinations.")
            continue

        # Fidelityが0.9以上となる組み合わせの割合を計算
        calculate_high_fidelity_ratio(
            result_df,
            protect_protocol,
            other_protocol,
            threshold=0.9
        )

        all_results.append(result_df)

        # 勝敗数を表示
        print("\nComparison result:")

        print(
            result_df["winner_protocol"].value_counts()
        )

        # グラフ作成
        create_heatmap(
            result_df,
            noise,
            protect_protocol,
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

    combined_df = combined_df.sort_values(
        [
            "noise",
            "comparison",
            "node_distance",
            "omega",
            "theta"
        ]
    ).reset_index(drop=True)

    output_dir = SAVE_DIR / "node_distance"
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        output_dir / "protect_fidelity_node.csv"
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
