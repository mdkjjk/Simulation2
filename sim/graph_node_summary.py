
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

matplotlib.use("Agg")

# ==================================================
# 設定
# ==================================================

BASE_DIR = Path("./combination/plots")

PROTOCOLS = {
    "original": "Teleportation result_1.csv",
    "bennet": "Bennet result_1.csv",
    "deutsch": "Deutsch result_1.csv",
    "filter": "Filter summary.csv",
    "protect": "protect summary.csv",
    "filter-bennet": "Filter-Bennet summary.csv",
    "filter-deutsch": "Filter-Deutsch summary.csv",
    "protect-bennet": "protect-bennet summary.csv",
    "protect-deutsch": "protect-deutsch summary.csv"
}

LABEL = {
    "original": "Standard",
    "bennet": "Recurrence",
    "deutsch": "QPA",
    "filter": "Filter",
    "protect": "WMFR",
    "filter-bennet": "Filter-Recurrence",
    "filter-deutsch": "Filter-QPA",
    "protect-bennet": "WMFR-Recurrence",
    "protect-deutsch": "WMFR-QPA"
}

NOISES = [
    "amplitude",
    "depolar",
    "phase"
]

AVERAGE_PROTOCOLS = [
    "bennet",
    "deutsch",
    "original"
]

SAVE_DIR = BASE_DIR / "comparison"

LINE_STYLES = {
    "bennet": "-",
    "deutsch": "--",
    "filter": "-.",
    "filter-bennet": ":",
    "filter-deutsch": "--",
    "original": "-",
    "protect": ":",
    "protect-bennet": "-.",
    "protect-deutsch": "--"
}

MARKERS = {
    "bennet": "o",
    "deutsch": "s",
    "filter": "^",
    "filter-bennet": "D",
    "filter-deutsch": "v",
    "original": "P",
    "protect": "X",
    "protect-bennet": "*",
    "protect-deutsch": "h"
}

COLORS = {
    "bennet": "blue",
    "deutsch": "red",
    "filter": "green",
    "filter-bennet": "orange",
    "filter-deutsch": "purple",
    "protect": "brown",
    "protect-bennet": "pink",
    "protect-deutsch": "cyan",
    "original": "black"
}

TITLES = {
    "fidelity": "Teleportation Fidelity",
    "pairs": "Entanglement Overhead",
    "probability": "Success Probability",
    "time": "Execution Time"
}


# ==================================================
# CSV読み込み
# ==================================================

def load_csv(protocol, filename, noise):

    path = (
        BASE_DIR
        / protocol
        / "node_distance"
        / noise
        / filename
    )

    df = pd.read_csv(path)

    # CSV保存時に追加された行番号の列を削除
    unnamed_columns = [
        column for column in df.columns
        if str(column).startswith("Unnamed:")
    ]

    df = df.drop(columns=unnamed_columns)

    return df


# ==================================================
# 統計処理
# ==================================================

def calc_statistics(df, protocol):

    """
    node_distanceごとの平均値を計算する。

    result_1.csv：
        node_distanceごとに数値列の平均値を計算

    summary.csv：
        すでに集計されたデータをそのまま使用
    """

    if protocol in AVERAGE_PROTOCOLS:

        summary = (
            df.groupby("node_distance")
            .mean(numeric_only=True)
            .reset_index()
        )

    else:

        summary = (
            df.sort_values("node_distance")
            .reset_index(drop=True)
        )

    return summary


# ==================================================
# fidelity最大の行を抽出
# ==================================================

def select_best_fidelity(df):

    """
    node_distanceごとにfidelityが最大の行を抽出する。

    fidelityが最大となった行の全列を保持する。
    """

    if "fidelity" not in df.columns:
        print("Warning: fidelity column not found.")
        return df.iloc[0:0].copy()

    # fidelityが欠損している行を除外
    valid_df = df.dropna(subset=["fidelity"]).copy()

    if valid_df.empty:
        return valid_df

    # node_distanceごとにfidelityが最大の行番号を取得
    best_indices = (
        valid_df.groupby("node_distance")["fidelity"].idxmax()
    )

    # 該当する行の全列を取得
    best_df = (
        valid_df.loc[best_indices]
        .sort_values("node_distance")
        .reset_index(drop=True)
    )

    return best_df


def normalize_high(series):
    """値が大きいほど良い指標を0～1に正規化"""
    min_val = series.min()
    max_val = series.max()

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return (series - min_val) / (max_val - min_val)


def normalize_low(series):
    """値が小さいほど良い指標を0～1に正規化"""
    min_val = series.min()
    max_val = series.max()

    if max_val == min_val:
        return pd.Series(1.0, index=series.index)

    return (max_val - series) / (max_val - min_val)


# ==================================================
# グラフ作成・CSV保存
# ==================================================

# 全ノイズ・全プロトコルのデータを格納
all_best_data = []

for noise in NOISES:

    print(f"\n===== {noise.upper()} =====")

    data_dict = {}

    # ----------------------------------------------
    # 各プロトコルのCSV読み込み・集計
    # ----------------------------------------------

    for protocol, filename in PROTOCOLS.items():

        print(f"\n--- {protocol} ---")

        try:
            df = load_csv(
                protocol,
                filename,
                noise
            )

        except FileNotFoundError:
            print(f"CSV not found : {protocol} ({noise})")
            continue

        # node_distanceごとの統計処理
        data = calc_statistics(df, protocol)

        # node_distanceごとにfidelity最大の行を抽出
        best_data = select_best_fidelity(data)

        if best_data.empty:
            print(f"No valid fidelity data : {protocol}")
            continue

        # エンタングルメント・オーバーヘッド
        if protocol not in {"original", "filter", "protect"}:
            best_data["overhead"] = best_data["pairs"] / 2
        else:
            best_data["overhead"] = best_data["pairs"]

        data_dict[protocol] = best_data

        # 全プロトコルのデータを結合
        score_data = []

        for protocol, df in data_dict.items():
            if protocol == "original":
                continue

            temp = df[
                [
                    "node_distance",
                    "fidelity",
                    "overhead",
                    "probability",
                    "time"
                ]
            ].copy()

            temp["protocol"] = protocol
            score_data.append(temp)

        # データが存在するか確認
        if not score_data:
            print("総合スコアを計算できるプロトコルがありません。")
            continue

        score_df = pd.concat(score_data, ignore_index=True)

        # ノード間距離ごとにプロトコル間で正規化
        metrics = ["fidelity", "overhead", "probability", "time"]

        for metric in metrics:
            if metric in ["fidelity", "probability"]:
                score_df[f"{metric}_score"] = (
                    score_df.groupby("node_distance")[metric]
                    .transform(normalize_high)
                )
            else:
                score_df[f"{metric}_score"] = (
                    score_df.groupby("node_distance")[metric]
                    .transform(normalize_low)
                )

        WEIGHTS = {
            "fidelity": 0.4,
            "overhead": 0.2,
            "probability": 0.2,
            "time": 0.2
        }

        score_df["total_score"] = (
            WEIGHTS["fidelity"] * score_df["fidelity_score"]
            + WEIGHTS["overhead"] * score_df["overhead_score"]
            + WEIGHTS["probability"] * score_df["probability_score"]
            + WEIGHTS["time"] * score_df["time_score"]
        )

        plt.figure(figsize=(12, 7))

        for protocol in score_df["protocol"].unique():
            plot_data = score_df[
                score_df["protocol"] == protocol
            ].sort_values("node_distance")

            plt.rcParams.update({
                            "font.size": 12,
                            "axes.titlesize": 16,
                            "axes.labelsize": 14,
                            "xtick.labelsize": 13,
                            "ytick.labelsize": 13,
                            "legend.fontsize": 12
                        })

            plt.plot(
                plot_data["node_distance"],
                plot_data["total_score"],
                color=COLORS[protocol],
                linestyle=LINE_STYLES[protocol],
                marker=MARKERS[protocol],
                markersize=6,
                markerfacecolor="white",
                markeredgewidth=1.5,
                markevery=1,
                linewidth=2,
                label=LABEL[protocol]
            )

        plt.xlabel("Node distance [km]")
        plt.ylabel("Overall Score")
        plt.title("Overall Performance Comparison", fontsize=16)

        plt.ylim(0, 1.05)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        output_path = SAVE_DIR / "node_distance" / noise / "overall_score.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.savefig(output_path, dpi=300)
        plt.close()

        # ------------------------------------------
        # CSV保存用データを作成
        # ------------------------------------------

        save_data = best_data.copy()

        # ノイズの種類を追加
        save_data.insert(0, "noise", noise)

        # プロトコル名を追加
        save_data.insert(1, "protocol", protocol)

        # グラフの凡例名を追加
        save_data.insert(2, "protocol_label", LABEL[protocol])

        all_best_data.append(save_data)

        print(
            f"Selected rows: {len(best_data)}"
        )

    if len(data_dict) == 0:
        print("No data.")
        continue

    # ----------------------------------------------
    # グラフ化する列を取得
    # ----------------------------------------------

    parameters = set()

    for data in data_dict.values():

        for column in data.columns:

            if column == "node_distance":
                continue

            if pd.api.types.is_numeric_dtype(data[column]):
                parameters.add(column)

    # ----------------------------------------------
    # 列ごとにグラフを作成
    # ----------------------------------------------

    for column in sorted(parameters):

        plt.figure(figsize=(8, 6))

        plotted = False

        for protocol, data in data_dict.items():

            if column not in data.columns:
                continue

            plot_data = data[
                ["node_distance", column]
            ].dropna().copy()

            if plot_data.empty:
                continue

            plt.rcParams.update({
                "font.size": 12,
                "axes.titlesize": 16,
                "axes.labelsize": 14,
                "xtick.labelsize": 13,
                "ytick.labelsize": 13,
                "legend.fontsize": 12
            })

            plt.plot(
                plot_data["node_distance"],
                plot_data[column],
                color=COLORS[protocol],
                linestyle=LINE_STYLES[protocol],
                marker=MARKERS[protocol],
                markersize=6,
                markerfacecolor="white",
                markeredgewidth=1.5,
                markevery=1,
                linewidth=2,
                label=LABEL[protocol],
                zorder=2
            )

            plotted = True

        if not plotted:
            plt.close()
            continue

        plt.xlabel("Node distance [km]")
        if column == "time":
            plt.ylabel("Time [ns]")
        else:
            plt.ylabel(column.capitalize())

        title = TITLES.get(column, column)
        plt.title(
            f"{title}\n{noise}"
        )

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_dir = (
            SAVE_DIR
            / "node_distance"
            / noise
        )

        save_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        save_path = save_dir / f"{column}.png"

        plt.savefig(
            save_path,
            dpi=300
        )

        plt.close()

        print(f"Saved : {save_path}")


# ==================================================
# 全データを1つのCSVにまとめる
# ==================================================

if all_best_data:

    combined_df = pd.concat(
        all_best_data,
        ignore_index=True,
        sort=False
    )

    # ノイズ・プロトコル・距離の順に並べる
    combined_df = combined_df.sort_values(
        ["noise", "protocol", "node_distance"]
    ).reset_index(drop=True)

    # 保存先ディレクトリを作成
    SAVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = SAVE_DIR / "best_fidelity_node_data.csv"

    combined_df.to_csv(
        csv_path,
        index=False
    )

    print("\n===== CSV SAVED =====")
    print(f"Saved : {csv_path}")
    print(f"Total rows : {len(combined_df)}")

else:

    print("No data to save.")


print("\nFinished.")
