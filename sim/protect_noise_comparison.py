import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BASE_DIR = Path("./combination/plots")
PROTOCOLS = {
    "protect": "Protect",
    "protect-bennet": "Protect-Bennet",
    "protect-deutsch": "Protect-Deutsch",
}
COMPARISONS = [
    ("protect", "protect-bennet"),
    ("protect", "protect-deutsch"),
]
NOISES = ["amplitude", "depolar", "phase"]
NOISE_RATES = range(0, 1401, 100)
SAVE_DIR = BASE_DIR / "comparison" / "protect_comparison"


def get_rate_column(noise):
    return "depolar_rate" if noise == "depolar" else "damp_rate"


def load_csv(protocol, noise, rate):
    path = (
        BASE_DIR / protocol / "noise" / noise
        / f"{PROTOCOLS[protocol]} result_{rate}Hz.csv"
    )
    df = pd.read_csv(path)
    df = df.drop(columns=[
        c for c in df.columns if str(c).startswith("Unnamed:")
    ])
    rate_column = get_rate_column(noise)

    if rate_column not in df.columns:
        df[rate_column] = rate

    required = [rate_column, "omega", "theta", "fidelity"]
    for column in required:
        if column not in df.columns:
            raise ValueError(f"{path} に {column} 列がありません。")
    return df


def calc_statistics(df, rate_column):
    """ノイズ率・omega・thetaごとに数値列の平均値を計算する。"""
    return (
        df.groupby([rate_column, "omega", "theta"], as_index=False)
        .mean(numeric_only=True)
    )


def compare_fidelity(
    protect_df, other_df, protect_protocol, other_protocol,
    noise, rate_column
):
    keys = [rate_column, "omega", "theta"]
    merged = pd.merge(
        protect_df, other_df, on=keys, how="inner",
        suffixes=("_protect", "_other")
    )
    results = []

    for _, row in merged.iterrows():
        f_protect = row["fidelity_protect"]
        f_other = row["fidelity_other"]
        if pd.isna(f_protect) or pd.isna(f_other):
            continue

        if f_protect > f_other:
            winner, selected = protect_protocol, protect_df
        elif f_protect < f_other:
            winner, selected = other_protocol, other_df
        else:
            winner, selected = "Tie", protect_df

        selected_row = selected[
            (selected[rate_column] == row[rate_column])
            & (selected["omega"] == row["omega"])
            & (selected["theta"] == row["theta"])
        ].iloc[0]

        result = selected_row.to_dict()
        result.update({
            "noise": noise,
            "comparison": f"{protect_protocol} vs {other_protocol}",
            "winner_protocol": winner,
            "winner_label": PROTOCOLS[winner] if winner != "Tie" else "Tie",
            "fidelity_protect": f_protect,
            "fidelity_other": f_other,
            "fidelity_difference": f_protect - f_other,
        })
        results.append(result)

    return pd.DataFrame(results)


def create_heatmap(
    result_df, noise, protect_protocol, other_protocol, rate_column
):
    if result_df.empty:
        print("No comparison data.")
        return

    # omega・thetaの組み合わせを行、ノイズ率を列にする
    result_df = result_df.copy()
    result_df["omega_theta"] = list(zip(
        result_df["omega"], result_df["theta"]
    ))

    protect_pivot = result_df.pivot(
        index="omega_theta",
        columns=rate_column,
        values="fidelity_protect"
    )
    other_pivot = result_df.pivot(
        index="omega_theta",
        columns=rate_column,
        values="fidelity_other"
    )

    # omega・thetaおよびノイズ率を昇順に整列
    ordered_index = sorted(
        protect_pivot.index,
        key=lambda x: (x[0], x[1])
    )
    ordered_columns = sorted(protect_pivot.columns)

    protect_pivot = protect_pivot.reindex(
        index=ordered_index, columns=ordered_columns
    )
    other_pivot = other_pivot.reindex(
        index=ordered_index, columns=ordered_columns
    )

    # 正：Protect優位、負：比較対象優位
    diff_pivot = protect_pivot - other_pivot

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

    # 各ノイズ率について、両プロトコルを合わせた最大Fidelityの
    # omega・thetaの組み合わせに星印を表示
    for rate in diff_pivot.columns:
        protect_values = protect_pivot[rate]
        other_values = other_pivot[rate]

        combined_values = pd.concat(
            [protect_values, other_values], axis=1
        )
        max_fidelity = combined_values.max().max()

        max_combinations = combined_values[
            np.isclose(
                combined_values,
                max_fidelity,
                rtol=1e-9,
                atol=1e-12
            )
        ].any(axis=1)

        x_position = diff_pivot.columns.get_loc(rate)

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

    # カラーバー
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(
        f"Fidelity Difference "
        f"({PROTOCOLS[protect_protocol]} - "
        f"{PROTOCOLS[other_protocol]})"
    )

    # カラーバーの上端・下端にプロトコル名を表示
    cbar.ax.text(
        0.5, 1.02,
        PROTOCOLS[protect_protocol],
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
    ax.set_xlabel(f"{rate_column} [Hz]")
    ax.set_ylabel("Omega, Theta")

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
    save_dir = SAVE_DIR / "noise" / noise
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = (
        save_dir / f"{protect_protocol}_vs_{other_protocol}.png"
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
    data_dict = {protocol: [] for protocol in PROTOCOLS}

    # ノイズ率ごとのCSVを読み込み、各ファイル内で条件別に平均化
    for rate in NOISE_RATES:
        print(f"\n--- {rate} Hz ---")
        for protocol in PROTOCOLS:
            try:
                df = load_csv(protocol, noise, rate)
            except FileNotFoundError:
                print(f"CSV not found: {protocol} ({noise}, {rate} Hz)")
                continue

            summary = calc_statistics(df, rate_column)
            data_dict[protocol].append(summary)
            print(
                f"Loaded {protocol}: {len(summary)} combinations "
                f"({rate_column}, omega, theta)"
            )

    for protocol in PROTOCOLS:
        data_dict[protocol] = (
            pd.concat(data_dict[protocol], ignore_index=True)
            if data_dict[protocol] else pd.DataFrame()
        )

    if data_dict["protect"].empty:
        print("Protect data not found. Skip this noise.")
        continue

    for protect_protocol, other_protocol in COMPARISONS:
        if data_dict[other_protocol].empty:
            print(f"{other_protocol} data not found. Skip comparison.")
            continue

        result_df = compare_fidelity(
            data_dict[protect_protocol], data_dict[other_protocol],
            protect_protocol, other_protocol, noise, rate_column
        )
        if result_df.empty:
            print("No matching combinations.")
            continue

        all_results.append(result_df)
        print(result_df["winner_protocol"].value_counts())

        create_heatmap(
            result_df,
            noise,
            protect_protocol,
            other_protocol,
            rate_column
        )


# ==================================================
# 比較結果を1つのCSVに保存
# ==================================================
if all_results:
    combined_df = pd.concat(all_results, ignore_index=True, sort=False)
    sorted_parts = []

    for noise in NOISES:
        part = combined_df[combined_df["noise"] == noise].copy()
        if part.empty:
            continue
        rate_column = get_rate_column(noise)
        part = part.sort_values(
            ["comparison", rate_column, "omega", "theta"]
        )
        sorted_parts.append(part)

    combined_df = pd.concat(sorted_parts, ignore_index=True, sort=False)
    output_dir = SAVE_DIR / "noise"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "protect_fidelity_comparison.csv"
    combined_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")
    print(f"Total rows: {len(combined_df)}")
else:
    print("\nNo comparison results to save.")

print("\nFinished.")
