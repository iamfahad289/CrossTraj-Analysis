import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import griddata

def main():
    # --------------------------------
    # 1. Load
    # --------------------------------
    base_dir = os.path.dirname(__file__)
    # Point to your file here. Prefer project relative path.
    # Example CrossTraj file: data/CrossTraj_scene01.csv
    # Example NGSIM file: data/NGSIM_US101.csv
    csv_path = os.path.join(base_dir, "data", "NGSIM_US101.csv")
    out_dir = "ngsim_outputs"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    print("Loaded columns:", list(df.columns))

    # --------------------------------
    # 2. Dtypes and conversions + schema mapping
    # --------------------------------
    # Map CrossTraj style columns to NGSIM-like names when needed
    # Time
    if "Global_Time" not in df.columns and "timestamp_ms" in df.columns:
        df["Global_Time"] = pd.to_datetime(df["timestamp_ms"], unit="ms", errors="coerce")
    elif "Global_Time" in df.columns:
        df["Global_Time"] = pd.to_datetime(df["Global_Time"], unit="ms", errors="coerce")

    # IDs
    if "Lane_ID" not in df.columns and "lane_id" in df.columns:
        df["Lane_ID"] = df["lane_id"]
    if "Vehicle_ID" not in df.columns and "object_id" in df.columns:
        df["Vehicle_ID"] = df["object_id"]

    # Positions
    # Prefer Local_X Local_Y if present, else build Easting Northing from lon lat
    def to_float_series(s):
        if s.dtype == object:
            return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
        return pd.to_numeric(s, errors="coerce")

    if "Local_Y" in df.columns:
        df["Local_Y"] = to_float_series(df["Local_Y"])
    elif "local_y" in df.columns:
        df["Local_Y"] = to_float_series(df["local_y"])
    elif "y" in df.columns:
        df["Local_Y"] = to_float_series(df["y"])

    if "Local_X" in df.columns:
        df["Local_X"] = to_float_series(df["Local_X"])
    elif "local_x" in df.columns:
        df["Local_X"] = to_float_series(df["local_x"])
    elif "x" in df.columns:
        df["Local_X"] = to_float_series(df["x"])

    # If lon lat exist, also create Easting Northing for direction plots
    if {"lon", "lat"}.issubset(df.columns):
        # crude local projection around first sample for small sites
        lat0 = to_float_series(df["lat"]).iloc[0]
        lon0 = to_float_series(df["lon"]).iloc[0]
        R_earth = 6371000.0
        df["Northing"] = (to_float_series(df["lat"]) - lat0) * (np.pi/180.0) * R_earth
        df["Easting"]  = (to_float_series(df["lon"]) - lon0) * (np.pi/180.0) * R_earth * np.cos(np.deg2rad(lat0))
    else:
        # Use Local_X Local_Y as Easting Northing if lon lat are not available
        if "Local_X" in df.columns and "Local_Y" in df.columns:
            df["Easting"] = df["Local_X"]
            df["Northing"] = df["Local_Y"]

    # Speed
    if "v_Vel" in df.columns:
        df["v_Vel"] = to_float_series(df["v_Vel"])  # feet per second in NGSIM
    elif "speed_mps" in df.columns:
        df["v_Vel"] = to_float_series(df["speed_mps"]) * 3.28084  # convert to feet per second to match your plots

    # Headways
    if "Time_Headway" in df.columns:
        df["Time_Headway"] = to_float_series(df["Time_Headway"])
    else:
        df["Time_Headway"] = np.nan
    if "Space_Headway" in df.columns:
        df["Space_Headway"] = to_float_series(df["Space_Headway"])
    else:
        df["Space_Headway"] = np.nan

    # Frame id fallback if missing
    if "Frame_ID" not in df.columns:
        df = df.sort_values("Global_Time")
        df["Frame_ID"] = np.arange(len(df))

    required = ["Global_Time", "Lane_ID", "Vehicle_ID", "Local_Y", "v_Vel"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after mapping: {missing}")

    # --------------------------------
    # 3. Filter lane and time window for time space and spatiotemporal plots
    # --------------------------------
    specific_lane = 2

    # Use the full dataset window. If the file is longer than one hour, cap at one hour from start.
    start_time = df["Global_Time"].min()
    end_time   = df["Global_Time"].max()
    one_hour = pd.Timedelta(hours=1)
    if pd.notna(start_time) and pd.notna(end_time) and (end_time - start_time) > one_hour:
        end_time = start_time + one_hour

    filtered_df = df[
        (df["Lane_ID"] == specific_lane)
        & (df["Global_Time"] >= start_time)
        & (df["Global_Time"] < end_time)
    ][["Global_Time", "Local_Y", "Vehicle_ID", "Frame_ID", "v_Vel"]].copy()

    filtered_df["time_in_minutes"] = (
        (filtered_df["Global_Time"] - start_time).dt.total_seconds() / 60.0
    )

    # --------------------------------
    # 4. Time Space Diagram
    # --------------------------------
    plt.figure(figsize=(50, 20))
    for vid in filtered_df["Vehicle_ID"].dropna().unique():
        vehicle_data = filtered_df[filtered_df["Vehicle_ID"] == vid]
        plt.scatter(
            vehicle_data["time_in_minutes"],
            vehicle_data["Local_Y"],
            s=5
        )
    plt.xlabel("Time (minutes)", fontsize=24)
    plt.ylabel("Position (ft)", fontsize=24)
    plt.title("Time Space Diagram (Scatter Plot)", fontsize=30)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig02_time_space_scatter.png"), dpi=200)
    plt.show()

    # --------------------------------
    # 5. Spatiotemporal Diagram with color by speed
    # --------------------------------
    plt.figure(figsize=(50, 20))
    sns.scatterplot(
        data=filtered_df,
        x="time_in_minutes",
        y="Local_Y",
        hue="v_Vel",
        palette="inferno",
        size="v_Vel",
        sizes=(1, 2),
        legend=None
    )
    vmin = filtered_df["v_Vel"].min(skipna=True)
    vmax = filtered_df["v_Vel"].max(skipna=True)
    norm = plt.Normalize(vmin, vmax)
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=norm)
    sm.set_array([])
    plt.colorbar(sm, label="Vehicle Speed", fraction=0.02, pad=0.04)
    plt.xlabel("Time (minutes)", fontsize=24)
    plt.ylabel("Position (ft)", fontsize=24)
    plt.title("Time Space Diagram", fontsize=30)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig03_spatiotemporal_scatter.png"), dpi=200)
    plt.show()

    # --------------------------------
    # 6. Spatiotemporal Heat Map
    # --------------------------------
    tx = filtered_df["time_in_minutes"].to_numpy()
    ly = filtered_df["Local_Y"].to_numpy()
    vv = filtered_df["v_Vel"].to_numpy()

    if np.isfinite(tx).sum() == 0 or np.isfinite(ly).sum() == 0 or np.isfinite(vv).sum() == 0:
        print("Insufficient finite data for heat map. Skipping heat map.")
    else:
        grid_x, grid_y = np.mgrid[
            np.nanmin(tx):np.nanmax(tx):200j,
            np.nanmin(ly):np.nanmax(ly):200j
        ]
        points = np.column_stack([tx, ly])
        grid_z = griddata(points, vv, (grid_x, grid_y), method="linear")

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid_z.T,
            extent=(np.nanmin(tx), np.nanmax(tx), np.nanmin(ly), np.nanmax(ly)),
            origin="lower",
            cmap="plasma",
            aspect="auto"
        )
        plt.colorbar(im, label="Vehicle Speed")
        plt.xlabel("Time (minutes)", fontsize=14)
        plt.ylabel("Position (ft)", fontsize=14)
        plt.title("Spatiotemporal Heat Map", fontsize=16)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig04_spatiotemporal_heatmap.png"), dpi=220)
        plt.show()

    # --------------------------------
    # 6b. Direction split plots in Easting Northing plane
    # --------------------------------
    # Build a lane and time filtered set with positions and time for direction classification
    pos_cols = []
    if {"Easting", "Northing"}.issubset(df.columns):
        pos_cols = ["Easting", "Northing"]
    elif {"Local_X", "Local_Y"}.issubset(df.columns):
        pos_cols = ["Local_X", "Local_Y"]
    else:
        pos_cols = ["Local_Y"]  # fallback but direction plots need two axes
    dir_df = df[
        (df["Lane_ID"] == specific_lane)
        & (df["Global_Time"] >= start_time)
        & (df["Global_Time"] < end_time)
    ].copy()

    # Need both axes to make EN plots
    if {"Easting", "Northing"}.issubset(dir_df.columns) or {"Local_X", "Local_Y"}.issubset(dir_df.columns):
        # Choose EN columns
        if {"Easting", "Northing"}.issubset(dir_df.columns):
            e_col, n_col = "Easting", "Northing"
        else:
            e_col, n_col = "Local_X", "Local_Y"

        # Minimal schema
        dir_df = dir_df[["Vehicle_ID", "Global_Time", e_col, n_col]].dropna().sort_values(["Vehicle_ID", "Global_Time"])

        # Per object velocity
        def add_vel(g):
            dt = g["Global_Time"].diff().dt.total_seconds()
            g["vx"] = g[e_col].diff() / dt
            g["vy"] = g[n_col].diff() / dt
            g["vx"] = g["vx"].rolling(3, min_periods=1, center=True).median()
            g["vy"] = g["vy"].rolling(3, min_periods=1, center=True).median()
            return g

        dir_df = dir_df.groupby("Vehicle_ID", group_keys=False).apply(add_vel)
        dir_df["speed"] = np.hypot(dir_df["vx"], dir_df["vy"])

        # Classify eastbound vs northbound
        min_speed = 0.1  # adjust per units if needed
        dominant_axis = np.where(np.abs(dir_df["vx"]) >= np.abs(dir_df["vy"]), "E", "N")

        dir_df["dir_class"] = "other"
        dir_df.loc[(dominant_axis == "E") & (dir_df["vx"] > 0) & (dir_df["speed"] > min_speed), "dir_class"] = "eastbound"
        dir_df.loc[(dominant_axis == "N") & (dir_df["vy"] > 0) & (dir_df["speed"] > min_speed), "dir_class"] = "northbound"

        east_df  = dir_df[dir_df["dir_class"] == "eastbound"].copy()
        north_df = dir_df[dir_df["dir_class"] == "northbound"].copy()

        # Plot Eastbound
        plt.figure(figsize=(9, 7))
        for oid, g in east_df.groupby("Vehicle_ID"):
            plt.plot(g[e_col], g[n_col], linewidth=0.8)
        plt.xlabel("Easting")
        plt.ylabel("Northing")
        plt.title("Trajectories classified as eastbound")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig09_eastbound_EN.png"), dpi=220)
        plt.show()

        # Plot Northbound
        plt.figure(figsize=(9, 7))
        for oid, g in north_df.groupby("Vehicle_ID"):
            plt.plot(g[e_col], g[n_col], linewidth=0.8)
        plt.xlabel("Easting")
        plt.ylabel("Northing")
        plt.title("Trajectories classified as northbound")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig10_northbound_EN.png"), dpi=220)
        plt.show()
    else:
        print("Direction plots skipped because both position axes are not available")

    # --------------------------------
    # 7. Fundamental diagram prep
    # --------------------------------
    lane = specific_lane
    start = start_time
    end   = end_time

    # If you used absolute foot range for NGSIM, keep it. Otherwise use an interquartile slice
    if "Local_Y" in df.columns and df["Local_Y"].notna().any():
        spatial_mask = (df["Local_Y"] >= df["Local_Y"].quantile(0.25)) & (df["Local_Y"] <= df["Local_Y"].quantile(0.75))
    else:
        spatial_mask = np.ones(len(df), dtype=bool)

    filtered_data = df[
        spatial_mask
        & (df["Lane_ID"] == lane)
        & (df["Global_Time"] >= start)
        & (df["Global_Time"] < end)
    ].copy()

    filtered_data = filtered_data.set_index("Global_Time").sort_index()

    aggregated_data = filtered_data.resample("30S").agg({
        "Time_Headway": "mean",
        "Space_Headway": "mean"
    })

    # Simple proxies if headways are missing
    if aggregated_data["Time_Headway"].isna().all():
        counts = filtered_data.resample("30S")["Vehicle_ID"].nunique()
        aggregated_data["Time_Headway"] = np.where(counts > 0, 3600.0 / counts, np.nan)

    aggregated_data["flow"] = 3600.0 / aggregated_data["Time_Headway"]
    aggregated_data["density"] = 5280.0 / aggregated_data["Space_Headway"]
    aggregated_data = aggregated_data.reset_index()

    # --------------------------------
    # 7.3 Flow over time and Density over time
    # --------------------------------
    plt.figure(figsize=(12, 5))
    plt.plot(aggregated_data["Global_Time"], aggregated_data["flow"], marker="o", linestyle="-", markersize=5)
    plt.title("Flow Over Time", fontsize=22)
    plt.xlabel("Time", fontsize=18)
    plt.ylabel("Flow (vehicles per hour)", fontsize=18)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig05a_flow_over_time.png"), dpi=220)
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(aggregated_data["Global_Time"], aggregated_data["density"], marker="o", linestyle="-", markersize=5)
    plt.title("Density Over Time", fontsize=22)
    plt.xlabel("Time", fontsize=18)
    plt.ylabel("Density (vehicles per mile)", fontsize=18)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig05b_density_over_time.png"), dpi=220)
    plt.show()

    # --------------------------------
    # 8. Fundamental diagrams
    # --------------------------------
    aggregated_data["speed"] = aggregated_data["flow"] / aggregated_data["density"]

    plt.figure(figsize=(10, 6))
    plt.scatter(aggregated_data["density"], aggregated_data["flow"], alpha=0.5, s=8)
    plt.title("Flow Density Diagram Lane 2", fontsize=16)
    plt.xlabel("Density (vehicles per mile)", fontsize=14)
    plt.ylabel("Flow (vehicles per hour)", fontsize=14)
    plt.xlim(0, 200)
    plt.ylim(0, 4000)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig06_flow_density.png"), dpi=220)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.scatter(aggregated_data["density"], aggregated_data["speed"], alpha=0.5, s=8)
    plt.title("Speed Density Diagram Lane 2", fontsize=16)
    plt.xlabel("Density (vehicles per mile)", fontsize=14)
    plt.ylabel("Speed (miles per hour)", fontsize=14)
    plt.xlim(0, 200)
    plt.ylim(0, 50)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig07_speed_density.png"), dpi=220)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.scatter(aggregated_data["flow"], aggregated_data["speed"], alpha=0.5, s=8)
    plt.title("Speed Flow Diagram Lane 2", fontsize=16)
    plt.xlabel("Flow (vehicles per hour)", fontsize=14)
    plt.ylabel("Speed (miles per hour)", fontsize=14)
    plt.xlim(0, 4000)
    plt.ylim(0, 50)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig08_speed_flow.png"), dpi=220)
    plt.show()

    # --------------------------------
    # 9. Multi page PDF export of all figures in one file
    # --------------------------------
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf_path = os.path.join(out_dir, "ngsim_us101_all_figures.pdf")
        with PdfPages(pdf_path) as pdf:
            # Fig 02
            plt.figure(figsize=(50, 20))
            for vid in filtered_df["Vehicle_ID"].dropna().unique():
                vehicle_data = filtered_df[filtered_df["Vehicle_ID"] == vid]
                plt.scatter(vehicle_data["time_in_minutes"], vehicle_data["Local_Y"], s=5)
            plt.xlabel("Time (minutes)", fontsize=24)
            plt.ylabel("Position (ft)", fontsize=24)
            plt.title("Time Space Diagram (Scatter Plot)", fontsize=30)
            plt.xticks(fontsize=20)
            plt.yticks(fontsize=20)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 03
            plt.figure(figsize=(50, 20))
            sns.scatterplot(
                data=filtered_df,
                x="time_in_minutes",
                y="Local_Y",
                hue="v_Vel",
                palette="inferno",
                size="v_Vel",
                sizes=(1, 2),
                legend=None
            )
            vmin = filtered_df["v_Vel"].min(skipna=True)
            vmax = filtered_df["v_Vel"].max(skipna=True)
            norm = plt.Normalize(vmin, vmax)
            sm = plt.cm.ScalarMappable(cmap="inferno", norm=norm)
            sm.set_array([])
            plt.colorbar(sm, label="Vehicle Speed", fraction=0.02, pad=0.04)
            plt.xlabel("Time (minutes)", fontsize=24)
            plt.ylabel("Position (ft)", fontsize=24)
            plt.title("Time Space Diagram", fontsize=30)
            plt.xticks(fontsize=20)
            plt.yticks(fontsize=20)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 04 if available
            if np.isfinite(tx).sum() and np.isfinite(ly).sum() and np.isfinite(vv).sum():
                grid_x, grid_y = np.mgrid[
                    np.nanmin(tx):np.nanmax(tx):200j,
                    np.nanmin(ly):np.nanmax(ly):200j
                ]
                points = np.column_stack([tx, ly])
                grid_z = griddata(points, vv, (grid_x, grid_y), method="linear")
                plt.figure(figsize=(10, 6))
                im = plt.imshow(
                    grid_z.T,
                    extent=(np.nanmin(tx), np.nanmax(tx), np.nanmin(ly), np.nanmax(ly)),
                    origin="lower",
                    cmap="plasma",
                    aspect="auto"
                )
                plt.colorbar(im, label="Vehicle Speed")
                plt.xlabel("Time (minutes)", fontsize=14)
                plt.ylabel("Position (ft)", fontsize=14)
                plt.title("Spatiotemporal Heat Map", fontsize=16)
                plt.xticks(fontsize=12)
                plt.yticks(fontsize=12)
                plt.grid(True)
                plt.tight_layout()
                pdf.savefig()
                plt.close()

            # Fig 05a
            plt.figure(figsize=(12, 5))
            plt.plot(aggregated_data["Global_Time"], aggregated_data["flow"], marker="o", linestyle="-", markersize=5)
            plt.title("Flow Over Time", fontsize=22)
            plt.xlabel("Time", fontsize=18)
            plt.ylabel("Flow (vehicles per hour)", fontsize=18)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=14)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 05b
            plt.figure(figsize=(12, 5))
            plt.plot(aggregated_data["Global_Time"], aggregated_data["density"], marker="o", linestyle="-", markersize=5)
            plt.title("Density Over Time", fontsize=22)
            plt.xlabel("Time", fontsize=18)
            plt.ylabel("Density (vehicles per mile)", fontsize=18)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=14)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 06
            plt.figure(figsize=(10, 6))
            plt.scatter(aggregated_data["density"], aggregated_data["flow"], alpha=0.5, s=8)
            plt.title("Flow Density Diagram Lane 2", fontsize=16)
            plt.xlabel("Density (vehicles per mile)", fontsize=14)
            plt.ylabel("Flow (vehicles per hour)", fontsize=14)
            plt.xlim(0, 200)
            plt.ylim(0, 4000)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 07
            plt.figure(figsize=(10, 6))
            plt.scatter(aggregated_data["density"], aggregated_data["speed"], alpha=0.5, s=8)
            plt.title("Speed Density Diagram Lane 2", fontsize=16)
            plt.xlabel("Density (vehicles per mile)", fontsize=14)
            plt.ylabel("Speed (miles per hour)", fontsize=14)
            plt.xlim(0, 200)
            plt.ylim(0, 50)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 08
            plt.figure(figsize=(10, 6))
            plt.scatter(aggregated_data["flow"], aggregated_data["speed"], alpha=0.5, s=8)
            plt.title("Speed Flow Diagram Lane 2", fontsize=16)
            plt.xlabel("Flow (vehicles per hour)", fontsize=14)
            plt.ylabel("Speed (miles per hour)", fontsize=14)
            plt.xlim(0, 4000)
            plt.ylim(0, 50)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)
            plt.grid(True)
            plt.tight_layout()
            pdf.savefig()
            plt.close()

            # Fig 09 Eastbound EN
            if os.path.exists(os.path.join(out_dir, "fig09_eastbound_EN.png")):
                img = plt.imread(os.path.join(out_dir, "fig09_eastbound_EN.png"))
                plt.figure(figsize=(9, 7))
                plt.imshow(img)
                plt.axis("off")
                pdf.savefig()
                plt.close()

            # Fig 10 Northbound EN
            if os.path.exists(os.path.join(out_dir, "fig10_northbound_EN.png")):
                img = plt.imread(os.path.join(out_dir, "fig10_northbound_EN.png"))
                plt.figure(figsize=(9, 7))
                plt.imshow(img)
                plt.axis("off")
                pdf.savefig()
                plt.close()

        print(f"Saved multi page PDF to {pdf_path}")
    except Exception as e:
        print("Multi page PDF export skipped:", e)

    print(f"All figures saved to folder: {out_dir}")

if __name__ == "__main__":
    main()
